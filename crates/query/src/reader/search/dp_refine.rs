//! DP Alignment, Tandem-Repeat Probing, Hit Finalization & Multi-Domain Search (`pvault_query::reader::search::dp_refine`).

use super::evalue_policy::{
    FinalEValueGateInput, OrphanSweepTrigger, OrphanSweepTriggerInput, SearchEValueStage,
    ShortQuerySweepPolicy,
};
use super::prefilter::{
    EXCISED_HOST_SEED_WINDOW_MARGIN, OrphanCentroidRange, OrphanRangeScanSpec, ProfilePassOrigin,
    ProfilePassShortlistSpec, ProfilePassTier, TwilightAcceptancePolicy,
    aligned_target_window_from_delta,
};
use super::{
    CentroidLengthPolicy, ClusterFacetFilter, ExcisedHostContainmentConfig, HomologSearchContext,
    HomologSearchParams, MAX_PASS1_PROFILE_SEEDS, MAX_PASS2_SYNCMER_SEEDS, MAX_REPEATS_PER_CLUSTER,
    MAX_UNCOVERED_DOMAIN_SPANS, MIN_UNCOVERED_DOMAIN_LEN, PASS2_TWILIGHT_MIN_COV,
    PASS2_TWILIGHT_MIN_PCT_ID, PASS2_TWILIGHT_MIN_QUERY_COV, PASS3_FORCED_MAX_CLUSTERS,
    PASS3_FORCED_SATURATION_CLUSTERS, PASS3_FORCED_SATURATION_MEMBERS, PASS3_MEFF_MAX_COLS,
    PASS3_MEFF_SAMPLE_CAP, PASS3_SATURATION_MEFF80_THRESHOLD, PASS3_SHORT_QUERY_MAX_LEN,
    PASS3_SHORT_QUERY_MEFF80_THRESHOLD, PASS3_SHORT_QUERY_SHALLOW_CLUSTERS, SeedCentroidEntry,
    TransitiveClusterHit, VaultSearchExt, is_pass3_profile_qualified, select_strided_indices,
    spans1_overlap,
};
use crate::reader::CentroidProfile;
use crate::reader::epistasis_pool::select_diverse_cluster_member_ids;
use pvault_codec::delta_codec::{
    DeltaDecodeContext, decode_record_to_centroid_columns_prefix_with_lut_into,
    decode_record_to_sequence_with_lut_into,
};
use pvault_core::blosum::BLOSUM62_SCORES;
use pvault_core::packed::packed_5bit_byte_len;
use pvault_core::search::{
    AlignerScratch, CentroidAlignment, CompositionBiasMode, HomologSearchPassMode,
    PSSM_PROJECTED_GAP_BYTE, Pssm3MerDiagonalPrefilter, PssmAlignmentOptions,
    PssmLocalCentroidSpec, PssmProjectedMemberSlab, PssmProjectedRowMeta, PssmSeedCentroid,
    QueryKmerScorer, QueryPssmProfile, SYNCMER_BYPASS_QUERY_LEN, SeqAlignmentOptions,
    SeqLocalCentroidSpec, TargetCompBiasMode, TargetMaskAndBiasState,
    align_pssm_local_sw_scratch_target_centroid, align_query_local_sw_scratch_target,
    compute_karlin_altschul_stats_with_model, compute_karlin_altschul_stats_with_num_seqs,
    homolog_centroid_len_bounds, with_tls_aligner_scratch,
};
use pvault_core::types::{
    ClusterId, ClusterMemberRole, ConstructSpan1, DeltaOp, EntropyBin, RawClusterMeta, Residue,
    SeqId, SequenceDelta,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::syncmer_index::{SYNCMER_SHORTLIST_GATE, query_syncmer_shortlist_with_bounds};
use rayon::prelude::*;
use roaring::RoaringBitmap;

/// Pass-1 cluster-count ceiling below which Pass-2 Stage-0 fills unused syncmer/3-mer prefilter
/// slots with native ungapped `.pvpack` member sequences (`INV-PSSM-MEMBER-ENRICHED-SEED-1`).
const ULTRA_SHALLOW_PASS2_STAGE0_CLUSTER_GATE: usize = 16;

/// Configuration bounds governing conditional `.pvpack` member enrichment for
/// `QueryPssmProfile` synthesis (`INV-PSSM-MEMBER-ENRICHED-SEED-1`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct PssmMemberEnrichConfig {
    /// Always enrich ultra-shallow hit sets below this centroid count.
    pub(crate) ultra_shallow_centroid_gate: usize,
    /// Upper centroid count below which low-diversity enrichment (`< low_diversity_threshold`) activates.
    pub(crate) centroid_count_gate: usize,
    /// Mean canonical column diversity (`mean_N_c`) floor below which narrow-clade enrichment activates.
    pub(crate) low_diversity_threshold: f32,
    pub(crate) max_expanded_clusters: usize,
    pub(crate) max_members_per_cluster: usize,
    pub(crate) max_total_seed_rows: usize,
    pub(crate) slab_budget_bytes: usize,
    pub(crate) min_member_aligned_cols: usize,
}

impl PssmMemberEnrichConfig {
    pub(crate) const DEFAULT: Self = Self {
        ultra_shallow_centroid_gate: ULTRA_SHALLOW_PASS2_STAGE0_CLUSTER_GATE,
        centroid_count_gate: MAX_PASS1_PROFILE_SEEDS,
        low_diversity_threshold: 3.5,
        max_expanded_clusters: 16,
        max_members_per_cluster: 6,
        max_total_seed_rows: MAX_PASS1_PROFILE_SEEDS,
        slab_budget_bytes: 1_048_576,
        min_member_aligned_cols: 15,
    };
}

/// Tenant / facet filter scope enforced during bounded `.pvpack` member enrichment
/// (`INV-PSSM-TENANT-FILTER-ISOLATION-6`).
#[derive(Copy, Clone)]
pub(crate) enum PssmEnrichmentScope<'a> {
    /// Pre-evaluated sequence allowlist bitmap (`HomologSearchParams::candidate_seqs`).
    BitmapFilter(Option<&'a RoaringBitmap>),
    /// Per-cluster facet filter (`MultiClusterMsaQuery::filter`); fails closed on evaluation error.
    FacetFilter(&'a ClusterFacetFilter<'a>),
}

/// Local Pass-1 / matched-cluster centroid lineage paired with its index in `seed_refs`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct LocalSeedClusterMeta<'a> {
    pub(crate) seed_idx: usize,
    pub(crate) cluster_id: ClusterId,
    pub(crate) member_count: u32,
    pub(crate) centroid_len: u16,
    pub(crate) query_to_centroid: &'a SequenceDelta,
}

/// Flat 1D CSR of native ungapped biological sequences decoded from diverse `.pvpack`
/// members to fill unused Stage-0 syncmer/3-mer prefilter slots on ultra-sparse (`< 16` cluster)
/// Pass-1 queries (`INV-PSSM-MEMBER-ENRICHED-SEED-1`).
#[derive(Default)]
pub(super) struct ExtraNativeMemberSeeds {
    pub(super) offsets: Vec<usize>,
    pub(super) residues: Vec<Residue>,
}

impl ExtraNativeMemberSeeds {
    #[inline]
    pub(super) fn count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    pub(super) fn slice(&self, idx: usize) -> &[Residue] {
        let s = self.offsets[idx];
        let e = self.offsets[idx + 1];
        &self.residues[s..e]
    }
}

struct MemberSlabAccum {
    aligned_aa: Vec<u8>,
    row_meta: Vec<PssmProjectedRowMeta>,
    col_buf: Vec<u8>,
    row_scratch: Vec<u8>,
}

fn aligned_pairs_from_query_delta_bounded(
    delta: &SequenceDelta,
    q_len: usize,
    c_len: usize,
) -> Vec<(u16, u16)> {
    let mut pairs = Vec::with_capacity(q_len.min(c_len));
    let mut q_pos = usize::from(delta.start_pos);
    let mut c_pos = 0usize;
    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                let n = usize::from(len.get());
                for _ in 0..n {
                    if q_pos < q_len
                        && c_pos < c_len
                        && let (Ok(q_u16), Ok(c_u16)) = (u16::try_from(q_pos), u16::try_from(c_pos))
                    {
                        pairs.push((q_u16, c_u16));
                    }
                    q_pos = q_pos.saturating_add(1);
                    c_pos = c_pos.saturating_add(1);
                }
            }
            DeltaOp::Substitute { ranks } => {
                for _ in 0..ranks.len() {
                    if q_pos < q_len
                        && c_pos < c_len
                        && let (Ok(q_u16), Ok(c_u16)) = (u16::try_from(q_pos), u16::try_from(c_pos))
                    {
                        pairs.push((q_u16, c_u16));
                    }
                    q_pos = q_pos.saturating_add(1);
                    c_pos = c_pos.saturating_add(1);
                }
            }
            DeltaOp::Delete { len } => {
                q_pos = q_pos.saturating_add(usize::from(len.get()));
            }
            DeltaOp::Insert { residues } => {
                c_pos = c_pos.saturating_add(residues.len());
            }
        }
    }
    pairs
}

enum ResolvedClusterFilter<'a> {
    Unconstrained,
    Borrowed(&'a RoaringBitmap),
    Owned(RoaringBitmap),
    SkipCluster,
}

impl ResolvedClusterFilter<'_> {
    #[inline]
    fn as_option(&self) -> Option<&RoaringBitmap> {
        match self {
            Self::Unconstrained | Self::SkipCluster => None,
            Self::Borrowed(bm) => Some(bm),
            Self::Owned(bm) => Some(bm),
        }
    }
}

fn resolve_enrichment_cluster_filter<'a, S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    scope: PssmEnrichmentScope<'a>,
) -> ResolvedClusterFilter<'a> {
    match scope {
        PssmEnrichmentScope::BitmapFilter(None) => ResolvedClusterFilter::Unconstrained,
        PssmEnrichmentScope::BitmapFilter(Some(bm)) => ResolvedClusterFilter::Borrowed(bm),
        PssmEnrichmentScope::FacetFilter(filter) => {
            if filter.is_unconstrained() {
                ResolvedClusterFilter::Unconstrained
            } else {
                match reader.filter_cluster_members(cluster_id, filter) {
                    Ok(bm) if !bm.is_empty() => ResolvedClusterFilter::Owned(bm),
                    // Fail closed on empty intersection or filter evaluation error (`INV-PSSM-TENANT-FILTER-ISOLATION-6`).
                    Ok(_) | Err(_) => ResolvedClusterFilter::SkipCluster,
                }
            }
        }
    }
}

fn project_member_cols_onto_query(
    query: &[Residue],
    aligned_pairs: &[(u16, u16)],
    col_buf: &[u8],
    min_req_cols: usize,
    row_scratch: &mut [u8],
) -> Option<u8> {
    row_scratch.fill(PSSM_PROJECTED_GAP_BYTE);
    let valid_code_limit = u8::try_from(Residue::COUNT).unwrap_or(26);
    let mut non_gap_mapped = 0usize;
    let mut matches = 0usize;
    for &(q_col, c_col) in aligned_pairs {
        if let Some(&b) = col_buf.get(usize::from(c_col))
            && b < valid_code_limit
        {
            let qi = usize::from(q_col);
            row_scratch[qi] = b;
            non_gap_mapped += 1;
            if b == query[qi].as_u8() {
                matches += 1;
            }
        }
    }
    if non_gap_mapped == 0
        || non_gap_mapped < min_req_cols
        || non_gap_mapped.saturating_mul(2) < aligned_pairs.len()
    {
        return None;
    }
    let pct_id = u8::try_from(((matches * 100) / non_gap_mapped).min(100)).unwrap_or(100);
    Some(pct_id)
}

#[derive(Copy, Clone)]
struct ClusterEnrichDecodeParams<'a> {
    lc: LocalSeedClusterMeta<'a>,
    scope: PssmEnrichmentScope<'a>,
    quota: usize,
    min_req_cols: usize,
    pre_sampled: Option<(usize, &'a [u32])>,
}

/// Flat 1D CSR of pre-sampled member IDs for `dp_refine.rs` multi-cluster `.pvpack` prefetch
/// (`INV-EXACT-MEMBER-PREFETCH-5`). Each cluster slot is tagged with `pre_quota`; decoders MUST
/// reuse the CSR slice strictly when `runtime_quota == pre_quota` and fall back to live
/// `select_diverse_cluster_member_ids` on any tail cluster where `runtime_quota != pre_quota`
/// so non-prefix-nested strided `%id` stratification remains 100% bit-identical.
struct DpRefineSampledCsr {
    pre_quota: usize,
    /// `slot_idx` per `local_clusters` index (`u32::MAX` if skipped / singleton / filtered out).
    cluster_to_slot: Vec<u32>,
    slot_offsets: Vec<u32>,
    sampled_ids: Vec<u32>,
}

impl DpRefineSampledCsr {
    fn build_and_prefetch<S: VaultStorage>(
        reader: &VaultReader<S>,
        local_clusters: &[LocalSeedClusterMeta<'_>],
        scope: PssmEnrichmentScope<'_>,
        max_expanded_clusters: usize,
        pre_quota: usize,
    ) -> Self {
        let view = reader.index_view();
        let mut cluster_to_slot = vec![u32::MAX; local_clusters.len()];
        let mut slot_offsets = Vec::with_capacity(max_expanded_clusters + 1);
        slot_offsets.push(0);
        let mut sampled_ids =
            Vec::with_capacity(max_expanded_clusters.saturating_mul(pre_quota + 1));
        let mut prefetch_sids = Vec::with_capacity(max_expanded_clusters.saturating_mul(pre_quota));
        let mut expanded = 0usize;

        for (idx, &lc) in local_clusters.iter().enumerate() {
            if expanded >= max_expanded_clusters {
                break;
            }
            if lc.member_count <= 1 {
                continue;
            }
            expanded += 1;
            let resolved_filter = resolve_enrichment_cluster_filter(reader, lc.cluster_id, scope);
            if matches!(resolved_filter, ResolvedClusterFilter::SkipCluster) {
                continue;
            }
            let Some(meta) = view.cluster_meta(lc.cluster_id) else {
                continue;
            };
            let ids = select_diverse_cluster_member_ids(
                &view,
                lc.cluster_id,
                &meta,
                resolved_filter.as_option(),
                pre_quota.saturating_add(1),
            );
            for &raw_id in &ids {
                if raw_id != meta.first_seq_id
                    && let Some(sid) = SeqId::new(raw_id)
                {
                    prefetch_sids.push(sid);
                }
            }
            let slot = u32::try_from(slot_offsets.len().saturating_sub(1)).unwrap_or(u32::MAX);
            cluster_to_slot[idx] = slot;
            sampled_ids.extend_from_slice(&ids);
            slot_offsets.push(u32::try_from(sampled_ids.len()).unwrap_or(u32::MAX));
        }
        reader.prefetch_member_deltas(&prefetch_sids);
        Self {
            pre_quota,
            cluster_to_slot,
            slot_offsets,
            sampled_ids,
        }
    }

    #[inline]
    fn pre_sampled_for(&self, cluster_idx: usize) -> Option<(usize, &[u32])> {
        let slot = *self.cluster_to_slot.get(cluster_idx)?;
        if slot == u32::MAX {
            return None;
        }
        let s = slot as usize;
        let start = self.slot_offsets[s] as usize;
        let end = self.slot_offsets[s + 1] as usize;
        Some((self.pre_quota, &self.sampled_ids[start..end]))
    }
}

fn load_enrichment_cluster_payload<S: VaultStorage>(
    reader: &VaultReader<S>,
    meta: &RawClusterMeta,
    cluster_id: ClusterId,
    sampled_ids: &[u32],
) -> Option<(bytes::Bytes, CentroidProfile)> {
    if !sampled_ids
        .iter()
        .any(|&raw_id| raw_id != meta.first_seq_id)
    {
        return None;
    }
    let extent = meta.delta_extent()?;
    let block_bytes = reader.storage().fetch_extent(extent).ok()?;
    let profile = reader.unpack_centroid_profile(cluster_id).ok()?;
    Some((block_bytes, profile))
}

fn decode_cluster_members_into_slab<S: VaultStorage>(
    reader: &VaultReader<S>,
    query: &[Residue],
    params: ClusterEnrichDecodeParams<'_>,
    accum: &mut MemberSlabAccum,
) {
    let lc = params.lc;
    if params.quota == 0 || lc.member_count <= 1 {
        return;
    }
    let aligned_pairs = aligned_pairs_from_query_delta_bounded(
        lc.query_to_centroid,
        query.len(),
        usize::from(lc.centroid_len),
    );
    if aligned_pairs.is_empty() {
        return;
    }
    let max_aligned_c_col = aligned_pairs
        .iter()
        .map(|&(_, c)| usize::from(c))
        .max()
        .unwrap_or(0);

    let view = reader.index_view();
    let Some(meta) = view.cluster_meta(lc.cluster_id) else {
        return;
    };
    let live_ids: Vec<u32>;
    let sampled_ids: &[u32] = match params.pre_sampled {
        Some((pre_q, ids)) if pre_q == params.quota => ids,
        _ => {
            let resolved_filter =
                resolve_enrichment_cluster_filter(reader, lc.cluster_id, params.scope);
            if matches!(resolved_filter, ResolvedClusterFilter::SkipCluster) {
                return;
            }
            live_ids = select_diverse_cluster_member_ids(
                &view,
                lc.cluster_id,
                &meta,
                resolved_filter.as_option(),
                params.quota.saturating_add(1),
            );
            &live_ids
        }
    };
    let Some((block_bytes, profile)) =
        load_enrichment_cluster_payload(reader, &meta, lc.cluster_id, sampled_ids)
    else {
        return;
    };
    let horizon = max_aligned_c_col
        .saturating_add(1)
        .min(profile.residues.len());
    if horizon == 0 {
        return;
    }
    accum.col_buf.resize(horizon, PSSM_PROJECTED_GAP_BYTE);

    let member_ctx = ClusterMemberProjectCtx {
        view: &view,
        meta: &meta,
        profile: &profile,
        block_bytes: &block_bytes,
        luts: reader.decode_luts(),
        query,
        aligned_pairs: &aligned_pairs,
        max_aligned_c_col,
        horizon,
        lc,
        quota: params.quota,
        min_req_cols: params.min_req_cols,
    };
    append_decoded_cluster_members(&member_ctx, sampled_ids, accum);
}

struct ClusterMemberProjectCtx<'a> {
    view: &'a pvault_storage::format::PinnedIndexView<'a>,
    meta: &'a RawClusterMeta,
    profile: &'a crate::reader::CentroidProfile,
    block_bytes: &'a [u8],
    luts: &'a pvault_codec::tables::StaticDecodeLutTables,
    query: &'a [Residue],
    aligned_pairs: &'a [(u16, u16)],
    max_aligned_c_col: usize,
    horizon: usize,
    lc: LocalSeedClusterMeta<'a>,
    quota: usize,
    min_req_cols: usize,
}

fn append_decoded_cluster_members(
    ctx: &ClusterMemberProjectCtx<'_>,
    sampled_ids: &[u32],
    accum: &mut MemberSlabAccum,
) {
    let tables = &ctx.view.header().global_rans_cdfs;
    let parent_seed_idx = u16::try_from(ctx.lc.seed_idx).ok();
    let mut admitted = 0usize;

    for &raw_id in sampled_ids {
        if admitted >= ctx.quota {
            break;
        }
        if raw_id == ctx.meta.first_seq_id {
            continue;
        }
        let Some(seq_id) = SeqId::new(raw_id) else {
            continue;
        };
        let Some((entry, role)) =
            ctx.view
                .resolve_cluster_member(ctx.lc.cluster_id, ctx.meta, seq_id)
        else {
            continue;
        };
        if matches!(role, ClusterMemberRole::Centroid) {
            continue;
        }
        let Some(rec) = role.slice_from_block(ctx.block_bytes) else {
            continue;
        };
        let dctx = DeltaDecodeContext {
            tables,
            luts: ctx.luts,
            centroid: &ctx.profile.residues,
            col_entropy_bins: &ctx.profile.entropy_bins,
            pct_id_to_centroid: entry.pct_id_to_centroid,
        };
        if decode_record_to_centroid_columns_prefix_with_lut_into(
            &dctx,
            rec,
            &mut accum.col_buf[..ctx.horizon],
            ctx.max_aligned_c_col,
        )
        .is_err()
        {
            continue;
        }
        let Some(pct_id_aligned) = project_member_cols_onto_query(
            ctx.query,
            ctx.aligned_pairs,
            &accum.col_buf[..ctx.horizon],
            ctx.min_req_cols,
            &mut accum.row_scratch,
        ) else {
            continue;
        };
        accum.aligned_aa.extend_from_slice(&accum.row_scratch);
        accum.row_meta.push(PssmProjectedRowMeta {
            weight_member_count: 1,
            pct_id_aligned,
            parent_seed_idx,
        });
        admitted += 1;
    }
}

#[derive(Copy, Clone)]
struct NativeMemberSeedDecodeParams<'a> {
    lc: LocalSeedClusterMeta<'a>,
    scope: PssmEnrichmentScope<'a>,
    quota: usize,
    max_total_seeds: usize,
    min_seq_len: usize,
    native_max_centroid_len: u16,
    pre_sampled: Option<(usize, &'a [u32])>,
}

#[derive(Copy, Clone)]
enum MemberSeedWindow {
    FullSequence,
    AlignedHostCols { start: usize, end: usize },
    ClampedPrefix(usize),
}

fn decode_member_seed_into_scratch(
    dctx: &DeltaDecodeContext<'_>,
    rec: &[u8],
    window: MemberSeedWindow,
    col_scratch: &mut Vec<u8>,
    seq_scratch: &mut Vec<Residue>,
) -> bool {
    seq_scratch.clear();
    match window {
        MemberSeedWindow::FullSequence => {
            decode_record_to_sequence_with_lut_into(dctx, rec, seq_scratch).is_ok()
        }
        MemberSeedWindow::ClampedPrefix(cap) => {
            if decode_record_to_sequence_with_lut_into(dctx, rec, seq_scratch).is_err() {
                return false;
            }
            seq_scratch.truncate(cap);
            true
        }
        MemberSeedWindow::AlignedHostCols { start, end } => {
            col_scratch.resize(end, PSSM_PROJECTED_GAP_BYTE);
            if decode_record_to_centroid_columns_prefix_with_lut_into(
                dctx,
                rec,
                &mut col_scratch[..end],
                end.saturating_sub(1),
            )
            .is_err()
            {
                return false;
            }
            for &b in &col_scratch[start..end] {
                if let Some(res) = Residue::from_u8(b) {
                    seq_scratch.push(res);
                }
            }
            true
        }
    }
}

fn decode_cluster_native_member_seeds<S: VaultStorage>(
    reader: &VaultReader<S>,
    params: NativeMemberSeedDecodeParams<'_>,
    col_scratch: &mut Vec<u8>,
    seq_scratch: &mut Vec<Residue>,
    out: &mut ExtraNativeMemberSeeds,
) {
    let lc = params.lc;
    let view = reader.index_view();
    let Some(meta) = view.cluster_meta(lc.cluster_id) else {
        return;
    };
    let live_ids: Vec<u32>;
    let sampled_ids: &[u32] = match params.pre_sampled {
        Some((pre_q, ids)) if pre_q == params.quota => ids,
        _ => {
            let resolved_filter =
                resolve_enrichment_cluster_filter(reader, lc.cluster_id, params.scope);
            if matches!(resolved_filter, ResolvedClusterFilter::SkipCluster) {
                return;
            }
            live_ids = select_diverse_cluster_member_ids(
                &view,
                lc.cluster_id,
                &meta,
                resolved_filter.as_option(),
                params.quota.saturating_add(1),
            );
            &live_ids
        }
    };
    let Some((block_bytes, profile)) =
        load_enrichment_cluster_payload(reader, &meta, lc.cluster_id, sampled_ids)
    else {
        return;
    };
    let seed_window = if lc.centroid_len > params.native_max_centroid_len {
        if let Some((start, end)) = aligned_target_window_from_delta(
            lc.query_to_centroid,
            profile.residues.len(),
            EXCISED_HOST_SEED_WINDOW_MARGIN,
        ) {
            MemberSeedWindow::AlignedHostCols { start, end }
        } else {
            MemberSeedWindow::ClampedPrefix(usize::from(params.native_max_centroid_len))
        }
    } else {
        MemberSeedWindow::FullSequence
    };
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();
    let mut added = 0usize;

    for &raw_id in sampled_ids {
        if added >= params.quota || out.count() >= params.max_total_seeds {
            break;
        }
        if raw_id == meta.first_seq_id {
            continue;
        }
        let Some(seq_id) = SeqId::new(raw_id) else {
            continue;
        };
        let Some((entry, role)) = view.resolve_cluster_member(lc.cluster_id, &meta, seq_id) else {
            continue;
        };
        if matches!(role, ClusterMemberRole::Centroid) {
            continue;
        }
        let Some(rec) = role.slice_from_block(&block_bytes) else {
            continue;
        };
        let dctx = DeltaDecodeContext {
            tables,
            luts,
            centroid: &profile.residues,
            col_entropy_bins: &profile.entropy_bins,
            pct_id_to_centroid: entry.pct_id_to_centroid,
        };
        if decode_member_seed_into_scratch(&dctx, rec, seed_window, col_scratch, seq_scratch)
            && seq_scratch.len() >= params.min_seq_len
        {
            if out.offsets.is_empty() {
                out.offsets.push(0);
            }
            out.residues.extend_from_slice(seq_scratch);
            out.offsets.push(out.residues.len());
            added += 1;
        }
    }
}

/// Collects up to `max_extra_seeds` diverse native ungapped biological `.pvpack` member sequences
/// into a flat 1D CSR (`ExtraNativeMemberSeeds`) to fill unused Pass-2 Stage-0 syncmer and 3-mer
/// prefilter slots on ultra-sparse (`< 16` cluster) Pass-1 queries without altering Pass-2's
/// centroid-anchored `QueryPssmProfile` (`INV-PSSM-MEMBER-ENRICHED-SEED-1`).
pub(super) fn collect_sparse_pass2_native_member_seeds<S: VaultStorage>(
    reader: &VaultReader<S>,
    local_clusters: &[LocalSeedClusterMeta<'_>],
    scope: PssmEnrichmentScope<'_>,
    max_extra_seeds: usize,
    min_seq_len: usize,
    native_max_centroid_len: u16,
) -> ExtraNativeMemberSeeds {
    let mut out = ExtraNativeMemberSeeds::default();
    if max_extra_seeds == 0 || !local_clusters.iter().any(|c| c.member_count > 1) {
        return out;
    }
    let multi_count = local_clusters
        .iter()
        .filter(|c| c.member_count > 1)
        .count()
        .min(ULTRA_SHALLOW_PASS2_STAGE0_CLUSTER_GATE);
    let per_cluster_cap = max_extra_seeds.div_ceil(multi_count.max(1)).clamp(2, 6);
    let pre_csr = DpRefineSampledCsr::build_and_prefetch(
        reader,
        local_clusters,
        scope,
        ULTRA_SHALLOW_PASS2_STAGE0_CLUSTER_GATE,
        per_cluster_cap,
    );
    let mut col_scratch = Vec::new();
    let mut seq_scratch = Vec::new();
    let mut expanded_clusters = 0usize;

    for (cluster_idx, &lc) in local_clusters.iter().enumerate() {
        if expanded_clusters >= ULTRA_SHALLOW_PASS2_STAGE0_CLUSTER_GATE
            || out.count() >= max_extra_seeds
        {
            break;
        }
        if lc.member_count <= 1 {
            continue;
        }
        let remaining = max_extra_seeds.saturating_sub(out.count());
        let quota = per_cluster_cap.min(remaining);
        decode_cluster_native_member_seeds(
            reader,
            NativeMemberSeedDecodeParams {
                lc,
                scope,
                quota,
                max_total_seeds: max_extra_seeds,
                min_seq_len,
                native_max_centroid_len,
                pre_sampled: pre_csr.pre_sampled_for(cluster_idx),
            },
            &mut col_scratch,
            &mut seq_scratch,
            &mut out,
        );
        expanded_clusters += 1;
    }
    out
}

/// Builds a `QueryPssmProfile` with conditional bounded `.pvpack` member enrichment
/// (`INV-PSSM-MEMBER-ENRICHED-SEED-1`).
///
/// Dense diverse families (`seed_refs.len() >= 64` or `>= 16` centroids with `mean_col_diversity >= 3.5`)
/// execute `0` `.pvpack` decodes and delegate directly to [`QueryPssmProfile::from_seed_centroids`].
pub(crate) fn build_member_enriched_query_pssm<S: VaultStorage>(
    reader: &VaultReader<S>,
    query: &[Residue],
    seed_refs: &[PssmSeedCentroid<'_>],
    local_clusters: &[LocalSeedClusterMeta<'_>],
    scope: PssmEnrichmentScope<'_>,
    config: PssmMemberEnrichConfig,
) -> QueryPssmProfile {
    let q_len = query.len();
    if q_len == 0 || seed_refs.is_empty() {
        return QueryPssmProfile::from_query_blosum62_prior(query);
    }
    let effective_max_members = (config.slab_budget_bytes / q_len.max(1))
        .min(config.max_total_seed_rows.saturating_sub(seed_refs.len()));
    let has_multi_member = local_clusters.iter().any(|c| c.member_count > 1);
    let should_enrich = effective_max_members > 0
        && has_multi_member
        && (seed_refs.len() < config.ultra_shallow_centroid_gate
            || (seed_refs.len() < config.centroid_count_gate
                && QueryPssmProfile::mean_centroid_column_diversity(query, seed_refs)
                    < config.low_diversity_threshold));

    if !should_enrich {
        return QueryPssmProfile::from_seed_centroids(query, seed_refs);
    }

    let min_req_cols = config.min_member_aligned_cols.min(q_len).max(1);
    let mut accum = MemberSlabAccum {
        aligned_aa: Vec::with_capacity(effective_max_members.min(64).saturating_mul(q_len)),
        row_meta: Vec::with_capacity(effective_max_members.min(64)),
        col_buf: Vec::new(),
        row_scratch: vec![PSSM_PROJECTED_GAP_BYTE; q_len],
    };

    let pre_csr = DpRefineSampledCsr::build_and_prefetch(
        reader,
        local_clusters,
        scope,
        config.max_expanded_clusters,
        config.max_members_per_cluster,
    );
    let mut expanded_clusters = 0usize;
    for (cluster_idx, &lc) in local_clusters.iter().enumerate() {
        if expanded_clusters >= config.max_expanded_clusters
            || accum.row_meta.len() >= effective_max_members
        {
            break;
        }
        if lc.member_count <= 1 {
            continue;
        }
        let remaining = effective_max_members.saturating_sub(accum.row_meta.len());
        let quota = config.max_members_per_cluster.min(remaining);
        decode_cluster_members_into_slab(
            reader,
            query,
            ClusterEnrichDecodeParams {
                lc,
                scope,
                quota,
                min_req_cols,
                pre_sampled: pre_csr.pre_sampled_for(cluster_idx),
            },
            &mut accum,
        );
        expanded_clusters += 1;
    }

    if accum.row_meta.is_empty() {
        return QueryPssmProfile::from_seed_centroids(query, seed_refs);
    }

    QueryPssmProfile::from_seeds_and_projected_members(
        query,
        seed_refs,
        PssmProjectedMemberSlab {
            aligned_aa: &accum.aligned_aa,
            row_meta: &accum.row_meta,
        },
    )
}

/// Closed 1-byte ADT classifying why conditional iterative Pass 3 executes or skips
/// (`INV-PASS3-CONDITIONAL-MEFF-1`, `INV-PASS3-ANTI-DRIFT-2`,
/// `size_of::<Option<Pass3TriggerDecision>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Pass3TriggerDecision {
    /// Pass mode is `SinglePassFast` (`0 ns` skip).
    SkipByPassMode = 1,
    /// `pass2_added == 0`, query `< 5 aa`, empty hits, or zero frontier hits satisfy `E <= 1e-3`.
    SkipNoQualifiedFrontier = 2,
    /// Post-Pass-2 cluster-deduplicated centroid `Meff_80` already satisfies AF2/ColabFold saturation.
    SkipSaturatedFamily = 3,
    /// Caller explicitly requested `ThreePassIterative` and at least one frontier hit passes `E <= 1e-3`.
    RunForcedThreePass = 4,
    /// Post-Pass-2 cluster-deduplicated centroid `Meff_80 < 100.0` (`TwoPassAdaptive | TwoPassForced`).
    RunShallowMeff = 5,
    /// Short domain (`L <= 120 aa`) with `< 400` unique `E <= 1e-3` clusters and `centroid_meff_80 < 150.0`.
    RunShallowShortDomain = 6,
    /// `TwoPassForced` with `< 512` unique `E <= 1e-3` clusters (uses `Pass3FrontierSparse` `32`-seed budget).
    RunForcedShallowClusters = 7,
    /// `TwoPassForced` with `>= 512` unique `E`-qualified clusters but `< 10_000` total members across the top `512` (uses `Pass3FrontierDense` budget).
    RunForcedShallowMembers = 8,
    /// `TwoPassForced` with `< 2_048` unique `E`-qualified clusters whose Pass-2 frontier introduced
    /// `>= 10%` newly qualified unique clusters (canonical PSI-BLAST non-converged frontier;
    /// routes via `is_shallow() == false` -> `Pass3FrontierDense` at full shortlist/seed capacity).
    RunForcedUnconvergedFrontier = 9,
}

const _: () = assert!(core::mem::size_of::<Option<Pass3TriggerDecision>>() == 1);

impl Pass3TriggerDecision {
    #[inline]
    #[must_use]
    pub(super) const fn should_run(self) -> bool {
        matches!(
            self,
            Self::RunForcedThreePass
                | Self::RunShallowMeff
                | Self::RunShallowShortDomain
                | Self::RunForcedShallowClusters
                | Self::RunForcedShallowMembers
                | Self::RunForcedUnconvergedFrontier
        )
    }

    #[inline]
    #[must_use]
    pub(super) const fn is_shallow(self) -> bool {
        matches!(
            self,
            Self::RunShallowMeff | Self::RunShallowShortDomain | Self::RunForcedShallowClusters
        )
    }
}

/// Counts unique `E`-qualified `ClusterId`s newly introduced in `hits[offset..]` strictly disjoint
/// from qualified `ClusterId`s in `hits[..offset]` (`0 <= result <= unique_qualified_total`),
/// guaranteeing repeat- and permutation-invariance (`INV-PASS3-CONDITIONAL-MEFF-1`).
pub(super) fn count_unique_new_qualified_frontier_clusters(
    hits: &[TransitiveClusterHit],
    offset: usize,
    max_e_value: f64,
) -> usize {
    let clamped = offset.min(hits.len());
    let mut core_cids = RoaringBitmap::new();
    for hit in &hits[..clamped] {
        if is_pass3_profile_qualified(hit, max_e_value) {
            core_cids.insert(hit.cluster_id.get());
        }
    }
    let mut new_frontier_cids = RoaringBitmap::new();
    for hit in &hits[clamped..] {
        if is_pass3_profile_qualified(hit, max_e_value) && !core_cids.contains(hit.cluster_id.get())
        {
            new_frontier_cids.insert(hit.cluster_id.get());
        }
    }
    usize::try_from(new_frontier_cids.len()).unwrap_or(usize::MAX)
}

#[inline]
fn cmp_hit_rep_best_first(
    a: &TransitiveClusterHit,
    b: &TransitiveClusterHit,
) -> core::cmp::Ordering {
    b.alignment_score
        .cmp(&a.alignment_score)
        .then_with(|| b.pct_id_aligned.cmp(&a.pct_id_aligned))
        .then_with(|| b.cov_query.cmp(&a.cov_query))
        .then_with(|| a.cluster_id.get().cmp(&b.cluster_id.get()))
        .then_with(|| a.query_span.start().cmp(&b.query_span.start()))
}

/// Deduplicates `E <= max_e_value` hits by `ClusterId` (preventing `MAX_REPEATS_PER_CLUSTER = 8`
/// tandem repeats from inflating `Meff_80` or `qual_cluster_count`) and sorts unique cluster
/// representatives by a strict permutation-invariant total order (`INV-PASS3-CONDITIONAL-MEFF-1`).
pub(super) fn dedup_and_sort_qualified_hits(
    hits: &[TransitiveClusterHit],
    max_e_value: f64,
) -> Vec<usize> {
    let mut best_by_cluster: std::collections::HashMap<ClusterId, usize> =
        std::collections::HashMap::with_capacity(hits.len().min(1_024));
    for (idx, hit) in hits.iter().enumerate() {
        if !is_pass3_profile_qualified(hit, max_e_value) {
            continue;
        }
        match best_by_cluster.get_mut(&hit.cluster_id) {
            Some(slot) if cmp_hit_rep_best_first(hit, &hits[*slot]).is_lt() => *slot = idx,
            Some(_) => {}
            None => {
                best_by_cluster.insert(hit.cluster_id, idx);
            }
        }
    }
    let mut unique_indices: Vec<usize> = best_by_cluster.into_values().collect();
    unique_indices.sort_unstable_by(|&ia, &ib| cmp_hit_rep_best_first(&hits[ia], &hits[ib]));
    unique_indices
}

fn project_centroid_delta_into_sampled_row(
    delta: &SequenceDelta,
    centroid_aa: &[Residue],
    q_to_sample_col: &[u16],
    row_out: &mut [u8],
) -> bool {
    let q_len = q_to_sample_col.len();
    let mut q_pos = usize::from(delta.start_pos);
    let mut c_pos = 0usize;
    let mut mapped_canon = false;
    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                let n = usize::from(len.get());
                for off in 0..n {
                    let qi = q_pos.saturating_add(off);
                    let ci = c_pos.saturating_add(off);
                    if qi < q_len
                        && let Some(&res) = centroid_aa.get(ci)
                    {
                        let s_col = q_to_sample_col[qi];
                        if s_col != u16::MAX {
                            let aa = res.as_u8();
                            if aa < 20 {
                                row_out[usize::from(s_col)] = aa;
                                mapped_canon = true;
                            }
                        }
                    }
                }
                q_pos = q_pos.saturating_add(n);
                c_pos = c_pos.saturating_add(n);
            }
            DeltaOp::Substitute { ranks } => {
                let n = ranks.len();
                for off in 0..n {
                    let qi = q_pos.saturating_add(off);
                    let ci = c_pos.saturating_add(off);
                    if qi < q_len
                        && let Some(&res) = centroid_aa.get(ci)
                    {
                        let s_col = q_to_sample_col[qi];
                        if s_col != u16::MAX {
                            let aa = res.as_u8();
                            if aa < 20 {
                                row_out[usize::from(s_col)] = aa;
                                mapped_canon = true;
                            }
                        }
                    }
                }
                q_pos = q_pos.saturating_add(n);
                c_pos = c_pos.saturating_add(n);
            }
            DeltaOp::Delete { len } => {
                q_pos = q_pos.saturating_add(usize::from(len.get()));
            }
            DeltaOp::Insert { residues } => {
                c_pos = c_pos.saturating_add(residues.len());
            }
        }
    }
    mapped_canon
}

/// Closed policy governing whether a search window is permitted to trigger the A2 adaptive
/// orphan-fallback `CentroidArena` sweep (`INV-A2-TRIGGER-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum OrphanFallbackPolicy {
    Enabled = 0,
    Disabled = 1,
}

/// Closed ADT reporting which `CentroidArena` partitions were swept by the A2 orphan fallback.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum OrphanScanCoverage {
    Skipped = 0,
    RangeAOnly = 1,
    RangeBOnly = 2,
    RangeAAndRangeB = 3,
}

/// Deterministic per-call A2 orphan fallback execution telemetry (zero global mutable state).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct OrphanScanStats {
    pub(super) coverage: OrphanScanCoverage,
    pub(super) range_a_added: usize,
    pub(super) range_b_added: usize,
    pub(super) followup_added: usize,
}

impl OrphanScanStats {
    pub(super) const SKIPPED: Self = Self {
        coverage: OrphanScanCoverage::Skipped,
        range_a_added: 0,
        range_b_added: 0,
        followup_added: 0,
    };
}

struct OrphanSweepCtx<'a> {
    view: &'a pvault_storage::format::PinnedIndexView<'a>,
    pssm: &'a QueryPssmProfile,
    pssm_prefilter: &'a Pssm3MerDiagonalPrefilter,
    pssm_min_pct_id: u8,
    min_diag_floor: u16,
    top_k: usize,
}

struct Pass2RepeatProbeSpec<'a> {
    c_idx: usize,
    meta: &'a RawClusterMeta,
    pssm: &'a QueryPssmProfile,
    opts: PssmAlignmentOptions<'a>,
    policy: TwilightAcceptancePolicy,
    base_idx: usize,
}

#[derive(Copy, Clone, Debug)]
struct TransitiveHitMetrics {
    alignment_score: i32,
    full_cov_query: u8,
    local_offset_0based: usize,
    ka: pvault_core::search::KarlinAltschulStats,
}

impl<S: VaultStorage> HomologSearchContext<'_, S> {
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    fn build_transitive_hit(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        aln: &CentroidAlignment,
        metrics: TransitiveHitMetrics,
    ) -> Option<TransitiveClusterHit> {
        let len = meta.centroid_len as usize;
        let off_u16 = u16::try_from(metrics.local_offset_0based).unwrap_or(u16::MAX);
        let lca = aln.alignment.as_ref()?.with_query_offset(off_u16)?;
        let pct_id_to_query = if self.full_query_len > len.saturating_mul(2)
            || self.query.len() < self.full_query_len
            || metrics.local_offset_0based > 0
        {
            u8::try_from(
                ((usize::from(aln.pct_id_aligned) * usize::from(metrics.full_cov_query)) / 100)
                    .min(100),
            )
            .unwrap_or(aln.pct_id)
        } else {
            aln.pct_id
        };
        let mut query_to_centroid = aln.query_to_centroid.clone();
        if off_u16 > 0 {
            query_to_centroid.start_pos = query_to_centroid.start_pos.saturating_add(off_u16);
        }
        Some(TransitiveClusterHit {
            cluster_id: ClusterId::new(c_idx as u32)?,
            centroid_seq_id: SeqId::new(meta.first_seq_id)?,
            alignment_score: metrics.alignment_score,
            bit_score: metrics.ka.bit_score,
            e_value: metrics.ka.e_value,
            pct_id_to_query,
            pct_id_aligned: aln.pct_id_aligned,
            core_pct_id: aln.core_pct_id,
            cov_query: metrics.full_cov_query,
            cov_target: aln.cov_target,
            query_span: lca.query_span,
            centroid_span: lca.target_span,
            centroid_len: meta.centroid_len,
            member_count: meta.member_count,
            aln_len: lca.aln_len.get(),
            matches_1d: lca.matches_1d,
            mismatches_1d: lca.mismatches_1d,
            gap_opens: lca.gap_opens,
            cigar: lca.cigar,
            query_to_centroid,
        })
    }

    #[inline]
    fn finalize_hit_with_offset(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        aln: &CentroidAlignment,
        ent_bins: Option<&[EntropyBin]>,
        local_offset_0based: usize,
    ) -> Option<TransitiveClusterHit> {
        if self.params.min_pct_id > 0 && aln.score <= 0 {
            return None;
        }
        let is_sub_unit_regime = usize::from(meta.centroid_len) * 2 <= self.full_query_len
            || self.query.len() < self.full_query_len
            || local_offset_0based > 0;
        let is_widened_host = self.is_widened_host_centroid(meta.centroid_len);
        let aligned_cols = if is_sub_unit_regime || is_widened_host {
            aln.aligned_cols()
        } else {
            0
        };
        let full_cov_query = if self.query.len() == self.full_query_len && local_offset_0based == 0
        {
            aln.cov_query
        } else {
            let cols = if aligned_cols > 0 {
                aligned_cols
            } else {
                aln.aligned_cols()
            };
            self.full_cov_query_for(aln, cols)
        };
        if full_cov_query < self.params.min_cov && aln.cov_target < self.params.min_cov {
            return None;
        }
        if (self.query.len() < self.full_query_len || local_offset_0based > 0)
            && full_cov_query < self.params.min_cov
        {
            return None;
        }
        let _ = ent_bins;
        let scaled_score = aln.score.max(0);
        let ka = compute_karlin_altschul_stats_with_num_seqs(
            scaled_score,
            self.full_query_len_u16,
            meta.centroid_len,
            self.db_total_residues,
            self.db_num_seqs,
        );
        if !self.passes_host_containment_gate(meta.centroid_len, full_cov_query, aligned_cols, ka) {
            return None;
        }
        let passes_global_cov = full_cov_query >= PASS2_TWILIGHT_MIN_COV;
        let passes_domain_unit = is_sub_unit_regime && aln.cov_target >= 60 && aligned_cols >= 25;
        if !self.evalue_policy().passes_final_e_value_gate(
            SearchEValueStage::Pass1Blosum62,
            &FinalEValueGateInput {
                centroid_len: meta.centroid_len,
                ka_e_value: ka.e_value,
                effective_pct: aln.pct_id_aligned,
                pct_id_aligned: aln.pct_id_aligned,
                passes_global_cov,
                passes_domain_unit,
            },
        ) {
            return None;
        }
        self.build_transitive_hit(
            c_idx,
            meta,
            aln,
            TransitiveHitMetrics {
                alignment_score: aln.score,
                full_cov_query,
                local_offset_0based,
                ka,
            },
        )
    }

    #[inline]
    fn finalize_hit(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        aln: &CentroidAlignment,
        ent_bins: Option<&[EntropyBin]>,
    ) -> Option<TransitiveClusterHit> {
        self.finalize_hit_with_offset(c_idx, meta, aln, ent_bins, 0)
    }

    #[inline]
    fn finalize_pass2_hit_with_offset(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        aln: &CentroidAlignment,
        pssm: &QueryPssmProfile,
        ent_bins: Option<&[EntropyBin]>,
        policy_and_offset: (TwilightAcceptancePolicy, usize),
    ) -> Option<TransitiveClusterHit> {
        let (policy, local_offset_0based) = policy_and_offset;
        let is_sub_unit_regime = usize::from(meta.centroid_len) * 2 <= self.full_query_len
            || self.query.len() < self.full_query_len
            || local_offset_0based > 0;
        let is_widened_host = self.is_widened_host_centroid(meta.centroid_len);
        let aligned_cols = if is_sub_unit_regime || is_widened_host {
            aln.aligned_cols()
        } else {
            0
        };
        let full_cov_query = if self.query.len() == self.full_query_len && local_offset_0based == 0
        {
            aln.cov_query
        } else {
            self.full_cov_query_for(aln, aligned_cols)
        };
        if (self.query.len() < self.full_query_len || local_offset_0based > 0)
            && full_cov_query < self.params.min_cov
        {
            return None;
        }
        let is_domain_unit_candidate =
            is_sub_unit_regime && aln.cov_target >= 60 && aligned_cols >= 25;
        let effective_pct = if full_cov_query >= PASS2_TWILIGHT_MIN_COV || is_domain_unit_candidate
        {
            aln.pct_id.max(aln.pct_id_aligned).max(aln.core_pct_id)
        } else {
            aln.pct_id
        };
        let min_pct = match policy {
            TwilightAcceptancePolicy::PssmShortlistFloor
            | TwilightAcceptancePolicy::OrphanCentroidSweep => PASS2_TWILIGHT_MIN_PCT_ID,
            TwilightAcceptancePolicy::StrictKmerPrefilter => PASS2_TWILIGHT_MIN_PCT_ID.max(12),
        };
        if (effective_pct < min_pct && effective_pct < self.params.min_pct_id) || aln.score <= 0 {
            return None;
        }
        let req_cov = self.params.min_cov.max(PASS2_TWILIGHT_MIN_COV);
        let passes_global_cov = full_cov_query >= PASS2_TWILIGHT_MIN_QUERY_COV
            && (full_cov_query >= req_cov || aln.cov_target >= req_cov);
        if !passes_global_cov && !is_domain_unit_candidate {
            return None;
        }
        let _ = ent_bins;
        let ka_model = pssm.calibrated_ka_model(self.params.comp_bias);
        let ka = compute_karlin_altschul_stats_with_model(
            aln.score,
            self.full_query_len_u16,
            meta.centroid_len,
            self.db_total_residues,
            self.db_num_seqs,
            ka_model,
        );
        if !self.passes_host_containment_gate(meta.centroid_len, full_cov_query, aligned_cols, ka) {
            return None;
        }
        if !self.evalue_policy().passes_final_e_value_gate(
            SearchEValueStage::Pass2Pssm(policy),
            &FinalEValueGateInput {
                centroid_len: meta.centroid_len,
                ka_e_value: ka.e_value,
                effective_pct,
                pct_id_aligned: aln.pct_id_aligned,
                passes_global_cov,
                passes_domain_unit: is_domain_unit_candidate,
            },
        ) {
            return None;
        }
        // HA-8: Store BLOSUM62-equivalent half-bit rescaled score so Pass-1/2/3 hits share a
        // strictly commensurate alignment_score scale across ranking, audits, and templates.
        let scaled_score = pssm.score_to_blosum62_half_bits(aln.score, self.params.comp_bias);
        self.build_transitive_hit(
            c_idx,
            meta,
            aln,
            TransitiveHitMetrics {
                alignment_score: scaled_score,
                full_cov_query,
                local_offset_0based,
                ka,
            },
        )
    }

    #[inline]
    fn align_pass1_candidate(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        scratch: &mut AlignerScratch,
    ) -> Option<TransitiveClusterHit> {
        if !self.unpack_target_residues(meta, scratch) {
            return None;
        }
        let ent_bins = self.unpack_centroid_entropy(c_idx, meta.centroid_len as usize);
        let min_score = self
            .evalue_policy()
            .prefilter_min_half_bits(SearchEValueStage::Pass1Blosum62, meta.centroid_len);
        let aln = align_query_local_sw_scratch_target(
            self.query,
            SeqLocalCentroidSpec {
                opts: SeqAlignmentOptions {
                    min_pct_id: self.params.min_pct_id,
                    min_score,
                    comp_bias: self.params.comp_bias,
                    scoring_mode: self.params.scoring_mode,
                    centroid_entropy_bins: ent_bins.as_deref(),
                    precomputed_comp_bias: self.precomputed_comp_bias(),
                },
                pass1_profile: self.hoisted_query_local_sw_pass1(),
                target_comp_bias: self.target_comp_bias_mode(),
            },
            scratch,
        )?;
        self.finalize_hit(c_idx, meta, &aln, ent_bins.as_deref())
    }

    fn push_pass1_candidate_hits(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        scratch: &mut AlignerScratch,
        out: &mut Vec<TransitiveClusterHit>,
    ) {
        if !self.unpack_target_residues(meta, scratch) {
            return;
        }
        let c_len = meta.centroid_len as usize;
        let ent_bins = self.unpack_centroid_entropy(c_idx, c_len);
        let min_score = self
            .evalue_policy()
            .prefilter_min_half_bits(SearchEValueStage::Pass1Blosum62, meta.centroid_len);
        let target_comp_bias = self.target_comp_bias_mode();
        let Some(aln) = align_query_local_sw_scratch_target(
            self.query,
            SeqLocalCentroidSpec {
                opts: SeqAlignmentOptions {
                    min_pct_id: self.params.min_pct_id,
                    min_score,
                    comp_bias: self.params.comp_bias,
                    scoring_mode: self.params.scoring_mode,
                    centroid_entropy_bins: ent_bins.as_deref(),
                    precomputed_comp_bias: self.precomputed_comp_bias(),
                },
                pass1_profile: self.hoisted_query_local_sw_pass1(),
                target_comp_bias,
            },
            scratch,
        ) else {
            return;
        };
        let Some(primary) = self.finalize_hit(c_idx, meta, &aln, ent_bins.as_deref()) else {
            return;
        };
        let min_repeat_seg = c_len.div_ceil(2).max(20);
        let p_s0 = usize::from(primary.query_span.start_1based() - 1);
        let p_e0 = usize::from(primary.query_span.end_1based()).min(self.query.len());
        let base_idx = out.len();
        out.push(primary);
        if p_e0 <= p_s0
            || (p_e0 - p_s0) < 15
            || (p_s0 < min_repeat_seg && self.query.len().saturating_sub(p_e0) < min_repeat_seg)
        {
            return;
        }
        let mut work = Vec::with_capacity(4);
        if p_s0 >= min_repeat_seg {
            work.push((0usize, p_s0));
        }
        if self.query.len().saturating_sub(p_e0) >= min_repeat_seg {
            work.push((p_e0, self.query.len()));
        }
        while (out.len() - base_idx) < MAX_REPEATS_PER_CLUSTER
            && let Some((seg_s0, seg_e0)) = work.pop()
        {
            let sub_q = &self.query[seg_s0..seg_e0];
            let sub_bias = self.precomputed_comp_bias().map(|b| &b[seg_s0..seg_e0]);
            let Some(sub_aln) = align_query_local_sw_scratch_target(
                sub_q,
                SeqLocalCentroidSpec {
                    opts: SeqAlignmentOptions {
                        min_pct_id: self.params.min_pct_id,
                        min_score,
                        comp_bias: self.params.comp_bias,
                        scoring_mode: self.params.scoring_mode,
                        centroid_entropy_bins: ent_bins.as_deref(),
                        precomputed_comp_bias: sub_bias,
                    },
                    pass1_profile: None,
                    target_comp_bias,
                },
                scratch,
            ) else {
                continue;
            };
            if sub_aln.aligned_cols() < 15 {
                continue;
            }
            let Some(rep_hit) =
                self.finalize_hit_with_offset(c_idx, meta, &sub_aln, ent_bins.as_deref(), seg_s0)
            else {
                continue;
            };
            let rep_span = rep_hit.query_span;
            if out[base_idx..]
                .iter()
                .any(|h| spans1_overlap(h.query_span, rep_span, 4))
            {
                continue;
            }
            let r_s0 = usize::from(rep_span.start_1based() - 1).max(seg_s0);
            let r_e0 = usize::from(rep_span.end_1based()).min(seg_e0);
            out.push(rep_hit);
            if r_s0.saturating_sub(seg_s0) >= min_repeat_seg {
                work.push((seg_s0, r_s0));
            }
            if seg_e0.saturating_sub(r_e0) >= min_repeat_seg {
                work.push((r_e0, seg_e0));
            }
        }
    }
}

/// Explicit scan-scope classification preventing unbounded full-vault centroid scans on large
/// vaults (`INV-SEARCH-BOUNDED-SCAN-1`).
pub(crate) enum NarrowedClusterScan {
    /// Vault has `<= gate` clusters; full scan is bounded and fast.
    SmallVaultFullScan,
    /// Large vault narrowed by `candidate_seqs` to `<= gate` distinct clusters (sorted ascending).
    NarrowedSubset(Vec<usize>),
    /// Large vault without a sufficiently narrow `candidate_seqs` filter; dense fallback forbidden.
    UnboundedLargeVault,
}

/// Classifies whether an unindexed/short-query centroid scan is bounded within `gate` clusters
/// in $O(\min(K, \text{gate}) \cdot \log N)$ without scanning `(0..total_clusters)` or touching
/// `CentroidArena` (`INV-SEARCH-BOUNDED-SCAN-1`).
pub(crate) fn classify_cluster_scan_scope(
    view: &pvault_storage::format::PinnedIndexView<'_>,
    candidate_seqs: Option<&RoaringBitmap>,
    gate: usize,
) -> NarrowedClusterScan {
    if view.num_clusters() <= gate {
        return NarrowedClusterScan::SmallVaultFullScan;
    }
    let Some(filter_bm) = candidate_seqs else {
        return NarrowedClusterScan::UnboundedLargeVault;
    };
    if filter_bm.is_empty() {
        return NarrowedClusterScan::NarrowedSubset(Vec::new());
    }
    let mut narrowed = Vec::new();
    let mut cursor = 0u32;
    let mut start_cluster_idx = 0usize;
    while let Some(raw_sid) = filter_bm.range(cursor..).next() {
        let Some(sid) = SeqId::new(raw_sid) else {
            break;
        };
        let Some((cid, meta)) = view.cluster_id_for_seq_from(sid, start_cluster_idx) else {
            break;
        };
        if narrowed.len() >= gate {
            return NarrowedClusterScan::UnboundedLargeVault;
        }
        let cid_usize = cid.get() as usize;
        narrowed.push(cid_usize);
        start_cluster_idx = cid_usize.saturating_add(1);
        let next_cursor = meta.seq_id_range().end;
        if next_cursor <= raw_sid {
            break;
        }
        cursor = next_cursor;
    }
    NarrowedClusterScan::NarrowedSubset(narrowed)
}

impl<S: VaultStorage> HomologSearchContext<'_, S> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx is bounded by view.num_clusters() <= u32::MAX"
    )]
    fn run_pass1_exact_cluster_list(
        &self,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        cluster_ids: Vec<usize>,
    ) -> Vec<TransitiveClusterHit> {
        cluster_ids
            .into_par_iter()
            .fold(Vec::new, |mut acc, c_idx| {
                if let Some(cid) = ClusterId::new(c_idx as u32)
                    && let Some(meta) = view.cluster_meta(cid)
                {
                    if self.enforce_len_bounds_on_small_vault
                        && (meta.centroid_len < self.min_centroid_len
                            || meta.centroid_len > self.max_centroid_len)
                    {
                        return acc;
                    }
                    with_tls_aligner_scratch(|scratch| {
                        self.push_pass1_candidate_hits(c_idx, &meta, scratch, &mut acc);
                    });
                }
                acc
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            })
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice and c_idx fits in u32"
    )]
    fn score_pass1_shortlist_clusters(
        &self,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        scorer: &QueryKmerScorer,
        shortlist: Vec<usize>,
        shortlist_cap: usize,
    ) -> pvault_core::sort::TopKU64Selector {
        let arena = view.centroid_arena();
        shortlist
            .into_par_iter()
            .fold(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                |mut sel, c_idx| {
                    if let Some(cid) = ClusterId::new(c_idx as u32)
                        && let Some(meta) = view.cluster_meta(cid)
                    {
                        let len = meta.centroid_len;
                        if len >= self.min_centroid_len && len <= self.max_centroid_len {
                            let off = meta.centroid_data_offset as usize;
                            let aa_bytes = packed_5bit_byte_len(len as usize);
                            if let Some(slice) = arena.get(off..off + aa_bytes) {
                                let outcome = scorer.evaluate_packed_centroid(
                                    slice,
                                    len,
                                    self.params.min_pct_id,
                                );
                                if outcome.is_candidate() {
                                    sel.push_raw_u64(outcome.score().pack_desc_u64(c_idx as u32));
                                }
                            }
                        }
                    }
                    sel
                },
            )
            .reduce(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                pvault_core::sort::TopKU64Selector::merge,
            )
    }

    pub(super) fn run_pass1(&self) -> Vec<TransitiveClusterHit> {
        let view = self.reader.index_view();
        let total_clusters = view.num_clusters();
        let candidate_seqs = self.params.candidate_seqs;
        let shortlist_cap = self.shortlist_cap();

        if self.query.len() < 5 {
            return match classify_cluster_scan_scope(&view, candidate_seqs, SYNCMER_SHORTLIST_GATE)
            {
                NarrowedClusterScan::SmallVaultFullScan => {
                    self.run_pass1_small_vault_full(&view, total_clusters, candidate_seqs)
                }
                NarrowedClusterScan::NarrowedSubset(cids) => {
                    self.run_pass1_exact_cluster_list(&view, cids)
                }
                NarrowedClusterScan::UnboundedLargeVault => Vec::new(),
            };
        }

        if total_clusters <= shortlist_cap {
            return self.run_pass1_small_vault_full(&view, total_clusters, candidate_seqs);
        }

        let scorer = QueryKmerScorer::new(self.query);
        let stage0_shortlist = if self.query.len() >= SYNCMER_BYPASS_QUERY_LEN {
            view.syncmer_index().and_then(|syncmer_view| {
                let mut shortlist = query_syncmer_shortlist_with_bounds(
                    syncmer_view,
                    self.query,
                    &view,
                    candidate_seqs,
                    (self.min_centroid_len, self.max_centroid_len),
                    SYNCMER_SHORTLIST_GATE,
                )?;
                self.expand_sparse_pass1_syncmer_shortlist(syncmer_view, &view, &mut shortlist);
                Some(shortlist)
            })
        } else {
            None
        };

        let merged_sel = if let Some(shortlist) = stage0_shortlist {
            self.score_pass1_shortlist_clusters(&view, &scorer, shortlist, shortlist_cap)
        } else {
            match classify_cluster_scan_scope(&view, candidate_seqs, SYNCMER_SHORTLIST_GATE) {
                NarrowedClusterScan::SmallVaultFullScan => {
                    self.scan_pass1_dense_fallback(&view, &scorer, shortlist_cap)
                }
                NarrowedClusterScan::NarrowedSubset(cids) => {
                    self.score_pass1_shortlist_clusters(&view, &scorer, cids, shortlist_cap)
                }
                NarrowedClusterScan::UnboundedLargeVault => return Vec::new(),
            }
        };

        let candidates = merged_sel.into_id_sorted_usize_vec();
        self.run_pass1_exact_cluster_list(&view, candidates)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx is bounded by total_clusters <= SYNCMER_SHORTLIST_GATE <= u32::MAX"
    )]
    fn run_pass1_small_vault_full(
        &self,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        total_clusters: usize,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Vec<TransitiveClusterHit> {
        (0..total_clusters)
            .into_par_iter()
            .fold(Vec::new, |mut acc, c_idx| {
                if let Some(cid) = ClusterId::new(c_idx as u32)
                    && let Some(meta) = view.cluster_meta(cid)
                {
                    if self.enforce_len_bounds_on_small_vault
                        && (meta.centroid_len < self.min_centroid_len
                            || meta.centroid_len > self.max_centroid_len)
                    {
                        return acc;
                    }
                    if let Some(filter_bm) = candidate_seqs
                        && filter_bm.range_cardinality(meta.seq_id_range()) == 0
                    {
                        return acc;
                    }
                    with_tls_aligner_scratch(|scratch| {
                        self.push_pass1_candidate_hits(c_idx, &meta, scratch, &mut acc);
                    });
                }
                acc
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            })
    }

    /// Returns `Some(cfg)` iff this primary full-query search context is eligible to execute
    /// disjoint Pass-1b excised-domain multi-domain host containment on `hits`
    /// (`INV-SEARCH-EXCISED-HOST-CONTAINMENT-1`, `INV-SEARCH-MODULAR-HOST-CONTAINMENT-2`).
    pub(super) fn eligible_host_containment_config(
        &self,
        hits: &[TransitiveClusterHit],
    ) -> Option<ExcisedHostContainmentConfig> {
        let CentroidLengthPolicy::AdaptiveExcisedHostContainment(cfg) =
            self.params.centroid_len_policy
        else {
            return None;
        };
        if self.query.len() != self.full_query_len
            || !cfg.is_eligible_for_query(self.query.len(), self.reader.entity_kind())
            || self.native_max_centroid_len >= cfg.max_host_len
        {
            return None;
        }
        let unconditional_modular = matches!(
            self.params.pass_mode,
            HomologSearchPassMode::TwoPassForced | HomologSearchPassMode::ThreePassIterative
        ) && self.query.len()
            <= usize::from(cfg.modular_domain_unconditional_max_len);
        if !unconditional_modular && !cfg.hits_are_sparse(hits) {
            return None;
        }
        Some(cfg)
    }

    /// Executes disjoint Pass-1b host containment strictly over `(native_max + 1)..=cfg.max_host_len`,
    /// merges deduplicated host hits into `hits`, updates `seen_clusters`, and leaves
    /// `(host_min..=cfg.max_host_len)` + `active_host_containment = Some(cfg)` active so any
    /// immediately following host Pass-2b/3b stage remains disjoint from native-length centroids
    /// (`INV-SEARCH-EXCISED-HOST-CONTAINMENT-1`).
    pub(super) fn run_disjoint_host_containment_pass1b(
        &mut self,
        cfg: ExcisedHostContainmentConfig,
        hits: &mut Vec<TransitiveClusterHit>,
        seen_clusters: &mut RoaringBitmap,
    ) -> usize {
        for hit in hits.iter() {
            seen_clusters.insert(hit.cluster_id.get());
        }
        let host_min = self.native_max_centroid_len.saturating_add(1);
        self.set_host_containment_window(host_min, cfg.max_host_len, cfg);
        let pass1b_hits = self.run_pass1();
        let mut added = 0usize;
        for hit in pass1b_hits {
            if !seen_clusters.contains(hit.cluster_id.get()) {
                hits.push(hit);
                added += 1;
            }
        }
        let start_new = hits.len().saturating_sub(added);
        for hit in &hits[start_new..] {
            seen_clusters.insert(hit.cluster_id.get());
        }
        added
    }

    pub(super) fn build_explicit_cluster_hit(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
    ) -> Option<TransitiveClusterHit> {
        with_tls_aligner_scratch(|scratch| {
            if let Some(hit) = self.align_pass1_candidate(c_idx, meta, scratch) {
                return Some(hit);
            }
            if !self.unpack_target_residues(meta, scratch) {
                return None;
            }
            let aln = pvault_core::align_query_to_centroid(self.query, &scratch.target_aa);
            let ka = compute_karlin_altschul_stats_with_num_seqs(
                aln.score.max(1),
                self.full_query_len_u16,
                meta.centroid_len,
                self.db_total_residues,
                self.db_num_seqs,
            );
            self.build_transitive_hit(
                c_idx,
                meta,
                &aln,
                TransitiveHitMetrics {
                    alignment_score: aln.score,
                    full_cov_query: aln.cov_query,
                    local_offset_0based: 0,
                    ka,
                },
            )
        })
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice and c_idx fits in u32"
    )]
    pub(super) fn try_fast_audit_pass1(&self) -> Option<Vec<TransitiveClusterHit>> {
        let view = self.reader.index_view();
        let syncmer_view = view.syncmer_index()?;
        let shortlist = query_syncmer_shortlist_with_bounds(
            syncmer_view,
            self.query,
            &view,
            self.params.candidate_seqs,
            (self.min_centroid_len, self.max_centroid_len),
            SYNCMER_SHORTLIST_GATE,
        )?;
        if shortlist.is_empty() {
            return None;
        }
        let candidates = if shortlist.len() <= 32 {
            shortlist
        } else {
            const DEEP_CLUSTER_MIN_MEMBERS: u32 = 16;
            const DEEP_CLUSTER_RESERVE_CAP: usize = 16;

            let arena = view.centroid_arena();
            let scorer = QueryKmerScorer::new(self.query);
            let mut sel = pvault_core::sort::TopKU64Selector::with_capacity(32);
            // Reserve up to 16 deep-superfamily slots (`member_count >= 16`) so synthetic 1-member
            // PDB fusion chimeras (e.g., 60+ `UPI*` MBP/GST/SUMO fusions) cannot crowd out the
            // real biological superfamily cluster before Smith-Waterman & `.pdom` projection
            // (`INV-P3A-PDOM-HOMOLOG-PROJ-1`).
            let mut sel_deep =
                pvault_core::sort::TopKU64Selector::with_capacity(DEEP_CLUSTER_RESERVE_CAP);
            for c_idx in shortlist {
                if let Some(cid) = ClusterId::new(c_idx as u32)
                    && let Some(meta) = view.cluster_meta(cid)
                {
                    let len = meta.centroid_len;
                    if len < self.min_centroid_len || len > self.max_centroid_len {
                        continue;
                    }
                    let off = meta.centroid_data_offset as usize;
                    let aa_bytes = packed_5bit_byte_len(len as usize);
                    if let Some(slice) = arena.get(off..off + aa_bytes) {
                        let outcome =
                            scorer.evaluate_packed_centroid(slice, len, self.params.min_pct_id);
                        if outcome.is_candidate() {
                            let packed = outcome.score().pack_desc_u64(c_idx as u32);
                            sel.push_raw_u64(packed);
                            if meta.member_count >= DEEP_CLUSTER_MIN_MEMBERS {
                                sel_deep.push_raw_u64(packed);
                            }
                        }
                    }
                }
            }
            let mut merged = sel.into_id_sorted_usize_vec();
            let deep = sel_deep.into_id_sorted_usize_vec();
            if !deep.is_empty() {
                merged.extend(deep);
                merged.sort_unstable();
                merged.dedup();
            }
            merged
        };
        let mut hits: Vec<TransitiveClusterHit> = candidates
            .into_par_iter()
            .fold(Vec::new, |mut acc, c_idx| {
                if let Some(cid) = ClusterId::new(c_idx as u32)
                    && let Some(meta) = view.cluster_meta(cid)
                {
                    with_tls_aligner_scratch(|scratch| {
                        self.push_pass1_candidate_hits(c_idx, &meta, scratch, &mut acc);
                    });
                }
                acc
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            });
        sort_homolog_hits(&mut hits);
        (!hits.is_empty()).then_some(hits)
    }

    pub(super) fn should_run_pass2(&self, hits: &[TransitiveClusterHit]) -> bool {
        if self.query.len() < 5
            || (hits.is_empty() && self.params.external_seed_centroids.is_empty())
        {
            return false;
        }
        match self.params.pass_mode {
            HomologSearchPassMode::SinglePassFast => false,
            HomologSearchPassMode::TwoPassAdaptive => {
                hits.len() < 256
                    || hits
                        .iter()
                        .take(256)
                        .fold(0u32, |acc, h| acc.saturating_add(h.member_count))
                        < 6_000
            }
            HomologSearchPassMode::TwoPassForced | HomologSearchPassMode::ThreePassIterative => {
                true
            }
        }
    }

    /// Computes cluster-deduplicated exact Ekeberg (2013) `Meff_80` strictly from `mmap`'d
    /// `CentroidArena` over at most `256 × 256` (`<= 64 KiB`) strided entries with zero Section 5
    /// `.pvpack` I/O (`INV-PASS3-CONDITIONAL-MEFF-1`).
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "centroid_data_offset maps into host slice; unique cluster count clamped <= u32::MAX for f32 upper bound"
    )]
    pub(super) fn estimate_centroid_meff80(
        &self,
        hits: &[TransitiveClusterHit],
        sorted_qual_indices: &[usize],
    ) -> f32 {
        let q_len = self.query.len();
        if q_len == 0 || sorted_qual_indices.is_empty() {
            return 0.0;
        }
        let sample_positions =
            select_strided_indices(sorted_qual_indices.len(), PASS3_MEFF_SAMPLE_CAP);
        let col_positions = select_strided_indices(q_len, PASS3_MEFF_MAX_COLS);
        let l_cols = col_positions.len();
        if sample_positions.is_empty() || l_cols == 0 {
            return 0.0;
        }
        let mut q_to_sample_col = vec![u16::MAX; q_len];
        for (s_col, &qi) in col_positions.iter().enumerate() {
            q_to_sample_col[qi] = u16::try_from(s_col).unwrap_or(u16::MAX);
        }

        let view = self.reader.index_view();
        let arena = view.centroid_arena();
        let mut flat_msa = vec![
            crate::reader::epistasis_pool::FLAT_MSA_GAP_BYTE;
            sample_positions.len().saturating_mul(l_cols)
        ];
        let mut centroid_buf: Vec<Residue> = Vec::with_capacity(q_len.min(512));
        let mut valid_rows = 0usize;

        for pos in sample_positions {
            let hit = &hits[sorted_qual_indices[pos]];
            let Some(meta) = view.cluster_meta(hit.cluster_id) else {
                continue;
            };
            let len = meta.centroid_len as usize;
            let off = meta.centroid_data_offset as usize;
            let aa_bytes = packed_5bit_byte_len(len);
            let Some(slice) = arena.get(off..off + aa_bytes) else {
                continue;
            };
            if !pvault_core::packed::unpack_residues_5bit_into(slice, len, &mut centroid_buf) {
                continue;
            }
            let row_start = valid_rows * l_cols;
            let row_out = &mut flat_msa[row_start..row_start + l_cols];
            if project_centroid_delta_into_sampled_row(
                &hit.query_to_centroid,
                &centroid_buf,
                &q_to_sample_col,
                row_out,
            ) {
                valid_rows += 1;
            } else {
                row_out.fill(crate::reader::epistasis_pool::FLAT_MSA_GAP_BYTE);
            }
        }
        if valid_rows == 0 {
            return 0.0;
        }
        let neff = crate::reader::conservation::compute_ekeberg_weights_and_neff(
            &flat_msa[..valid_rows * l_cols],
            valid_rows,
            l_cols,
        )
        .neff;
        if !neff.is_finite() || neff < 0.0 {
            return 0.0;
        }
        neff.min(sorted_qual_indices.len() as f32)
    }

    /// Evaluates whether conditional iterative Pass 3 should execute after Pass 2 (or host Pass 2b /
    /// A2 rescue) using canonical `E <= 1e-3` frontier qualification and cluster-deduplicated
    /// Ekeberg `Meff_80` saturation (`INV-PASS3-CONDITIONAL-MEFF-1`, `INV-PASS3-ANTI-DRIFT-2`).
    pub(super) fn classify_pass3_trigger(
        &self,
        hits: &[TransitiveClusterHit],
        frontier_offset: usize,
        pass2_added: usize,
    ) -> (Pass3TriggerDecision, f32) {
        if matches!(self.params.pass_mode, HomologSearchPassMode::SinglePassFast) {
            return (Pass3TriggerDecision::SkipByPassMode, 0.0);
        }
        if pass2_added == 0 || self.query.len() < 5 || hits.is_empty() {
            return (Pass3TriggerDecision::SkipNoQualifiedFrontier, 0.0);
        }
        let max_ev = self.effective_pass3_max_e_value();
        let offset = frontier_offset.min(hits.len());
        let has_qual_frontier = hits[offset..]
            .iter()
            .any(|h| is_pass3_profile_qualified(h, max_ev));
        if !has_qual_frontier {
            return (Pass3TriggerDecision::SkipNoQualifiedFrontier, 0.0);
        }
        if matches!(
            self.params.pass_mode,
            HomologSearchPassMode::ThreePassIterative
        ) {
            return (Pass3TriggerDecision::RunForcedThreePass, 0.0);
        }
        let sorted_qual = dedup_and_sort_qualified_hits(hits, max_ev);
        let qual_cluster_count = sorted_qual.len();
        if matches!(self.params.pass_mode, HomologSearchPassMode::TwoPassForced) {
            if qual_cluster_count < PASS3_FORCED_SATURATION_CLUSTERS {
                return (Pass3TriggerDecision::RunForcedShallowClusters, 0.0);
            }
            let top_qual_members = sorted_qual
                .iter()
                .take(PASS3_FORCED_SATURATION_CLUSTERS)
                .fold(0u32, |acc, &idx| acc.saturating_add(hits[idx].member_count));
            if top_qual_members < PASS3_FORCED_SATURATION_MEMBERS {
                return (Pass3TriggerDecision::RunForcedShallowMembers, 0.0);
            }
            if qual_cluster_count < PASS3_FORCED_MAX_CLUSTERS {
                let new_frontier =
                    count_unique_new_qualified_frontier_clusters(hits, offset, max_ev);
                if new_frontier.saturating_mul(10) >= qual_cluster_count {
                    return (Pass3TriggerDecision::RunForcedUnconvergedFrontier, 0.0);
                }
            }
        }
        let meff_80 = self.estimate_centroid_meff80(hits, &sorted_qual);
        if meff_80 < PASS3_SATURATION_MEFF80_THRESHOLD {
            return (Pass3TriggerDecision::RunShallowMeff, meff_80);
        }
        if self.query.len() <= PASS3_SHORT_QUERY_MAX_LEN
            && qual_cluster_count < PASS3_SHORT_QUERY_SHALLOW_CLUSTERS
            && meff_80 < PASS3_SHORT_QUERY_MEFF80_THRESHOLD
        {
            return (Pass3TriggerDecision::RunShallowShortDomain, meff_80);
        }
        (Pass3TriggerDecision::SkipSaturatedFamily, meff_80)
    }

    fn push_pass2_candidate_hits(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        pssm: &QueryPssmProfile,
        pssm_min_pct_id: u8,
        policy: TwilightAcceptancePolicy,
        out: &mut Vec<TransitiveClusterHit>,
    ) {
        with_tls_aligner_scratch(|scratch| {
            if !self.unpack_target_residues(meta, scratch) {
                return;
            }
            let c_len = meta.centroid_len as usize;
            let ent_bins = self.unpack_centroid_entropy(c_idx, c_len);
            let ka_model = pssm.calibrated_ka_model(self.params.comp_bias);
            let min_raw_score = self.evalue_policy().prefilter_min_raw_score_with_model(
                SearchEValueStage::Pass2Pssm(policy),
                meta.centroid_len,
                ka_model,
            );
            let opts = PssmAlignmentOptions {
                min_pct_id: pssm_min_pct_id,
                comp_bias: self.params.comp_bias,
                scoring_mode: self.params.scoring_mode,
                centroid_entropy_bins: ent_bins.as_deref(),
            };
            let Some(aln) = align_pssm_local_sw_scratch_target_centroid(
                self.query,
                pssm,
                PssmLocalCentroidSpec {
                    opts,
                    min_score: min_raw_score,
                    precomputed_comp_bias: None,
                    target_comp_bias: self.target_comp_bias_mode(),
                },
                scratch,
            ) else {
                return;
            };
            let Some(primary) = self.finalize_pass2_hit_with_offset(
                c_idx,
                meta,
                &aln,
                pssm,
                ent_bins.as_deref(),
                (policy, 0),
            ) else {
                return;
            };
            let base_idx = out.len();
            out.push(primary);
            self.probe_disjoint_pass2_repeats(
                &Pass2RepeatProbeSpec {
                    c_idx,
                    meta,
                    pssm,
                    opts,
                    policy,
                    base_idx,
                },
                scratch,
                out,
            );
        });
    }

    fn probe_disjoint_pass2_repeats(
        &self,
        spec: &Pass2RepeatProbeSpec<'_>,
        scratch: &mut AlignerScratch,
        out: &mut Vec<TransitiveClusterHit>,
    ) {
        let primary = &out[spec.base_idx];
        let min_repeat_seg = (spec.meta.centroid_len as usize).div_ceil(2).max(20);
        let p_s0 = usize::from(primary.query_span.start_1based() - 1);
        let p_e0 = usize::from(primary.query_span.end_1based()).min(self.query.len());
        if p_e0 <= p_s0
            || (p_e0 - p_s0) < 15
            || (p_s0 < min_repeat_seg && self.query.len().saturating_sub(p_e0) < min_repeat_seg)
        {
            return;
        }
        let mut work = Vec::with_capacity(4);
        if p_s0 >= min_repeat_seg {
            work.push((0usize, p_s0));
        }
        if self.query.len().saturating_sub(p_e0) >= min_repeat_seg {
            work.push((p_e0, self.query.len()));
        }
        while (out.len() - spec.base_idx) < MAX_REPEATS_PER_CLUSTER
            && let Some((seg_s0, seg_e0)) = work.pop()
        {
            let sub_q = &self.query[seg_s0..seg_e0];
            let sub_pssm = spec.pssm.slice_subwindow(sub_q, seg_s0, seg_e0);
            let sub_ka_model = sub_pssm.calibrated_ka_model(self.params.comp_bias);
            let sub_min_raw_score = self.evalue_policy().prefilter_min_raw_score_with_model(
                SearchEValueStage::Pass2Pssm(spec.policy),
                spec.meta.centroid_len,
                sub_ka_model,
            );
            let Some(sub_aln) = align_pssm_local_sw_scratch_target_centroid(
                sub_q,
                &sub_pssm,
                PssmLocalCentroidSpec {
                    opts: spec.opts,
                    min_score: sub_min_raw_score,
                    precomputed_comp_bias: None,
                    target_comp_bias: self.target_comp_bias_mode(),
                },
                scratch,
            ) else {
                continue;
            };
            if sub_aln.aligned_cols() < 15 {
                continue;
            }
            let Some(rep_hit) = self.finalize_pass2_hit_with_offset(
                spec.c_idx,
                spec.meta,
                &sub_aln,
                &sub_pssm,
                spec.opts.centroid_entropy_bins,
                (spec.policy, seg_s0),
            ) else {
                continue;
            };
            let rep_span = rep_hit.query_span;
            if out[spec.base_idx..]
                .iter()
                .any(|h| spans1_overlap(h.query_span, rep_span, 4))
            {
                continue;
            }
            let r_s0 = usize::from(rep_span.start_1based() - 1).max(seg_s0);
            let r_e0 = usize::from(rep_span.end_1based()).min(seg_e0);
            out.push(rep_hit);
            if r_s0.saturating_sub(seg_s0) >= min_repeat_seg {
                work.push((seg_s0, r_s0));
            }
            if seg_e0.saturating_sub(r_e0) >= min_repeat_seg {
                work.push((r_e0, seg_e0));
            }
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    pub(super) fn run_profile_pass(
        &self,
        hits: &mut Vec<TransitiveClusterHit>,
        seen_clusters: &mut RoaringBitmap,
        origin: ProfilePassOrigin,
        shallow_pass3: bool,
        seed_cache: &mut std::collections::HashMap<ClusterId, SeedCentroidEntry>,
    ) -> usize {
        let tier = ProfilePassTier::classify(hits, origin, shallow_pass3);
        let collected = self.collect_pass2_seed_centroids(hits, origin, seed_cache);
        if collected.seed_centroids.is_empty() {
            return 0;
        }
        let seed_refs: Vec<PssmSeedCentroid<'_>> = collected
            .seed_centroids
            .iter()
            .map(|entry| PssmSeedCentroid {
                residues: entry.residues.as_slice(),
                query_to_centroid: &entry.query_to_centroid,
                pct_id_aligned: entry.pct_id_aligned,
                member_count: entry.member_count,
            })
            .collect();
        let local_clusters: Vec<LocalSeedClusterMeta<'_>> = collected
            .local_seed_clusters
            .iter()
            .filter_map(|&(seed_idx, cluster_id)| {
                let entry = collected.seed_centroids.get(seed_idx)?;
                Some(LocalSeedClusterMeta {
                    seed_idx,
                    cluster_id,
                    member_count: entry.member_count,
                    centroid_len: u16::try_from(entry.residues.len()).unwrap_or(u16::MAX),
                    query_to_centroid: &entry.query_to_centroid,
                })
            })
            .collect();
        let max_extra_native = if !origin.is_pass3_or_followup()
            && seed_refs.len() < ULTRA_SHALLOW_PASS2_STAGE0_CLUSTER_GATE
        {
            MAX_PASS2_SYNCMER_SEEDS.saturating_sub(seed_refs.len())
        } else {
            0
        };
        let extra_native_seeds = collect_sparse_pass2_native_member_seeds(
            self.reader,
            &local_clusters,
            PssmEnrichmentScope::BitmapFilter(self.params.candidate_seqs),
            max_extra_native,
            15.min(self.query.len()).max(1),
            self.native_max_centroid_len,
        );
        // Strictly centroid-anchored iterative PSSM (`INV-PSSM-MEMBER-ENRICHED-SEED-1`:
        // zero `.pvpack` member injection inside iterative `run_profile_pass`).
        let pssm = QueryPssmProfile::from_seed_centroids(self.query, &seed_refs);
        let shortlist_spec = ProfilePassShortlistSpec {
            seed_centroids: &collected.seed_centroids,
            frontier_seed_positions: &collected.frontier_seed_positions,
            extra_native_seeds: &extra_native_seeds,
            pssm: &pssm,
            tier,
        };
        let pass2_shortlist = self.build_pass2_shortlist(seen_clusters, &shortlist_spec);
        if pass2_shortlist.is_empty() {
            return 0;
        }
        for &c_idx in &pass2_shortlist {
            seen_clusters.insert(c_idx as u32);
        }

        let pssm_min_pct_id = self.pass2_min_pct_id();
        let policy = if tier.is_sparse() {
            TwilightAcceptancePolicy::PssmShortlistFloor
        } else {
            TwilightAcceptancePolicy::StrictKmerPrefilter
        };
        let view = self.reader.index_view();

        let mut pass2_hits: Vec<TransitiveClusterHit> = pass2_shortlist
            .into_par_iter()
            .fold(Vec::new, |mut acc, c_idx| {
                if let Some(cid) = ClusterId::new(c_idx as u32)
                    && let Some(meta) = view.cluster_meta(cid)
                    && meta.centroid_len >= self.min_centroid_len
                    && meta.centroid_len <= self.max_centroid_len
                {
                    self.push_pass2_candidate_hits(
                        c_idx,
                        &meta,
                        &pssm,
                        pssm_min_pct_id,
                        policy,
                        &mut acc,
                    );
                }
                acc
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            });

        let added = pass2_hits.len();
        if added > 0 {
            sort_homolog_hits(&mut pass2_hits);
            hits.extend(pass2_hits);
        }
        added
    }

    pub(super) fn classify_orphan_sweep_trigger(
        &self,
        hits: &[TransitiveClusterHit],
        orphan_policy: OrphanFallbackPolicy,
    ) -> OrphanSweepTrigger {
        if orphan_policy == OrphanFallbackPolicy::Disabled
            || self
                .params
                .candidate_seqs
                .is_some_and(RoaringBitmap::is_empty)
        {
            return OrphanSweepTrigger::Disabled;
        }
        let sweep_policy = ShortQuerySweepPolicy::DEFAULT;
        let total_members = hits
            .iter()
            .fold(0u32, |acc, h| acc.saturating_add(h.member_count))
            .saturating_add(
                self.params
                    .external_seed_centroids
                    .iter()
                    .fold(0u32, |acc, s| acc.saturating_add(s.member_count)),
            );
        let remote_cutoff = sweep_policy.short_query_remote_pct_id_cutoff;
        let remote_members = hits
            .iter()
            .filter(|h| h.pct_id_aligned < remote_cutoff)
            .fold(0u32, |acc, h| acc.saturating_add(h.member_count))
            .saturating_add(
                self.params
                    .external_seed_centroids
                    .iter()
                    .filter(|s| s.pct_id_aligned < remote_cutoff)
                    .fold(0u32, |acc, s| acc.saturating_add(s.member_count)),
            );
        let trigger = sweep_policy.classify_trigger(&OrphanSweepTriggerInput {
            query_len: self.query.len(),
            min_pct_id: self.params.min_pct_id,
            pass_mode: self.params.pass_mode,
            local_hits: hits.len(),
            external_seed_count: self.params.external_seed_centroids.len(),
            total_members,
            remote_members,
        });
        if !trigger.is_enabled() {
            return OrphanSweepTrigger::Disabled;
        }
        let view = self.reader.index_view();
        if view.num_clusters() > self.shortlist_cap() && view.syncmer_index().is_some() {
            trigger
        } else {
            OrphanSweepTrigger::Disabled
        }
    }

    #[cfg(test)]
    pub(super) fn should_run_orphan_centroid_scan(
        &self,
        hits: &[TransitiveClusterHit],
        orphan_policy: OrphanFallbackPolicy,
    ) -> bool {
        self.classify_orphan_sweep_trigger(hits, orphan_policy)
            .is_enabled()
    }

    fn build_orphan_fallback_pssm(
        &self,
        hits: &[TransitiveClusterHit],
        seed_cache: &mut std::collections::HashMap<ClusterId, SeedCentroidEntry>,
    ) -> QueryPssmProfile {
        if hits.is_empty() && self.params.external_seed_centroids.is_empty() {
            return QueryPssmProfile::from_query_blosum62_prior(self.query);
        }
        let collected =
            self.collect_pass2_seed_centroids(hits, ProfilePassOrigin::Pass2, seed_cache);
        if collected.seed_centroids.is_empty() {
            return QueryPssmProfile::from_query_blosum62_prior(self.query);
        }
        let seed_refs: Vec<PssmSeedCentroid<'_>> = collected
            .seed_centroids
            .iter()
            .map(|entry| PssmSeedCentroid {
                residues: entry.residues.as_slice(),
                query_to_centroid: &entry.query_to_centroid,
                pct_id_aligned: entry.pct_id_aligned,
                member_count: entry.member_count,
            })
            .collect();
        QueryPssmProfile::from_seed_centroids(self.query, &seed_refs)
    }

    fn run_orphan_range_stage(
        &self,
        sweep: &OrphanSweepCtx<'_>,
        range: OrphanCentroidRange,
        seen_clusters: &mut RoaringBitmap,
        hits: &mut Vec<TransitiveClusterHit>,
    ) -> usize {
        let compact_upper_len = match range {
            OrphanCentroidRange::RangeAMultiMember { .. }
                if self.max_centroid_len > self.native_max_centroid_len =>
            {
                let upper = u16::try_from(self.query.len().saturating_mul(4))
                    .unwrap_or(u16::MAX)
                    .min(self.max_centroid_len);
                (upper < self.max_centroid_len).then_some(upper)
            }
            _ => None,
        };
        let candidates = self.scan_orphan_centroid_range(&OrphanRangeScanSpec {
            view: sweep.view,
            pssm_prefilter: sweep.pssm_prefilter,
            seen_clusters,
            range,
            min_diag_floor: sweep.min_diag_floor,
            top_k: sweep.top_k,
            compact_upper_len,
        });
        if candidates.is_empty() {
            return 0;
        }
        for &c_idx in &candidates {
            if let Ok(raw_cid) = u32::try_from(c_idx) {
                seen_clusters.insert(raw_cid);
            }
        }
        let mut stage_hits: Vec<TransitiveClusterHit> = candidates
            .into_par_iter()
            .fold(Vec::new, |mut acc, c_idx| {
                if let Ok(raw_cid) = u32::try_from(c_idx)
                    && let Some(cid) = ClusterId::new(raw_cid)
                    && let Some(meta) = sweep.view.cluster_meta(cid)
                    && meta.centroid_len >= self.min_centroid_len
                    && meta.centroid_len <= self.max_centroid_len
                {
                    self.push_pass2_candidate_hits(
                        c_idx,
                        &meta,
                        sweep.pssm,
                        sweep.pssm_min_pct_id,
                        TwilightAcceptancePolicy::OrphanCentroidSweep,
                        &mut acc,
                    );
                }
                acc
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            });
        let added = stage_hits.len();
        if added > 0 {
            sort_homolog_hits(&mut stage_hits);
            hits.extend(stage_hits);
        }
        added
    }

    pub(super) fn run_orphan_centroid_fallback(
        &self,
        trigger: OrphanSweepTrigger,
        hits: &mut Vec<TransitiveClusterHit>,
        seen_clusters: &mut RoaringBitmap,
        seed_cache: &mut std::collections::HashMap<ClusterId, SeedCentroidEntry>,
    ) -> OrphanScanStats {
        let view = self.reader.index_view();
        let total_clusters = view.num_clusters();
        if seen_clusters.len() >= total_clusters as u64 {
            return OrphanScanStats::SKIPPED;
        }
        let pssm = self.build_orphan_fallback_pssm(hits, seed_cache);
        let pssm_prefilter = Pssm3MerDiagonalPrefilter::build(&pssm);
        if !pssm_prefilter.has_postings() {
            return OrphanScanStats::SKIPPED;
        }

        let sweep_policy = ShortQuerySweepPolicy::DEFAULT;
        let range_a_clusters = view.num_multi_clusters();
        let sweep = OrphanSweepCtx {
            view: &view,
            pssm: &pssm,
            pssm_prefilter: &pssm_prefilter,
            pssm_min_pct_id: self.pass2_min_pct_id(),
            min_diag_floor: sweep_policy.min_diag_floor(self.query.len()),
            top_k: self.budget_tier().orphan_fallback_top_k(),
        };
        let pre_a2_hits = hits.len();
        let mut scanned_a = false;
        let mut scanned_b = false;
        let mut range_a_added = 0usize;
        let mut range_b_added = 0usize;

        if range_a_clusters > 0 {
            scanned_a = true;
            range_a_added = self.run_orphan_range_stage(
                &sweep,
                OrphanCentroidRange::RangeAMultiMember {
                    end_cluster: range_a_clusters,
                },
                seen_clusters,
                hits,
            );
        }
        let combined_hits = hits
            .len()
            .saturating_add(self.params.external_seed_centroids.len());
        if sweep_policy.allows_range_b(trigger, combined_hits) && range_a_clusters < total_clusters
        {
            scanned_b = true;
            range_b_added = self.run_orphan_range_stage(
                &sweep,
                OrphanCentroidRange::RangeBSingletons {
                    start_cluster: range_a_clusters,
                    end_cluster: total_clusters,
                    multi_member_seq_end: view.header().multi_member_seq_end,
                },
                seen_clusters,
                hits,
            );
        }

        let a2_added = range_a_added + range_b_added;
        if a2_added > 0 {
            sort_homolog_hits(&mut hits[pre_a2_hits..]);
        }
        let max_ev = self.effective_pass3_max_e_value();
        let has_qual_a2 = a2_added > 0
            && hits[pre_a2_hits..]
                .iter()
                .any(|h| is_pass3_profile_qualified(h, max_ev));
        let run_followup = has_qual_a2
            && (pre_a2_hits < sweep_policy.range_b_hit_ceiling
                || self
                    .classify_pass3_trigger(hits, pre_a2_hits, a2_added)
                    .0
                    .should_run());
        let followup_added = if run_followup {
            self.run_profile_pass(
                hits,
                seen_clusters,
                ProfilePassOrigin::PostA2Followup { pre_a2_hits },
                true,
                seed_cache,
            )
        } else {
            0
        };
        let coverage = match (scanned_a, scanned_b) {
            (false, false) => OrphanScanCoverage::Skipped,
            (true, false) => OrphanScanCoverage::RangeAOnly,
            (false, true) => OrphanScanCoverage::RangeBOnly,
            (true, true) => OrphanScanCoverage::RangeAAndRangeB,
        };
        OrphanScanStats {
            coverage,
            range_a_added,
            range_b_added,
            followup_added,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum HitRankingOrder {
    Standard,
    AuditBidirectional,
}

#[inline]
pub(super) fn sort_homolog_hits(hits: &mut [TransitiveClusterHit]) {
    hits.sort_unstable_by(|a, b| {
        b.alignment_score
            .cmp(&a.alignment_score)
            .then_with(|| b.pct_id_aligned.cmp(&a.pct_id_aligned))
            .then_with(|| b.cov_query.cmp(&a.cov_query))
            .then_with(|| a.cluster_id.get().cmp(&b.cluster_id.get()))
            .then_with(|| a.query_span.start().cmp(&b.query_span.start()))
    });
}

/// Tight relative tie-band (`<= 2.0%` bit-score and audit weighted score) applied in Phase 2
/// of `sort_audit_homolog_hits` (`INV-PR4-TIEBAND-STAB-2`, `RW-14`).
const AUDIT_TIEBAND_MIN_PCT: i128 = 98;
const AUDIT_TIEBAND_BIT_SCORE_FRAC: f32 = 0.98;

#[inline]
fn audit_homolog_weighted_score(h: &TransitiveClusterHit) -> (i64, u8) {
    let bidir_cov = h.cov_query.min(h.cov_target);
    let bidir_weight = i64::from(50u32 + u32::from(bidir_cov) / 2);
    let non_singleton_mult = if h.member_count > 1 { 105i64 } else { 100i64 };
    let weighted_score = i64::from(h.alignment_score.max(0)) * bidir_weight * non_singleton_mult;
    (weighted_score, bidir_cov)
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct AuditHomologRankKey {
    weighted_score: i64,
    bidir_cov: u8,
    non_singleton: bool,
    pct_id_aligned: u8,
    cov_query: u8,
    cluster_id_rev: core::cmp::Reverse<u32>,
    query_start_rev: core::cmp::Reverse<u16>,
}

#[inline]
fn audit_homolog_rank_key(h: &TransitiveClusterHit) -> AuditHomologRankKey {
    let (weighted_score, bidir_cov) = audit_homolog_weighted_score(h);
    AuditHomologRankKey {
        weighted_score,
        bidir_cov,
        non_singleton: h.member_count > 1,
        pct_id_aligned: h.pct_id_aligned,
        cov_query: h.cov_query,
        cluster_id_rev: core::cmp::Reverse(h.cluster_id.get()),
        query_start_rev: core::cmp::Reverse(h.query_span.start().get()),
    }
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct AuditTieBandRankKey {
    depth_tier: pvault_core::types::ClusterDepthTier,
    reviewed_sprot_centroid: bool,
    member_count: u32,
    weighted_score: i64,
    bidir_cov: u8,
    pct_id_aligned: u8,
    cluster_id_rev: core::cmp::Reverse<u32>,
    query_start_rev: core::cmp::Reverse<u16>,
}

/// Deterministic MMseqs2-style bidirectional coverage (`min(cov_q, cov_t)`), non-singleton
/// (`1.05x`), and permutation-invariant Phase-2 `<= 2.0%` depth-first tie-band stabilization for
/// construct-audit homolog discovery (`INV-D1-EXACT-ANCHOR-4`, `INV-PR4-TIEBAND-STAB-2`).
pub(super) fn sort_audit_homolog_hits_with_classifier<F>(
    hits: &mut [TransitiveClusterHit],
    mut is_reviewed_sprot_centroid: F,
) where
    F: FnMut(&TransitiveClusterHit) -> bool,
{
    // Phase 1: strict total order establishing a unique permutation-invariant leader at `hits[0]`.
    hits.sort_unstable_by_key(|h| core::cmp::Reverse(audit_homolog_rank_key(h)));
    if hits.len() < 2 {
        return;
    }
    let top_span = hits[0].query_span;
    let top_bit_score = hits[0].bit_score;
    let (top_weighted, _) = audit_homolog_weighted_score(&hits[0]);
    if !top_bit_score.is_finite() || top_bit_score <= 0.0 || top_weighted <= 0 {
        return;
    }
    let min_bit_score = top_bit_score * AUDIT_TIEBAND_BIT_SCORE_FRAC;
    let min_weighted_x100 = i128::from(top_weighted) * AUDIT_TIEBAND_MIN_PCT;

    // Fast path: check if ANY overlapping secondary hit enters the tight `<= 2.0%` tie band before
    // performing any zero-copy `MetadataArena` accession lookups (`0 ns` on untied leaders).
    let mut has_tie_peer = false;
    for h in &hits[1..] {
        let (w, _) = audit_homolog_weighted_score(h);
        if i128::from(w) * 100 < min_weighted_x100 {
            // `hits` is sorted descending by `weighted_score`, so all subsequent entries are lower.
            break;
        }
        if h.bit_score.is_finite()
            && h.bit_score >= min_bit_score
            && spans1_overlap(h.query_span, top_span, 10)
        {
            has_tie_peer = true;
            break;
        }
    }
    if !has_tie_peer {
        return;
    }

    // Phase 2: strict total-order selection within the tight `<= 2.0%` tie band relative to
    // canonical `hits[0]`, ranking `ClusterDepthTier` strictly ahead of centroid accession tier.
    let mut best_idx = 0usize;
    let mut best_key: Option<AuditTieBandRankKey> = None;
    for (idx, h) in hits.iter().enumerate() {
        let (w, bidir_cov) = audit_homolog_weighted_score(h);
        if i128::from(w) * 100 < min_weighted_x100 {
            break;
        }
        if !h.bit_score.is_finite()
            || h.bit_score < min_bit_score
            || (idx > 0 && !spans1_overlap(h.query_span, top_span, 10))
        {
            continue;
        }
        let cand_key = AuditTieBandRankKey {
            depth_tier: pvault_core::types::ClusterDepthTier::from_member_count(h.member_count),
            reviewed_sprot_centroid: is_reviewed_sprot_centroid(h),
            member_count: h.member_count,
            weighted_score: w,
            bidir_cov,
            pct_id_aligned: h.pct_id_aligned,
            cluster_id_rev: core::cmp::Reverse(h.cluster_id.get()),
            query_start_rev: core::cmp::Reverse(h.query_span.start().get()),
        };
        if best_key.is_none_or(|prev| cand_key > prev) {
            best_key = Some(cand_key);
            best_idx = idx;
        }
    }
    if best_idx > 0 {
        hits[0..=best_idx].rotate_right(1);
    }
}

#[inline]
pub(super) fn sort_audit_homolog_hits_for_reader<S: VaultStorage>(
    reader: &VaultReader<S>,
    hits: &mut [TransitiveClusterHit],
) {
    let meta = reader.metadata();
    sort_audit_homolog_hits_with_classifier(hits, |h| {
        pvault_core::types::ReferenceAccessionTier::classify(
            meta.get_accession(h.centroid_seq_id).ok().as_deref(),
        )
        .is_reviewed_swissprot()
    });
}

#[inline]
fn sort_hits_with_order<S: VaultStorage>(
    reader: Option<&VaultReader<S>>,
    hits: &mut [TransitiveClusterHit],
    order: HitRankingOrder,
) {
    match order {
        HitRankingOrder::Standard => sort_homolog_hits(hits),
        HitRankingOrder::AuditBidirectional => {
            if let Some(r) = reader {
                sort_audit_homolog_hits_for_reader(r, hits);
            } else {
                sort_audit_homolog_hits_with_classifier(hits, |_| false);
            }
        }
    }
}

/// Partitions up to 16 non-overlapping domain-leading hits (`span.len() >= 15`, slack `10 aa`)
/// to the front of `hits`, preserving relative order within both partitions.
pub(crate) fn partition_domain_leaders_first_by<T: Clone>(
    hits: &mut [T],
    span_of: impl Fn(&T) -> ConstructSpan1,
) {
    if hits.len() <= 2 {
        return;
    }
    let primary_span = span_of(&hits[0]);
    if hits[1..]
        .iter()
        .all(|h| spans1_overlap(primary_span, span_of(h), 10))
    {
        return;
    }
    let mut leaders: Vec<T> = Vec::with_capacity(8);
    let mut rest: Vec<T> = Vec::with_capacity(hits.len());
    for hit in hits.iter().cloned() {
        let span = span_of(&hit);
        if leaders.len() < 16
            && span.len() >= 15
            && !leaders.iter().any(|l| spans1_overlap(span_of(l), span, 10))
        {
            leaders.push(hit);
        } else {
            rest.push(hit);
        }
    }
    let leader_len = leaders.len();
    for (dst, src) in hits[..leader_len].iter_mut().zip(leaders) {
        *dst = src;
    }
    for (dst, src) in hits[leader_len..].iter_mut().zip(rest) {
        *dst = src;
    }
}

fn partition_domain_leaders_first(hits: &mut [TransitiveClusterHit]) {
    partition_domain_leaders_first_by(hits, |h| h.query_span);
}

/// Canonical `MMseqs2` / `ColabFold` search-stage per-column `--diff` depth floor
/// (Steinegger & Söding 2017, *Nat. Biotechnol.* 35:1026; `mmseqs filterresult --diff 1000`).
/// Contiguous query segments of length `>= MIN_UNCOVERED_DOMAIN_LEN` whose member depth sits
/// below this floor alongside a deep domain trigger a length-unconstrained sub-domain search
/// (`min_len = 20`) so shorter standalone accessory domains (e.g., BRAF RBD/CRD, Src SH3/SH2)
/// are recalled even when full-length orthologs cover the entire query (`INV-CF-PERCOL-DIFF-BALANCER-1`).
pub(crate) const MMSEQS_SEARCH_DIFF: u32 = 1_000;

fn collect_deficit_segments(
    col_member_depth: &[u32],
    threshold: u32,
    max_seg_len: usize,
) -> Vec<(usize, usize)> {
    let query_len = col_member_depth.len();
    let mut segments = Vec::new();
    let mut cur_start: Option<usize> = None;
    for (idx, &depth) in col_member_depth.iter().enumerate() {
        if depth < threshold {
            if cur_start.is_none() {
                cur_start = Some(idx);
            }
        } else if let Some(s0) = cur_start.take() {
            let len = idx.saturating_sub(s0);
            if len >= MIN_UNCOVERED_DOMAIN_LEN && len <= max_seg_len {
                segments.push((s0, idx));
            }
        }
    }
    if let Some(s0) = cur_start {
        let len = query_len.saturating_sub(s0);
        if len >= MIN_UNCOVERED_DOMAIN_LEN && len <= max_seg_len {
            segments.push((s0, query_len));
        }
    }
    segments.sort_unstable_by(|a, b| (b.1 - b.0).cmp(&(a.1 - a.0)).then_with(|| a.0.cmp(&b.0)));
    segments.truncate(MAX_UNCOVERED_DOMAIN_SPANS);
    segments
}

/// Unit used by [`extract_undersampled_domain_segments`] to accumulate per-column search depth
/// against [`MMSEQS_SEARCH_DIFF`] (`INV-SEARCH-CLUSTER-DIFF-7`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SearchDiffUnit {
    /// Exact `MMseqs2 filterresult --diff 1000`: 1 unit per distinct `UniRef30` cluster
    /// (`TwoPassForced | ThreePassIterative`, `ColabFold` MSA synthesis).
    ClusterCount = 1,
    /// Legacy member-weighted depth preserved strictly for `SinglePassFast | TwoPassAdaptive`
    /// so VEP, epistasis pooling, and construct audit remain 100% isolated.
    MemberCount = 2,
}

#[inline]
const fn search_diff_unit_for_mode(pass_mode: HomologSearchPassMode) -> SearchDiffUnit {
    match pass_mode {
        HomologSearchPassMode::TwoPassForced | HomologSearchPassMode::ThreePassIterative => {
            SearchDiffUnit::ClusterCount
        }
        HomologSearchPassMode::SinglePassFast | HomologSearchPassMode::TwoPassAdaptive => {
            SearchDiffUnit::MemberCount
        }
    }
}

fn extract_undersampled_domain_segments(
    query_len: usize,
    hits: &[TransitiveClusterHit],
    default_min_centroid_len: u16,
    diff_unit: SearchDiffUnit,
) -> Vec<(usize, usize)> {
    let mut col_depth = vec![0u32; query_len];
    for hit in hits {
        let s0 = usize::from(hit.query_span.start_1based() - 1).min(query_len);
        let e0 = usize::from(hit.query_span.end_1based()).min(query_len);
        let weight = match diff_unit {
            SearchDiffUnit::ClusterCount => 1u32,
            SearchDiffUnit::MemberCount => hit.member_count.max(1),
        };
        for slot in &mut col_depth[s0..e0] {
            *slot = slot.saturating_add(weight);
        }
    }
    let max_col_depth = col_depth.iter().copied().max().unwrap_or(0);
    // When at least one domain is deep (`>= MMSEQS_SEARCH_DIFF`) and the full-length search's
    // native `40%` centroid length floor (`default_min_centroid_len > 20`) excluded shorter
    // standalone domains, recall contiguous deficit segments strictly shorter than `query_len`.
    // Under cluster-unit `--diff 1000`, cap the deficit ceiling at `min(MMSEQS_SEARCH_DIFF,
    // max_col_depth / 2)` (matching `has_column_depth_imbalance`) so normal 10-40% terminal
    // fraying on single-domain families (e.g. `8RUC_A` `rbcL`) never fires spurious `min_len=20`
    // sub-searches while genuine multi-domain accessory regions (`BRAF` `RBD`/`CRD`, `EGFR`
    // `L1..CR2`) still trigger at full `MMSEQS_SEARCH_DIFF = 1,000`.
    let (threshold, max_seg_len) =
        if max_col_depth >= MMSEQS_SEARCH_DIFF && default_min_centroid_len > 20 {
            let t = match diff_unit {
                SearchDiffUnit::ClusterCount => MMSEQS_SEARCH_DIFF.min(max_col_depth / 2).max(1),
                SearchDiffUnit::MemberCount => MMSEQS_SEARCH_DIFF,
            };
            (t, query_len.saturating_sub(1))
        } else {
            (1u32, query_len)
        };
    collect_deficit_segments(&col_depth, threshold, max_seg_len)
}

struct AdaptiveHostStageState<'a> {
    hits: &'a mut Vec<TransitiveClusterHit>,
    pass1_tier_end: &'a mut usize,
    seen_clusters: &'a mut RoaringBitmap,
    seed_cache: &'a mut std::collections::HashMap<ClusterId, SeedCentroidEntry>,
    initialized_tracking: &'a mut bool,
}

fn run_adaptive_host_containment_stage<S: VaultStorage>(
    ctx: &mut HomologSearchContext<'_, S>,
    cfg: ExcisedHostContainmentConfig,
    state: &mut AdaptiveHostStageState<'_>,
) {
    let native_min = ctx.min_centroid_len;
    let native_max = ctx.native_max_centroid_len;
    let pre_host_hits_len = state.hits.len();
    let pass1b_added =
        ctx.run_disjoint_host_containment_pass1b(cfg, state.hits, state.seen_clusters);
    *state.initialized_tracking = true;
    // Keep Tier 1 (`hits[..pass1_tier_end]`: direct BLOSUM62 Pass 1 + Pass 1b) strictly ahead of
    // Tier 2 (`hits[pass1_tier_end..]`: iterative PSSM Pass 2/3/A2) so profile-scaled multi-domain
    // hosts never displace direct native orthologs in heterodimer pairing or template seeding.
    if pass1b_added > 0 {
        let tier_end = (*state.pass1_tier_end).min(state.hits.len());
        state.hits[tier_end..].rotate_right(pass1b_added);
        *state.pass1_tier_end = tier_end + pass1b_added;
        sort_homolog_hits(&mut state.hits[..*state.pass1_tier_end]);
    }
    // Run disjoint host Pass 2b / 3b strictly over `(native_max + 1)..=cfg.max_host_len` so
    // `200..4,096 aa` proteins never evict native-length clusters from Stage-0/1 TopK shortlists.
    if ctx.should_run_pass2(state.hits) {
        state.seed_cache.reserve(MAX_PASS1_PROFILE_SEEDS * 2);
        let host_pass1_len = state.hits.len();
        let host_pass2_added = ctx.run_profile_pass(
            state.hits,
            state.seen_clusters,
            ProfilePassOrigin::Pass2,
            false,
            state.seed_cache,
        );
        let (p3_dec, _) = ctx.classify_pass3_trigger(state.hits, host_pass1_len, host_pass2_added);
        if p3_dec.should_run() {
            let _ = ctx.run_profile_pass(
                state.hits,
                state.seen_clusters,
                ProfilePassOrigin::Pass3Frontier {
                    frontier_offset: host_pass1_len,
                },
                p3_dec.is_shallow(),
                state.seed_cache,
            );
        }
        // If native Pass 1 had zero seeds, also let rescued host seeds sweep the native length
        // band `native_min..=native_max` once to recover distant single-domain twilight homologs.
        if pre_host_hits_len == 0 && !state.hits.is_empty() {
            ctx.min_centroid_len = native_min;
            ctx.max_centroid_len = native_max;
            let _ = ctx.run_profile_pass(
                state.hits,
                state.seen_clusters,
                ProfilePassOrigin::Pass2,
                false,
                state.seed_cache,
            );
        }
    }
    ctx.min_centroid_len = native_min;
    ctx.max_centroid_len = cfg.max_host_len;
    if state.hits.len() > *state.pass1_tier_end {
        sort_homolog_hits(&mut state.hits[*state.pass1_tier_end..]);
    }
}

pub(super) fn run_window_homolog_search_with_stats<S: VaultStorage>(
    reader: &VaultReader<S>,
    window_query: &[Residue],
    params: &HomologSearchParams<'_>,
    centroid_len_bounds: (u16, u16),
    full_query_len: usize,
    orphan_policy: OrphanFallbackPolicy,
) -> (Vec<TransitiveClusterHit>, OrphanScanStats) {
    let mut ctx = HomologSearchContext::new_with_bounds_and_full_len(
        reader,
        window_query,
        params,
        centroid_len_bounds,
        full_query_len,
    );
    let mut hits = ctx.run_pass1();
    sort_homolog_hits(&mut hits);
    let mut pass1_tier_end = hits.len();
    let mut seen_clusters = RoaringBitmap::new();
    let mut seed_cache = std::collections::HashMap::new();
    let mut initialized_tracking = false;
    // Phase A: complete native-length Pass 2 / Pass 3 strictly inside `native_min..=native_max`
    // before evaluating adaptive excised-domain host containment, protecting deep native short
    // domain families from Stage-0/1 TopK eviction by `200..4,096 aa` multi-domain proteins.
    if ctx.should_run_pass2(&hits) {
        for hit in &hits {
            seen_clusters.insert(hit.cluster_id.get());
        }
        initialized_tracking = true;
        seed_cache.reserve(MAX_PASS1_PROFILE_SEEDS * 2);
        let pass1_len = hits.len();
        let pass2_added = ctx.run_profile_pass(
            &mut hits,
            &mut seen_clusters,
            ProfilePassOrigin::Pass2,
            false,
            &mut seed_cache,
        );
        let (p3_dec, _) = ctx.classify_pass3_trigger(&hits, pass1_len, pass2_added);
        if p3_dec.should_run() {
            let _ = ctx.run_profile_pass(
                &mut hits,
                &mut seen_clusters,
                ProfilePassOrigin::Pass3Frontier {
                    frontier_offset: pass1_len,
                },
                p3_dec.is_shallow(),
                &mut seed_cache,
            );
        }
    }
    // Phase B: if post-native search is still sparse on an eligible excised domain, run disjoint
    // multi-domain host containment strictly over `(native_max + 1)..=cfg.max_host_len`.
    if let Some(cfg) = ctx.eligible_host_containment_config(&hits) {
        let mut stage_state = AdaptiveHostStageState {
            hits: &mut hits,
            pass1_tier_end: &mut pass1_tier_end,
            seen_clusters: &mut seen_clusters,
            seed_cache: &mut seed_cache,
            initialized_tracking: &mut initialized_tracking,
        };
        run_adaptive_host_containment_stage(&mut ctx, cfg, &mut stage_state);
    }
    let orphan_trigger = ctx.classify_orphan_sweep_trigger(&hits, orphan_policy);
    let orphan_stats = if orphan_trigger.is_enabled() {
        if !initialized_tracking {
            for hit in &hits {
                seen_clusters.insert(hit.cluster_id.get());
            }
            seed_cache.reserve(MAX_PASS1_PROFILE_SEEDS * 2);
        }
        // Short-query remote-breadth sweep scans native-length centroids only (`<= native_max`)
        // so `4,096 aa` multi-domain hosts never bloat scan latency or crowd out native short
        // domain homologs in the TopK shortlist.
        let saved_max_len = ctx.max_centroid_len;
        if orphan_trigger == OrphanSweepTrigger::ShortQueryRemoteBreadthSparse {
            ctx.max_centroid_len = ctx.native_max_centroid_len;
        }
        let stats = ctx.run_orphan_centroid_fallback(
            orphan_trigger,
            &mut hits,
            &mut seen_clusters,
            &mut seed_cache,
        );
        ctx.max_centroid_len = saved_max_len;
        if stats.range_a_added + stats.range_b_added + stats.followup_added > 0
            && hits.len() > pass1_tier_end
        {
            sort_homolog_hits(&mut hits[pass1_tier_end..]);
        }
        stats
    } else {
        OrphanScanStats::SKIPPED
    };
    (hits, orphan_stats)
}

pub(super) fn run_window_homolog_search<S: VaultStorage>(
    reader: &VaultReader<S>,
    window_query: &[Residue],
    params: &HomologSearchParams<'_>,
    centroid_len_bounds: (u16, u16),
    full_query_len: usize,
    orphan_policy: OrphanFallbackPolicy,
) -> Vec<TransitiveClusterHit> {
    run_window_homolog_search_with_stats(
        reader,
        window_query,
        params,
        centroid_len_bounds,
        full_query_len,
        orphan_policy,
    )
    .0
}

#[inline]
const fn is_strong_bidirectional_native_hit(hit: &TransitiveClusterHit) -> bool {
    hit.pct_id_aligned >= 50 && hit.cov_query >= 70 && hit.cov_target >= 50
}

fn merge_audit_pass1_with_host_containment<S: VaultStorage>(
    reader: &VaultReader<S>,
    ctx: &mut HomologSearchContext<'_, S>,
    hits: &mut Vec<TransitiveClusterHit>,
) {
    let has_strong_native_multimember = hits
        .iter()
        .any(|h| h.member_count >= 2 && is_strong_bidirectional_native_hit(h));
    if has_strong_native_multimember {
        sort_audit_homolog_hits_for_reader(reader, hits);
        return;
    }
    let Some(cfg) = ctx.eligible_host_containment_config(hits) else {
        sort_audit_homolog_hits_for_reader(reader, hits);
        return;
    };
    let native_count = hits.len();
    let has_strong_native_anchor = hits.iter().any(is_strong_bidirectional_native_hit);
    let mut seen = RoaringBitmap::new();
    let added = ctx.run_disjoint_host_containment_pass1b(cfg, hits, &mut seen);
    if added > 0 && has_strong_native_anchor {
        sort_audit_homolog_hits_for_reader(reader, &mut hits[..native_count]);
        sort_audit_homolog_hits_for_reader(reader, &mut hits[native_count..]);
    } else {
        sort_audit_homolog_hits_for_reader(reader, hits);
    }
}

pub(super) fn run_audit_window_search_with_provenance<S: VaultStorage>(
    reader: &VaultReader<S>,
    window_query: &[Residue],
    params: &HomologSearchParams<'_>,
    centroid_len_bounds: (u16, u16),
    full_query_len: usize,
    orphan_policy: OrphanFallbackPolicy,
) -> (Vec<TransitiveClusterHit>, bool) {
    if !matches!(
        params.pass_mode,
        HomologSearchPassMode::TwoPassForced | HomologSearchPassMode::ThreePassIterative
    ) {
        let mut ctx = HomologSearchContext::new_with_bounds_and_full_len(
            reader,
            window_query,
            params,
            centroid_len_bounds,
            full_query_len,
        );
        if let Some(mut fast_hits) = ctx.try_fast_audit_pass1() {
            merge_audit_pass1_with_host_containment(reader, &mut ctx, &mut fast_hits);
            return (fast_hits, true);
        }
        let mut pass1_hits = ctx.run_pass1();
        merge_audit_pass1_with_host_containment(reader, &mut ctx, &mut pass1_hits);
        if !pass1_hits.is_empty() || params.external_seed_centroids.is_empty() {
            return (pass1_hits, true);
        }
    }
    let mut hits = run_window_homolog_search(
        reader,
        window_query,
        params,
        centroid_len_bounds,
        full_query_len,
        orphan_policy,
    );
    sort_audit_homolog_hits_for_reader(reader, &mut hits);
    (hits, false)
}

pub(super) fn run_audit_window_search<S: VaultStorage>(
    reader: &VaultReader<S>,
    window_query: &[Residue],
    params: &HomologSearchParams<'_>,
    centroid_len_bounds: (u16, u16),
    full_query_len: usize,
    orphan_policy: OrphanFallbackPolicy,
) -> Vec<TransitiveClusterHit> {
    run_audit_window_search_with_provenance(
        reader,
        window_query,
        params,
        centroid_len_bounds,
        full_query_len,
        orphan_policy,
    )
    .0
}

pub(super) fn finalize_multidomain_homolog_hits_with_provenance<S: VaultStorage, F>(
    reader: Option<&VaultReader<S>>,
    query: &[Residue],
    params: &HomologSearchParams<'_>,
    default_bounds: (u16, u16),
    ranking_order: HitRankingOrder,
    hits: &mut Vec<TransitiveClusterHit>,
    mut sub_search: F,
) -> bool
where
    F: FnMut(&[Residue], (u16, u16)) -> Vec<TransitiveClusterHit>,
{
    let full_len = query.len();
    let mut modified_by_sub_search = false;
    if hits.is_empty() && full_len >= 60 && default_bounds.0 > 20 {
        *hits = sub_search(query, (20, default_bounds.1));
        sort_hits_with_order(reader, hits, ranking_order);
        modified_by_sub_search = true;
    }
    if hits.is_empty() || full_len < 60 {
        return modified_by_sub_search;
    }
    let undersampled = extract_undersampled_domain_segments(
        full_len,
        hits,
        default_bounds.0,
        search_diff_unit_for_mode(params.pass_mode),
    );
    if undersampled.is_empty() {
        partition_domain_leaders_first(hits);
        return modified_by_sub_search;
    }
    let mut added_any = false;
    for (seg_s0, seg_e0) in undersampled {
        let seg_len = seg_e0 - seg_s0;
        let max_possible_cov = u8::try_from(((seg_len * 100) / full_len).min(100)).unwrap_or(100);
        if params.min_cov > max_possible_cov {
            continue;
        }
        let seg_bounds = (20, homolog_centroid_len_bounds(seg_len).1);
        let sub_hits = sub_search(&query[seg_s0..seg_e0], seg_bounds);
        let off_u16 = u16::try_from(seg_s0).unwrap_or(u16::MAX);
        for mut sh in sub_hits {
            sh.query_to_centroid.start_pos = sh.query_to_centroid.start_pos.saturating_add(off_u16);
            let Some(shifted_span) = sh.query_span.checked_shift(off_u16) else {
                continue;
            };
            sh.query_span = shifted_span;
            if sh.cov_query < params.min_cov {
                continue;
            }
            let is_dup = hits.iter().any(|eh| {
                eh.cluster_id == sh.cluster_id && spans1_overlap(eh.query_span, shifted_span, 10)
            });
            if !is_dup {
                hits.push(sh);
                added_any = true;
            }
        }
    }
    if added_any {
        sort_hits_with_order(reader, hits, ranking_order);
        modified_by_sub_search = true;
    }
    partition_domain_leaders_first(hits);
    modified_by_sub_search
}

pub(super) fn finalize_multidomain_homolog_hits<S: VaultStorage, F>(
    reader: Option<&VaultReader<S>>,
    query: &[Residue],
    params: &HomologSearchParams<'_>,
    default_bounds: (u16, u16),
    ranking_order: HitRankingOrder,
    hits: &mut Vec<TransitiveClusterHit>,
    sub_search: F,
) where
    F: FnMut(&[Residue], (u16, u16)) -> Vec<TransitiveClusterHit>,
{
    let _ = finalize_multidomain_homolog_hits_with_provenance(
        reader,
        query,
        params,
        default_bounds,
        ranking_order,
        hits,
        sub_search,
    );
}

/// Upper query-length ceiling (`512 aa`, matching the `64 × 8`-residue band modulus of
/// [`Pssm3MerDiagonalPrefilter`]) for `Pass1Only` MMseqs2-style prefilter ranking
/// (`INV-LANE7-PASS1ONLY-MMSEQS-PREFILTER-3`). Queries `> 512 aa` fall back unconditionally to
/// exact un-stopped `QueryKmerScorer`.
const POOLING_PSSM3MER_MAX_QUERY_LEN: usize = 512;
/// Parallel rank-ordered chunk width inside `Pass1Only` pooling DP.
const POOLING_RANKED_DP_CHUNK_SIZE: usize = 16;
/// Minimum evaluated candidates and consecutive rank-ordered misses required before halting
/// `Pass1Only` chunked DP (`INV-LANE7-PASS1ONLY-MMSEQS-PREFILTER-3`).
const POOLING_RANKED_DP_MISS_STOP: usize = 48;

/// Closed 1-byte mode governing Pass-1 prefilter & DP execution inside
/// [`run_pooling_pass1_search`] (`INV-LANE7-POOL-REDUNDANCY-ELIM-2`,
/// `INV-LANE7-PASS1ONLY-MMSEQS-PREFILTER-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PoolingPass1PrefilterMode {
    /// Exact `QueryKmerScorer` top-256 shortlist + `push_pass1_candidate_hits` + full un-stopped
    /// evaluation (`FullAdaptive`: `0.0 ULP` algebraic bit-identity with baseline).
    ExactQueryKmerFull = 0,
    /// `Pass1Only` pre-flight audit acceleration: single-hit `align_pass1_candidate` + L1D
    /// `Pssm3MerDiagonalPrefilter` shortlist ranking & deterministic rank-ordered chunked DP
    /// (falling back automatically to un-stopped `QueryKmerScorer` outside `15..=512 aa` or when
    /// `!has_postings()`).
    Pass1OnlyMmseqsPssm3MerAdaptive = 1,
}

const _: () = assert!(core::mem::size_of::<PoolingPass1PrefilterMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PoolingPass1PrefilterMode>>() == 1);

/// Cohesive request bundle for [`run_pooling_pass1_search`] (`INV-LANE7-STAGE1-REUSE-1`,
/// `INV-LANE7-POOL-REDUNDANCY-ELIM-2`, `INV-LANE7-PASS1ONLY-MMSEQS-PREFILTER-3`).
#[derive(Copy, Clone)]
pub(crate) struct PoolingPass1SearchSpec<'a> {
    pub(crate) search_params: &'a HomologSearchParams<'a>,
    pub(crate) prefilter_mode: PoolingPass1PrefilterMode,
    /// Set strictly when `primary_cluster_id` has byte-exact centroid equality with `anchor_residues`
    /// and is admitted by `filtered_seqs`; actual self-DP and `finalize_multidomain_homolog_hits`
    /// skipping is gated further by [`certify_primary_self_skip`].
    pub(crate) exact_primary_anchor_cid: Option<ClusterId>,
    /// Pre-verified vault/sequence/filter-matched Stage-1 Pass-1 hits (validated per-hit inside
    /// [`build_validated_reused_hit_index`] against `HomologSearchContext`).
    pub(crate) precomputed_hits: Option<&'a [TransitiveClusterHit]>,
}

/// Exact De Morgan predicate matching `push_pass1_candidate_hits`'s tandem-repeat flank entry
/// condition (`INV-LANE7-STAGE1-REUSE-1`): returns `true` iff `hit.query_span` leaves enough
/// uncovered flank length on either side of `anchor_len` that `push_pass1_candidate_hits` would
/// probe secondary repeat alignments.
#[inline]
fn has_unprobed_repeat_flank_room(hit: &TransitiveClusterHit, anchor_len: usize) -> bool {
    let min_repeat_seg = usize::from(hit.centroid_len).div_ceil(2).max(20);
    let p_s0 = usize::from(hit.query_span.start_1based().saturating_sub(1));
    let p_e0 = usize::from(hit.query_span.end_1based()).min(anchor_len);
    p_e0 > p_s0
        && (p_e0 - p_s0) >= 15
        && (p_s0 >= min_repeat_seg || anchor_len.saturating_sub(p_e0) >= min_repeat_seg)
}

#[inline]
fn is_better_reused_hit(cand: &TransitiveClusterHit, existing: &TransitiveClusterHit) -> bool {
    (
        cand.alignment_score,
        cand.pct_id_aligned,
        cand.cov_query,
        core::cmp::Reverse(cand.query_span.start()),
    ) > (
        existing.alignment_score,
        existing.pct_id_aligned,
        existing.cov_query,
        core::cmp::Reverse(existing.query_span.start()),
    )
}

/// Validates and indexes `precomputed_hits` against `ctx`'s active vault metadata, native centroid
/// length bounds, `min_pass1_score_for_len`, statistical gates, and `ExactQueryKmerFull` flank-repeat
/// guard (`INV-LANE7-STAGE1-REUSE-1`). Returns a strictly ascending `(cluster_id, hit_idx)` table.
fn build_validated_reused_hit_index<S: VaultStorage>(
    ctx: &HomologSearchContext<'_, S>,
    precomputed_hits: Option<&[TransitiveClusterHit]>,
    prefilter_mode: PoolingPass1PrefilterMode,
) -> Vec<(u32, usize)> {
    let Some(hits) = precomputed_hits else {
        return Vec::new();
    };
    if hits.is_empty() {
        return Vec::new();
    }
    let view = ctx.reader.index_view();
    let anchor_len = ctx.query.len();
    let mut entries: Vec<(u32, usize)> = Vec::with_capacity(hits.len());
    for (idx, h) in hits.iter().enumerate() {
        let Some(meta) = view.cluster_meta(h.cluster_id) else {
            continue;
        };
        if meta.first_seq_id != h.centroid_seq_id.get()
            || meta.centroid_len != h.centroid_len
            || meta.member_count != h.member_count
        {
            continue;
        }
        if h.centroid_len < ctx.min_centroid_len || h.centroid_len > ctx.max_centroid_len {
            continue;
        }
        let min_score = ctx
            .evalue_policy()
            .prefilter_min_half_bits(SearchEValueStage::Pass1Blosum62, h.centroid_len)
            .max(1);
        if h.aln_len == 0
            || h.alignment_score < min_score
            || !h.e_value.is_finite()
            || h.e_value < 0.0
            || !h.bit_score.is_finite()
            || h.bit_score <= 0.0
            || h.pct_id_to_query < ctx.params.min_pct_id
            || ctx
                .params
                .max_e_value
                .is_some_and(|ev| h.e_value > ev.get())
            || usize::from(h.query_span.end_1based()) > anchor_len
        {
            continue;
        }
        if prefilter_mode == PoolingPass1PrefilterMode::ExactQueryKmerFull
            && has_unprobed_repeat_flank_room(h, anchor_len)
        {
            continue;
        }
        entries.push((h.cluster_id.get(), idx));
    }
    entries.sort_unstable_by_key(|&(cid, _)| cid);
    let mut deduped: Vec<(u32, usize)> = Vec::with_capacity(entries.len());
    for (cid, idx) in entries {
        if let Some(last) = deduped.last_mut()
            && last.0 == cid
        {
            if is_better_reused_hit(&hits[idx], &hits[last.1]) {
                last.1 = idx;
            }
        } else {
            deduped.push((cid, idx));
        }
    }
    deduped
}

#[inline]
fn sum_self_diagonal_score(
    query: &[Residue],
    comp_bias: Option<&[i8]>,
    target_bias: Option<&[i8]>,
) -> Option<i32> {
    let mut s_self = 0i32;
    for (i, &res) in query.iter().enumerate() {
        let code = res.as_usize();
        if code >= 20 {
            return None;
        }
        let q_bias = comp_bias.and_then(|b| b.get(i).copied()).unwrap_or(0);
        let eff_bias = match target_bias {
            Some(tb) => q_bias.min(tb.get(i).copied().unwrap_or(0)),
            None => q_bias,
        };
        let d_i = i32::from(BLOSUM62_SCORES[code][code]) + i32::from(eff_bias);
        if d_i <= 0 {
            return None;
        }
        s_self = s_self.checked_add(d_i)?;
    }
    Some(s_self)
}

/// Certifies whether `exact_primary_anchor_cid` is algebraically guaranteed to achieve the unique
/// global maximum Local Smith–Waterman score along the ungapped `[0, L)` self-diagonal and clear
/// `finalize_hit` (`INV-LANE7-POOL-REDUNDANCY-ELIM-2`).
///
/// When [`TargetCompBiasMode::Seg20AndLocalSlidingWindow20`] is active, fails closed (`None`)
/// whenever any `SEG-20` low-complexity window fires on `ctx.query` (since DP masks those columns
/// to `Residue::X`), and checks the exact symmetric envelope `min(bias_Q[i], bias_T[i])` across
/// all `0..L`.
pub(super) fn certify_primary_self_skip<S: VaultStorage>(
    ctx: &HomologSearchContext<'_, S>,
    exact_primary_anchor_cid: Option<ClusterId>,
    primary_in_candidates: bool,
) -> Option<ClusterId> {
    let cid = exact_primary_anchor_cid?;
    if !primary_in_candidates || ctx.query.is_empty() {
        return None;
    }
    let meta = ctx.reader.index_view().cluster_meta(cid)?;
    let l_u16 = u16::try_from(ctx.query.len()).ok()?;
    if meta.centroid_len != l_u16
        || meta.centroid_len < ctx.min_centroid_len
        || meta.centroid_len > ctx.max_centroid_len
    {
        return None;
    }
    let comp_bias = ctx.precomputed_comp_bias();
    let s_self = match ctx.target_comp_bias_mode() {
        TargetCompBiasMode::Disabled => sum_self_diagonal_score(ctx.query, comp_bias, None)?,
        TargetCompBiasMode::Seg20AndLocalSlidingWindow20 => with_tls_aligner_scratch(|scratch| {
            let (state, target_bias) = scratch.prepare_target_seg20_and_comp_bias(ctx.query);
            match state {
                TargetMaskAndBiasState::MaskedOnly | TargetMaskAndBiasState::MaskedAndBiased => {
                    None
                }
                TargetMaskAndBiasState::Clean => {
                    sum_self_diagonal_score(ctx.query, comp_bias, None)
                }
                TargetMaskAndBiasState::BiasOnly => {
                    sum_self_diagonal_score(ctx.query, comp_bias, Some(target_bias))
                }
            }
        })?,
    };
    let ev_policy = ctx.evalue_policy();
    if s_self
        < ev_policy
            .prefilter_min_half_bits(SearchEValueStage::Pass1Blosum62, l_u16)
            .max(1)
    {
        return None;
    }
    let ka = compute_karlin_altschul_stats_with_num_seqs(
        s_self,
        ctx.full_query_len_u16,
        l_u16,
        ctx.db_total_residues,
        ctx.db_num_seqs,
    );
    ev_policy
        .passes_final_e_value_gate(
            SearchEValueStage::Pass1Blosum62,
            &FinalEValueGateInput {
                centroid_len: l_u16,
                ka_e_value: ka.e_value,
                effective_pct: 100,
                pct_id_aligned: 100,
                passes_global_cov: true,
                passes_domain_unit: false,
            },
        )
        .then_some(cid)
}

#[inline]
fn lookup_reused_hit<'a>(
    raw_cid: u32,
    reused_by_cid: &[(u32, usize)],
    reused_hits: &'a [TransitiveClusterHit],
) -> Option<&'a TransitiveClusterHit> {
    let pos = reused_by_cid
        .binary_search_by_key(&raw_cid, |&(k, _)| k)
        .ok()?;
    reused_hits.get(reused_by_cid[pos].1)
}

struct PoolingCandidateEvalCtx<'a> {
    prefilter_mode: PoolingPass1PrefilterMode,
    certified_skip_cid: Option<ClusterId>,
    reused_hits: &'a [TransitiveClusterHit],
    reused_by_cid: &'a [(u32, usize)],
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "c_idx is bounded by view.num_clusters() <= u32::MAX"
)]
fn eval_pooling_unranked_candidates<S: VaultStorage>(
    ctx: &HomologSearchContext<'_, S>,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    candidates: Vec<usize>,
    eval: &PoolingCandidateEvalCtx<'_>,
) -> Vec<TransitiveClusterHit> {
    candidates
        .into_par_iter()
        .fold(Vec::new, |mut acc, c_idx| {
            let raw_cid = c_idx as u32;
            let Some(cid) = ClusterId::new(raw_cid) else {
                return acc;
            };
            if eval.certified_skip_cid == Some(cid) {
                return acc;
            }
            if let Some(hit) = lookup_reused_hit(raw_cid, eval.reused_by_cid, eval.reused_hits) {
                acc.push(hit.clone());
                return acc;
            }
            let Some(meta) = view.cluster_meta(cid) else {
                return acc;
            };
            if ctx.enforce_len_bounds_on_small_vault
                && (meta.centroid_len < ctx.min_centroid_len
                    || meta.centroid_len > ctx.max_centroid_len)
            {
                return acc;
            }
            with_tls_aligner_scratch(|scratch| match eval.prefilter_mode {
                PoolingPass1PrefilterMode::ExactQueryKmerFull => {
                    ctx.push_pass1_candidate_hits(c_idx, &meta, scratch, &mut acc);
                }
                PoolingPass1PrefilterMode::Pass1OnlyMmseqsPssm3MerAdaptive => {
                    if let Some(hit) = ctx.align_pass1_candidate(c_idx, &meta, scratch) {
                        acc.push(hit);
                    }
                }
            });
            acc
        })
        .reduce(Vec::new, |mut a, b| {
            a.extend(b);
            a
        })
}

fn eval_pooling_ranked_chunks<S: VaultStorage>(
    ctx: &HomologSearchContext<'_, S>,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    ranked_cids: &[u32],
    eval: &PoolingCandidateEvalCtx<'_>,
) -> Vec<TransitiveClusterHit> {
    let mut hits = Vec::new();
    let mut evaluated = 0usize;
    let mut consecutive_misses = 0usize;
    for chunk in ranked_cids.chunks(POOLING_RANKED_DP_CHUNK_SIZE) {
        let chunk_results: Vec<(bool, Option<TransitiveClusterHit>)> = chunk
            .par_iter()
            .map(|&raw_cid| {
                let Some(cid) = ClusterId::new(raw_cid) else {
                    return (false, None);
                };
                if eval.certified_skip_cid == Some(cid) {
                    return (true, None);
                }
                if let Some(hit) = lookup_reused_hit(raw_cid, eval.reused_by_cid, eval.reused_hits)
                {
                    return (true, Some(hit.clone()));
                }
                let Some(meta) = view.cluster_meta(cid) else {
                    return (false, None);
                };
                let aligned = with_tls_aligner_scratch(|scratch| {
                    ctx.align_pass1_candidate(raw_cid as usize, &meta, scratch)
                });
                (aligned.is_some(), aligned)
            })
            .collect();
        for (is_hit, hit_opt) in chunk_results {
            evaluated += 1;
            if is_hit {
                consecutive_misses = 0;
                if let Some(h) = hit_opt {
                    hits.push(h);
                }
            } else {
                consecutive_misses += 1;
            }
        }
        if evaluated >= POOLING_RANKED_DP_MISS_STOP
            && consecutive_misses >= POOLING_RANKED_DP_MISS_STOP
        {
            break;
        }
    }
    hits
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "total_clusters <= SHORTLIST_CAP_SINGLE_PASS <= u32::MAX"
)]
fn collect_small_vault_pooling_candidates<S: VaultStorage>(
    ctx: &HomologSearchContext<'_, S>,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    total_clusters: usize,
) -> Vec<usize> {
    let mut out = Vec::with_capacity(total_clusters);
    for c_idx in 0..total_clusters {
        if let Some(cid) = ClusterId::new(c_idx as u32)
            && let Some(meta) = view.cluster_meta(cid)
        {
            if ctx.enforce_len_bounds_on_small_vault
                && (meta.centroid_len < ctx.min_centroid_len
                    || meta.centroid_len > ctx.max_centroid_len)
            {
                continue;
            }
            if let Some(filter_bm) = ctx.params.candidate_seqs
                && filter_bm.range_cardinality(meta.seq_id_range()) == 0
            {
                continue;
            }
            out.push(c_idx);
        }
    }
    out
}

enum PoolingPass1Candidates {
    /// Descending `(diag_score DESC, is_exact_syncmer DESC, c_idx ASC)` candidates eligible for
    /// deterministic chunked stopping (`INV-LANE7-PASS1ONLY-MMSEQS-PREFILTER-3`).
    RankedPssm3Mer(Vec<u32>),
    /// Unranked / full-evaluation candidates (`ExactQueryKmerFull`, `L < 15`, `L > 512`, small
    /// vault, no syncmer index, or `!pssm_prefilter.has_postings()`).
    UnrankedFull(Vec<usize>),
}

impl PoolingPass1Candidates {
    fn contains_cid(&self, cid: ClusterId) -> bool {
        let raw = cid.get();
        match self {
            Self::RankedPssm3Mer(v) => v.contains(&raw),
            Self::UnrankedFull(v) => v.binary_search(&(raw as usize)).is_ok(),
        }
    }
}

fn select_pooling_pass1_candidates<S: VaultStorage>(
    ctx: &HomologSearchContext<'_, S>,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    prefilter_mode: PoolingPass1PrefilterMode,
) -> PoolingPass1Candidates {
    let total_clusters = view.num_clusters();
    let candidate_seqs = ctx.params.candidate_seqs;
    let shortlist_cap = ctx.shortlist_cap();

    if ctx.query.len() < 5 {
        return match classify_cluster_scan_scope(view, candidate_seqs, SYNCMER_SHORTLIST_GATE) {
            NarrowedClusterScan::SmallVaultFullScan => PoolingPass1Candidates::UnrankedFull(
                collect_small_vault_pooling_candidates(ctx, view, total_clusters),
            ),
            NarrowedClusterScan::NarrowedSubset(cids) => PoolingPass1Candidates::UnrankedFull(cids),
            NarrowedClusterScan::UnboundedLargeVault => {
                PoolingPass1Candidates::UnrankedFull(Vec::new())
            }
        };
    }

    if total_clusters <= shortlist_cap {
        return PoolingPass1Candidates::UnrankedFull(collect_small_vault_pooling_candidates(
            ctx,
            view,
            total_clusters,
        ));
    }

    let use_pssm3mer = prefilter_mode == PoolingPass1PrefilterMode::Pass1OnlyMmseqsPssm3MerAdaptive
        && ctx.query.len() >= SYNCMER_BYPASS_QUERY_LEN
        && ctx.query.len() <= POOLING_PSSM3MER_MAX_QUERY_LEN
        && ctx.params.comp_bias == CompositionBiasMode::LocalSlidingWindow20;

    let stage0_raw = if ctx.query.len() >= SYNCMER_BYPASS_QUERY_LEN {
        view.syncmer_index().and_then(|syncmer_view| {
            query_syncmer_shortlist_with_bounds(
                syncmer_view,
                ctx.query,
                view,
                candidate_seqs,
                (ctx.min_centroid_len, ctx.max_centroid_len),
                SYNCMER_SHORTLIST_GATE,
            )
            .map(|raw| (syncmer_view, raw))
        })
    } else {
        None
    };

    if let Some((syncmer_view, raw_shortlist)) = stage0_raw {
        if use_pssm3mer {
            let prior_pssm = QueryPssmProfile::from_query_blosum62_prior(ctx.query);
            let pssm_prefilter = Pssm3MerDiagonalPrefilter::build(&prior_pssm);
            let mut shortlist = raw_shortlist.clone();
            ctx.expand_sparse_pass1_syncmer_shortlist_with_prior(
                syncmer_view,
                view,
                Some(&prior_pssm),
                &mut shortlist,
            );
            if pssm_prefilter.has_postings() {
                let ranked = ctx.score_pass1_shortlist_pssm3mer_ranked(
                    view,
                    &pssm_prefilter,
                    &shortlist,
                    &raw_shortlist,
                    shortlist_cap,
                );
                return PoolingPass1Candidates::RankedPssm3Mer(ranked);
            }
            let scorer = QueryKmerScorer::new(ctx.query);
            let sel = ctx.score_pass1_shortlist_clusters(view, &scorer, shortlist, shortlist_cap);
            return PoolingPass1Candidates::UnrankedFull(sel.into_id_sorted_usize_vec());
        }
        let mut shortlist = raw_shortlist;
        ctx.expand_sparse_pass1_syncmer_shortlist(syncmer_view, view, &mut shortlist);
        let scorer = QueryKmerScorer::new(ctx.query);
        let sel = ctx.score_pass1_shortlist_clusters(view, &scorer, shortlist, shortlist_cap);
        return PoolingPass1Candidates::UnrankedFull(sel.into_id_sorted_usize_vec());
    }

    let scorer = QueryKmerScorer::new(ctx.query);
    let sel = match classify_cluster_scan_scope(view, candidate_seqs, SYNCMER_SHORTLIST_GATE) {
        NarrowedClusterScan::SmallVaultFullScan => {
            ctx.scan_pass1_dense_fallback(view, &scorer, shortlist_cap)
        }
        NarrowedClusterScan::NarrowedSubset(cids) => {
            ctx.score_pass1_shortlist_clusters(view, &scorer, cids, shortlist_cap)
        }
        NarrowedClusterScan::UnboundedLargeVault => {
            return PoolingPass1Candidates::UnrankedFull(Vec::new());
        }
    };
    PoolingPass1Candidates::UnrankedFull(sel.into_id_sorted_usize_vec())
}

/// Executes Pass-1 primary-vault pooling search with provenance-certified Stage-1 hit reuse
/// (`INV-LANE7-STAGE1-REUSE-1`), algebraically certified primary self-DP skip
/// (`INV-LANE7-POOL-REDUNDANCY-ELIM-2`), and `Pass1Only`-scoped `MMseqs2` L1D prefilter chunked DP
/// (`INV-LANE7-PASS1ONLY-MMSEQS-PREFILTER-3`).
pub(crate) fn run_pooling_pass1_search<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    spec: &PoolingPass1SearchSpec<'_>,
) -> Vec<TransitiveClusterHit> {
    let effective_bounds = spec
        .search_params
        .resolved_centroid_len_bounds(anchor_residues.len());
    let ctx = HomologSearchContext::new_with_bounds_and_full_len(
        reader,
        anchor_residues,
        spec.search_params,
        effective_bounds,
        anchor_residues.len(),
    );
    let view = reader.index_view();
    let candidates = select_pooling_pass1_candidates(&ctx, &view, spec.prefilter_mode);
    let primary_in_candidates = spec
        .exact_primary_anchor_cid
        .is_some_and(|cid| candidates.contains_cid(cid));
    let certified_skip_cid =
        certify_primary_self_skip(&ctx, spec.exact_primary_anchor_cid, primary_in_candidates);
    let reused_hits = spec.precomputed_hits.unwrap_or(&[]);
    let reused_by_cid =
        build_validated_reused_hit_index(&ctx, spec.precomputed_hits, spec.prefilter_mode);
    let eval = PoolingCandidateEvalCtx {
        prefilter_mode: spec.prefilter_mode,
        certified_skip_cid,
        reused_hits,
        reused_by_cid: &reused_by_cid,
    };

    let mut hits = match candidates {
        PoolingPass1Candidates::RankedPssm3Mer(ranked) => {
            eval_pooling_ranked_chunks(&ctx, &view, &ranked, &eval)
        }
        PoolingPass1Candidates::UnrankedFull(unranked) => {
            eval_pooling_unranked_candidates(&ctx, &view, unranked, &eval)
        }
    };
    sort_homolog_hits(&mut hits);

    if certified_skip_cid.is_some() {
        return hits;
    }
    let enforce_sub_bounds = !matches!(
        spec.search_params.centroid_len_policy,
        CentroidLengthPolicy::StrictNativeBounds
    );
    finalize_multidomain_homolog_hits(
        Some(reader),
        anchor_residues,
        spec.search_params,
        effective_bounds,
        HitRankingOrder::Standard,
        &mut hits,
        |sub_q, bounds| {
            let sub_params = HomologSearchParams {
                external_seed_centroids: &[],
                centroid_len_policy: if enforce_sub_bounds {
                    CentroidLengthPolicy::ExplicitBounds {
                        min_len: bounds.0,
                        max_len: bounds.1,
                    }
                } else {
                    CentroidLengthPolicy::StrictNativeBounds
                },
                ..*spec.search_params
            };
            run_window_homolog_search(
                reader,
                sub_q,
                &sub_params,
                bounds,
                anchor_residues.len(),
                OrphanFallbackPolicy::Disabled,
            )
        },
    );
    hits
}

#[cfg(test)]
mod partition_leader_tests {
    use super::partition_domain_leaders_first_by;
    use pvault_core::types::ConstructSpan1;

    #[test]
    fn partition_domain_leaders_first_by_preserves_order_and_handles_edge_cases() {
        let span = |s: u16, e: u16| ConstructSpan1::from_raw_1based(s, e).expect("valid span");
        let mut empty: Vec<(u8, ConstructSpan1)> = Vec::new();
        partition_domain_leaders_first_by(&mut empty, |x| x.1);
        assert!(empty.is_empty());

        let mut items = vec![
            (1u8, span(1, 30)),
            (2u8, span(5, 35)),    // overlaps leader 1 -> rest
            (3u8, span(50, 80)),   // non-overlapping -> leader 2
            (4u8, span(100, 108)), // len < 15 -> rest
            (5u8, span(120, 150)), // non-overlapping -> leader 3
        ];
        partition_domain_leaders_first_by(&mut items, |x| x.1);
        let ids: Vec<u8> = items.into_iter().map(|(id, _)| id).collect();
        assert_eq!(ids, vec![1, 3, 5, 2, 4]);
    }

    fn build_dp_refine_tail_quota_vault(
        dir: &std::path::Path,
        q_str: &str,
    ) -> anyhow::Result<std::path::PathBuf> {
        use pvault_core::types::TopologyMode;
        use pvault_storage::writer::VaultWriter;
        use pvault_test_utils::parse_stockholm_stream;
        use std::fmt::Write as _;
        use std::io::Cursor;

        let q_len = q_str.len();
        let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
        let mut sto = String::new();
        for c in 0..3usize {
            let mut centroid = q_str.as_bytes().to_vec();
            centroid[c] = alphabet[(c + 5) % alphabet.len()];
            writeln!(sto, "# STOCKHOLM 1.0\n#=GF ID FAM_{c}\n#=GF AC PF9300{c}.1")?;
            writeln!(sto, "C{c}_CENT {}", std::str::from_utf8(&centroid)?)?;
            for m in 0..10usize {
                let mut s = centroid.clone();
                for k in 0..=m {
                    let pos = (4 + k * 4 + c) % q_len;
                    s[pos] = alphabet[(pos + c + k + 2) % alphabet.len()];
                }
                writeln!(sto, "C{c}_M{m:02} {}", std::str::from_utf8(&s)?)?;
            }
            writeln!(sto, "//")?;
        }
        let vault_path = dir.join("dp_refine_tail_quota.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |cl| writer.add_cluster(cl))?;
        writer.finish(&vault_path)?;
        Ok(vault_path)
    }

    fn load_tail_quota_fixture<'a>(
        reader: &pvault_storage::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>,
        identity_delta: &'a pvault_core::types::SequenceDelta,
    ) -> anyhow::Result<(
        Vec<Vec<pvault_core::types::Residue>>,
        Vec<super::LocalSeedClusterMeta<'a>>,
    )> {
        use pvault_core::types::ClusterId;
        let view = reader.index_view();
        let mut centroid_vecs = Vec::with_capacity(3);
        let mut local_clusters = Vec::with_capacity(3);
        for c in 0..3u32 {
            let cid = ClusterId::new(c).expect("cid");
            let meta = view.cluster_meta(cid).expect("meta");
            centroid_vecs.push(reader.unpack_centroid_profile(cid)?.residues);
            local_clusters.push(super::LocalSeedClusterMeta {
                cluster_id: cid,
                member_count: meta.member_count,
                centroid_len: meta.centroid_len,
                seed_idx: c as usize,
                query_to_centroid: identity_delta,
            });
        }
        Ok((centroid_vecs, local_clusters))
    }

    #[test]
    fn dp_refine_tail_cluster_native_seeds_bit_identity() -> anyhow::Result<()> {
        use super::{
            ExtraNativeMemberSeeds, NativeMemberSeedDecodeParams, PssmEnrichmentScope,
            collect_sparse_pass2_native_member_seeds, decode_cluster_native_member_seeds,
        };
        use pvault_core::types::{DeltaOp, SequenceDelta};
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::reader::VaultReader;
        use std::num::NonZeroU16;

        let q_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
        let dir = tempfile::tempdir()?;
        let vault_path = build_dp_refine_tail_quota_vault(dir.path(), q_str)?;
        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let identity_delta = SequenceDelta {
            start_pos: 0,
            ops: vec![DeltaOp::Match {
                len: NonZeroU16::new(u16::try_from(q_str.len())?).expect("nonzero"),
            }],
        };
        let (_centroids, local_clusters) = load_tail_quota_fixture(&reader, &identity_delta)?;
        let scope = PssmEnrichmentScope::BitmapFilter(None);

        // max_extra_seeds = 8 across 3 clusters -> per_cluster_cap = 3; tail cluster 2 has
        // runtime_quota = 2 != pre_quota = 3 and must match live pre_sampled = None bit-identically.
        let got_seeds =
            collect_sparse_pass2_native_member_seeds(&reader, &local_clusters, scope, 8, 10, 256);
        let mut expected_seeds = ExtraNativeMemberSeeds::default();
        let mut col_scratch = Vec::new();
        let mut seq_scratch = Vec::new();
        for &lc in &local_clusters {
            let remaining = 8usize.saturating_sub(expected_seeds.count());
            if remaining == 0 {
                break;
            }
            decode_cluster_native_member_seeds(
                &reader,
                NativeMemberSeedDecodeParams {
                    lc,
                    scope,
                    quota: 3usize.min(remaining),
                    max_total_seeds: 8,
                    min_seq_len: 10,
                    native_max_centroid_len: 256,
                    pre_sampled: None,
                },
                &mut col_scratch,
                &mut seq_scratch,
                &mut expected_seeds,
            );
        }
        assert_eq!(got_seeds.count(), 8);
        assert_eq!(got_seeds.offsets, expected_seeds.offsets);
        assert_eq!(got_seeds.residues, expected_seeds.residues);
        Ok(())
    }

    #[test]
    fn dp_refine_tail_cluster_pssm_bit_identity() -> anyhow::Result<()> {
        use super::{
            ClusterEnrichDecodeParams, MemberSlabAccum, PSSM_PROJECTED_GAP_BYTE,
            PssmEnrichmentScope, PssmMemberEnrichConfig, build_member_enriched_query_pssm,
            decode_cluster_members_into_slab,
        };
        use pvault_core::search::{PssmProjectedMemberSlab, PssmSeedCentroid, QueryPssmProfile};
        use pvault_core::types::{DeltaOp, Residue, SequenceDelta};
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::reader::VaultReader;
        use std::num::NonZeroU16;

        let q_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
        let q_res: Vec<Residue> = q_str.bytes().filter_map(Residue::from_ascii).collect();
        let q_len = q_res.len();
        let dir = tempfile::tempdir()?;
        let vault_path = build_dp_refine_tail_quota_vault(dir.path(), q_str)?;
        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let identity_delta = SequenceDelta {
            start_pos: 0,
            ops: vec![DeltaOp::Match {
                len: NonZeroU16::new(u16::try_from(q_len)?).expect("nonzero"),
            }],
        };
        let (centroid_vecs, local_clusters) = load_tail_quota_fixture(&reader, &identity_delta)?;
        let seed_refs: Vec<PssmSeedCentroid<'_>> = centroid_vecs
            .iter()
            .zip(&local_clusters)
            .map(|(res, lc)| PssmSeedCentroid {
                residues: res.as_slice(),
                query_to_centroid: lc.query_to_centroid,
                pct_id_aligned: 96,
                member_count: lc.member_count,
            })
            .collect();
        let scope = PssmEnrichmentScope::BitmapFilter(None);
        let cfg = PssmMemberEnrichConfig {
            max_total_seed_rows: 11, // 3 centroids + 8 members -> effective_max_members = 8
            max_expanded_clusters: 3,
            max_members_per_cluster: 3,
            ..PssmMemberEnrichConfig::DEFAULT
        };
        let got_pssm = build_member_enriched_query_pssm(
            &reader,
            &q_res,
            &seed_refs,
            &local_clusters,
            scope,
            cfg,
        );
        let mut ref_accum = MemberSlabAccum {
            aligned_aa: Vec::new(),
            row_meta: Vec::new(),
            col_buf: Vec::new(),
            row_scratch: vec![PSSM_PROJECTED_GAP_BYTE; q_len],
        };
        let min_req_cols = cfg.min_member_aligned_cols.min(q_len).max(1);
        for &lc in &local_clusters {
            let remaining = 8usize.saturating_sub(ref_accum.row_meta.len());
            if remaining == 0 {
                break;
            }
            decode_cluster_members_into_slab(
                &reader,
                &q_res,
                ClusterEnrichDecodeParams {
                    lc,
                    scope,
                    quota: cfg.max_members_per_cluster.min(remaining),
                    min_req_cols,
                    pre_sampled: None,
                },
                &mut ref_accum,
            );
        }
        assert_eq!(ref_accum.row_meta.len(), 8);
        let expected_pssm = QueryPssmProfile::from_seeds_and_projected_members(
            &q_res,
            &seed_refs,
            PssmProjectedMemberSlab {
                aligned_aa: &ref_accum.aligned_aa,
                row_meta: &ref_accum.row_meta,
            },
        );
        for col in 0..q_len {
            assert_eq!(
                got_pssm.row(col),
                expected_pssm.row(col),
                "Tail-cluster PSSM row mismatch at col {col}"
            );
        }
        Ok(())
    }
}
