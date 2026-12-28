//! Cross-Cluster Query-Anchored Inspection, LG+Γ4 Phylogeny/ASR, & MSA Materialization
//! (`pvault_query::service::cross_cluster`, `E59` Part 2, `INV-E59-CROSS-CLUSTER-BOUNDS-4`).

use crate::colabfold::{
    ClonePruneCeiling, ColabFoldFilterMode, MAX_COLABFOLD_MSA_ROWS, MultiClusterMsaQuery,
    PrecomputedPssm, synthesize_query_msa_from_clusters_with_pssm,
};
use crate::dsl::{FilterExpr, TaxonCountDto};
use crate::reader::export::{
    CanonicalCovReverify, ExportedA3mSlab, filter_seq_ids_by_canonical_cov_to_centroid,
};
use crate::reader::search::{HomologSearchParams, TransitiveClusterHit};
use crate::reader::tree::allocate_ingroup_clade_quotas;
use crate::reader::{
    AlignedMatrixTreeInput, AncestralNodeReconstruction, AsrSubstitutionModel, CladeSamplingQuotas,
    ClusterFacetFilter, ColumnConstraint, ColumnOccupancyThreshold, EvolutionaryDistanceMetric,
    LeafMemberPartition, MsaHeaderFormat, MsaSubsamplingMode, NewickInternalLabelMode,
    OutgroupSpec, PhylogeneticTree, TreeAlgorithm, TreeAlignmentBasis, TreeLeafLimit, TreeLeafMeta,
    TreeNode, TreeNodeId, TreeNodeKind, build_phylogeny_from_aligned_matrix,
    compute_conservation_profile_from_flat_matrix,
};
use crate::service::cross_cluster_3di::{
    CrossClusterAnchor3d, CrossClusterUnionAnchorSpec, ReconciledClusters,
    ResolvedUnionAnchorFrame, reconcile_clusters_with_3di_gate, resolve_union_anchor_frame,
};
use crate::service::dto::{
    CrossClusterAbstentionSummaryDto, CrossClusterAnchorOrigin, CrossClusterClusterAlignmentDto,
};
use crate::service::{ClusterInspectionDto, VaultService};
use pvault_codec::delta_codec::CENTROID_GAP_BYTE;
use pvault_core::search::{
    AlignerScratch, CompositionBiasMode, ScoringMode, SeqAlignmentOptions,
    align_query_to_centroid_with_seq_options,
};
use pvault_core::types::{
    CentroidColSpan1, ClusterId, ConstructSpan1, Percentage, Residue, SeqId, TaxId,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::metadata::SeqTaxRankCache;
use roaring::RoaringBitmap;
use std::collections::{HashMap, HashSet};
use std::num::{NonZeroU16, NonZeroU32};

/// Hard memory ceiling (`4 MiB`) for transient query-anchored A3M projection during cross-cluster
/// `inspect_cluster` / phylogeny construction (`INV-E59-CROSS-CLUSTER-BOUNDS-4`).
pub const MAX_CROSS_CLUSTER_INSPECT_A3M_BYTES: usize = 4 * 1024 * 1024;

/// Maximum surviving clusters reconciled & projected during a cross-cluster handle operation
/// (`INV-E59-CROSS-CLUSTER-BOUNDS-4`).
pub const MAX_CROSS_CLUSTER_RECONCILED_CLUSTERS: usize = 256;

/// Cohesive request specification for single-cluster [`VaultService::reconstruct_ancestral_node_with_spec`].
#[derive(Clone, Debug)]
pub struct AncestralNodeRequest<'a> {
    pub selector: crate::reader::ClusterSelector<'a>,
    pub filtered_seqs: Option<&'a RoaringBitmap>,
    pub node_id: Option<TreeNodeId>,
    pub algorithm: TreeAlgorithm,
    pub metric: EvolutionaryDistanceMetric,
    pub max_leaves: TreeLeafLimit,
    pub model: AsrSubstitutionModel,
    pub outgroup: Option<OutgroupSpec<'a>>,
}

/// Originating-query or union-anchor provenance context for cross-cluster inspection,
/// phylogeny/ASR, and MSA materialization (`INV-E59-CROSS-CLUSTER-BOUNDS-4`, `E64`).
#[derive(Clone, Debug)]
pub struct CrossClusterQueryContext<'a> {
    pub query_residues: &'a [Residue],
    pub query_label: &'a str,
    pub matched_clusters: &'a [TransitiveClusterHit],
    pub candidate_seqs: Option<&'a RoaringBitmap>,
    pub anchor_cluster_id: Option<ClusterId>,
    pub anchor_origin: CrossClusterAnchorOrigin,
    pub anchor_3d: Option<CrossClusterAnchor3d<'a>>,
}

impl<'a> CrossClusterQueryContext<'a> {
    /// Builds a query-provenance context (`ProvenanceQuery`, optional 3D query anchor).
    #[inline]
    #[must_use]
    pub const fn provenance_query(
        query_residues: &'a [Residue],
        query_label: &'a str,
        matched_clusters: &'a [TransitiveClusterHit],
        candidate_seqs: Option<&'a RoaringBitmap>,
        anchor_3d: Option<CrossClusterAnchor3d<'a>>,
    ) -> Self {
        Self {
            query_residues,
            query_label,
            matched_clusters,
            candidate_seqs,
            anchor_cluster_id: None,
            anchor_origin: CrossClusterAnchorOrigin::ProvenanceQuery,
            anchor_3d,
        }
    }

    /// Builds a union-anchored cross-cluster context from a resolved [`ResolvedUnionAnchorFrame`].
    #[inline]
    #[must_use]
    pub fn from_union_anchor(
        anchor: &'a ResolvedUnionAnchorFrame,
        candidate_seqs: &'a RoaringBitmap,
    ) -> Self {
        Self {
            query_residues: &anchor.residues,
            query_label: &anchor.label,
            matched_clusters: &[],
            candidate_seqs: Some(candidate_seqs),
            anchor_cluster_id: Some(anchor.anchor_cluster_id),
            anchor_origin: anchor.anchor_origin,
            anchor_3d: anchor.rep_3d.as_ref().map(|r| r.as_anchor_3d()),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn tree_alignment_basis(&self) -> TreeAlignmentBasis {
        match self.anchor_origin {
            CrossClusterAnchorOrigin::ProvenanceQuery => {
                TreeAlignmentBasis::QueryAnchoredCrossClusterA3m
            }
            CrossClusterAnchorOrigin::AutoLargestCluster
            | CrossClusterAnchorOrigin::ExplicitAnchorCluster => {
                TreeAlignmentBasis::UnionAnchoredCrossClusterA3m
            }
        }
    }
}

/// Cohesive options for [`VaultService::inspect_cross_cluster_query`].
#[derive(Clone, Debug)]
pub struct CrossClusterInspectOptions<'a> {
    pub top_k_cols: usize,
    pub algorithm: TreeAlgorithm,
    pub metric: EvolutionaryDistanceMetric,
    pub max_leaves: TreeLeafLimit,
    pub min_col_occupancy: ColumnOccupancyThreshold,
    pub sdp_constraints: &'a [ColumnConstraint],
    pub node_id: Option<TreeNodeId>,
    pub asr_model: Option<AsrSubstitutionModel>,
    pub slice_subclade: bool,
    pub outgroup: Option<OutgroupSpec<'a>>,
    pub sampling_quotas: CladeSamplingQuotas<'a>,
    pub newick_label_mode: NewickInternalLabelMode,
}

impl Default for CrossClusterInspectOptions<'_> {
    fn default() -> Self {
        Self {
            top_k_cols: 8,
            algorithm: TreeAlgorithm::NeighborJoining,
            metric: EvolutionaryDistanceMetric::LgGamma4Ml,
            max_leaves: TreeLeafLimit::new_clamped(32),
            min_col_occupancy: ColumnOccupancyThreshold::default(),
            sdp_constraints: &[],
            node_id: None,
            asr_model: None,
            slice_subclade: false,
            outgroup: None,
            sampling_quotas: CladeSamplingQuotas::default(),
            newick_label_mode: NewickInternalLabelMode::NodeId,
        }
    }
}

/// Validated query-frame identity and coverage filter thresholds (`0..=100`, `INV-MSA-QUERY-FILTER-ZERO-OVERHEAD-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct QueryFrameMsaFilter {
    pub min_query_pct_id: Option<Percentage>,
    pub min_query_cov: Option<Percentage>,
}

impl QueryFrameMsaFilter {
    /// Validates optional raw `0..=100` thresholds fail-closed.
    pub fn try_from_raw(
        min_query_pct_id: Option<u8>,
        min_query_cov: Option<u8>,
    ) -> anyhow::Result<Self> {
        let parsed_id = match min_query_pct_id {
            Some(v) => Some(Percentage::new(v).ok_or_else(|| {
                anyhow::anyhow!("Invalid min_query_pct_id ({v}): expected integer in 0..=100")
            })?),
            None => None,
        };
        let parsed_cov = match min_query_cov {
            Some(v) => Some(Percentage::new(v).ok_or_else(|| {
                anyhow::anyhow!("Invalid min_query_cov ({v}): expected integer in 0..=100")
            })?),
            None => None,
        };
        Ok(Self {
            min_query_pct_id: parsed_id,
            min_query_cov: parsed_cov,
        })
    }

    /// Returns `true` iff at least one query-frame threshold was requested.
    #[inline]
    #[must_use]
    pub const fn is_active(self) -> bool {
        self.min_query_pct_id.is_some() || self.min_query_cov.is_some()
    }

    /// Returns `true` iff `(qid, qcov)` satisfies all active thresholds.
    #[inline]
    #[must_use]
    pub const fn matches(self, qid: u8, qcov: u8) -> bool {
        let pass_id = match self.min_query_pct_id {
            Some(min_id) => qid >= min_id.get(),
            None => true,
        };
        let pass_cov = match self.min_query_cov {
            Some(min_cov) => qcov >= min_cov.get(),
            None => true,
        };
        pass_id && pass_cov
    }
}

/// Cohesive request for single-cluster query-projected MSA export with active query-frame
/// filtering (`min_query_pct_id` / `min_query_cov`, `INV-MSA-QUERY-FILTER-ZERO-OVERHEAD-3`).
#[derive(Clone, Debug)]
pub struct SingleClusterQueryMsaRequest<'a> {
    pub cluster_id: ClusterId,
    pub query_residues: &'a [Residue],
    pub filter: ClusterFacetFilter<'a>,
    pub sdp_constraints: &'a [ColumnConstraint],
    pub max_rows: Option<NonZeroU32>,
    pub header_format: MsaHeaderFormat,
    pub subsampling: MsaSubsamplingMode,
    pub query_filter: QueryFrameMsaFilter,
}

/// Cohesive options for [`VaultService::materialize_cross_cluster_msa`].
#[derive(Clone, Debug)]
pub struct CrossClusterMsaOptions<'a> {
    pub max_sequences: NonZeroU32,
    pub subsampling: MsaSubsamplingMode,
    pub clone_prune_ceiling: ClonePruneCeiling,
    pub header_format: MsaHeaderFormat,
    pub sdp_constraints: &'a [ColumnConstraint],
    /// Optional minimum query-frame aligned `%ID` (`0..=100`, `None` = untouched default path).
    pub min_query_pct_id: Option<u8>,
    /// Optional minimum query-frame `%coverage` (`0..=100`, `None` = untouched default path).
    pub min_query_cov: Option<u8>,
}

/// Result of [`VaultService::inspect_cross_cluster_query`].
#[derive(Clone, Debug)]
pub struct CrossClusterInspectionOutcome {
    pub dto: ClusterInspectionDto,
    pub tree: PhylogeneticTree,
    pub target_node: TreeNodeId,
    pub clade_bitmap: Option<RoaringBitmap>,
    pub asr: Option<AncestralNodeReconstruction>,
    pub cluster_count: u32,
    pub clusters_evaluated: u32,
    /// Number of sequences passing query-frame `sdp_constraints` before leaf sampling (`None` if no SDP rules applied).
    pub sdp_matched_count: Option<u32>,
    /// Full per-column conservation rows in the query coordinate frame for `pvault_inspect_cluster`
    /// drill-down artifact emission (`INV-W2A-ZERO-REDUNDANT-PASS-4`).
    pub column_conservation: Vec<super::dto::ClusterColumnConservationRow>,
}

/// Result of [`VaultService::materialize_cross_cluster_msa`].
#[derive(Clone, Debug)]
pub struct CrossClusterMsaOutcome {
    pub slab: ExportedA3mSlab,
    pub query_len: usize,
    pub alignment_basis: TreeAlignmentBasis,
    pub anchor_cluster_id: Option<u32>,
    pub anchor_origin: CrossClusterAnchorOrigin,
    pub cluster_count: u32,
    pub clusters_evaluated: u32,
    pub candidate_seq_count: u32,
    pub sdp_dropped_count: u32,
    pub query_filter_dropped_count: u32,
    pub cluster_alignments: Vec<CrossClusterClusterAlignmentDto>,
    pub abstained_clusters: Option<CrossClusterAbstentionSummaryDto>,
}

struct CrossClusterQueryFilteredSpec<'a> {
    ctx: &'a CrossClusterQueryContext<'a>,
    opts: &'a CrossClusterMsaOptions<'a>,
    query_filter: QueryFrameMsaFilter,
    cov_reverify: CanonicalCovReverify<'a>,
    reconciled: ReconciledClusters,
    candidate_seq_count: u32,
}

struct DecodedQueryRow {
    seq_id: SeqId,
    cluster_id: ClusterId,
    tax_id: Option<TaxId>,
    query_pct_id: u8,
    cov_to_query: u8,
    pct_id_to_centroid: u8,
    cov_to_centroid: u8,
    seq_len: u16,
    is_centroid: bool,
    row_offset: usize,
}

struct ProjectedMemberPool {
    rows: Vec<DecodedQueryRow>,
    flat_matrix: Vec<u8>,
    sdp_dropped_count: u32,
}

fn constraint_col_0based(c: ColumnConstraint) -> pvault_core::types::CentroidCol0 {
    match c {
        ColumnConstraint::ResidueIn { col, .. }
        | ColumnConstraint::ResidueNotIn { col, .. }
        | ColumnConstraint::HasInsertionAt { col, .. }
        | ColumnConstraint::HasDeletionAt { col } => col,
    }
}

fn validate_query_frame_sdp_constraints(
    query_len: usize,
    constraints: &[ColumnConstraint],
) -> anyhow::Result<()> {
    for &c in constraints {
        let col = constraint_col_0based(c);
        if col.as_usize() >= query_len {
            anyhow::bail!(
                "SDP constraint column {} is out of bounds for query length {query_len} (valid 1-based range: 1..={query_len})",
                col.to_1based()
            );
        }
    }
    Ok(())
}

/// Parses a single projected `.a3m` row into canonical query-column bytes (`0..20` AA,
/// `CENTROID_GAP_BYTE` for gaps/ambiguous residues) and optional per-column lowercase insertion
/// lengths (`ins_lens[col]` counts lowercase insertions immediately following match column `col`).
pub(crate) fn parse_a3m_row_to_query_columns(
    a3m_seq: &[u8],
    out_row: &mut [u8],
    mut out_ins_len: Option<&mut [u16]>,
) {
    out_row.fill(CENTROID_GAP_BYTE);
    if let Some(ins) = out_ins_len.as_deref_mut() {
        ins.fill(0);
    }
    let mut col = 0usize;
    let q_len = out_row.len();
    for &b in a3m_seq {
        if b.is_ascii_lowercase() {
            if let Some(ins) = out_ins_len.as_deref_mut()
                && col > 0
                && col <= q_len
            {
                let slot = &mut ins[col - 1];
                *slot = slot.saturating_add(1);
            }
            continue;
        }
        if col >= q_len {
            break;
        }
        if b != b'-'
            && b != b'.'
            && let Some(res) = Residue::from_ascii(b)
        {
            let code = res.as_u8();
            if code < 20 {
                out_row[col] = code;
            }
        }
        col += 1;
    }
}

fn row_passes_query_sdp(
    row: &[u8],
    ins_len: &[u16],
    constraints: &[ColumnConstraint],
    scratch_opt_res: &mut Vec<Option<Residue>>,
) -> bool {
    scratch_opt_res.clear();
    scratch_opt_res.extend(
        row.iter()
            .map(|&b| if b < 20 { Residue::from_u8(b) } else { None }),
    );
    constraints.iter().all(|&rule| {
        crate::reader::search::evaluate_column_constraint(rule, scratch_opt_res, ins_len)
    })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "pct_id and cov are bounded in 0..=100"
)]
fn compute_row_query_identity_and_cov(row: &[u8], query_residues: &[Residue]) -> (u8, u8) {
    let q_len = query_residues.len();
    if q_len == 0 {
        return (0, 0);
    }
    let mut aligned = 0usize;
    let mut matches = 0usize;
    for (&b, &q_aa) in row.iter().zip(query_residues.iter()) {
        if b != CENTROID_GAP_BYTE {
            aligned += 1;
            if b == q_aa.as_u8() {
                matches += 1;
            }
        }
    }
    let pct_id = (matches * 100)
        .checked_div(aligned)
        .map_or(0, |v| v.min(100) as u8);
    let cov = (aligned * 100)
        .checked_div(q_len)
        .map_or(0, |v| v.min(100) as u8);
    (pct_id, cov)
}

pub(crate) fn build_on_demand_cluster_hit<S: VaultStorage>(
    svc: &VaultService<S>,
    query_residues: &[Residue],
    cluster_id: ClusterId,
    scratch: &mut AlignerScratch,
) -> Option<TransitiveClusterHit> {
    let reader = svc.reader();
    let meta = reader.cluster_meta(cluster_id)?;
    let profile = reader.unpack_centroid_profile(cluster_id).ok()?;
    if profile.residues.is_empty() {
        return None;
    }
    let aln = align_query_to_centroid_with_seq_options(
        query_residues,
        &profile.residues,
        SeqAlignmentOptions {
            min_pct_id: 0,
            min_score: i32::MIN,
            comp_bias: CompositionBiasMode::LocalSlidingWindow20,
            scoring_mode: ScoringMode::StandardBlosum62,
            centroid_entropy_bins: None,
            precomputed_comp_bias: None,
        },
        scratch,
    )?;
    let q_len = query_residues.len();
    let c_len = profile.residues.len();
    let q_start = u16::try_from(usize::from(aln.query_to_centroid.start_pos).saturating_add(1))
        .unwrap_or(1)
        .clamp(1, u16::try_from(q_len).unwrap_or(u16::MAX).max(1));
    let q_end = u16::try_from(q_len).unwrap_or(u16::MAX).max(q_start);
    let c_end = u16::try_from(c_len).unwrap_or(u16::MAX).max(1);
    let (query_span, centroid_span, aln_len, matches_1d, mismatches_1d, gap_opens, cigar) =
        if let Some(local) = aln.alignment {
            (
                local.query_span,
                local.target_span,
                local.aln_len.get(),
                local.matches_1d,
                local.mismatches_1d,
                local.gap_opens,
                local.cigar,
            )
        } else {
            (
                ConstructSpan1::from_raw_1based(q_start, q_end)?,
                CentroidColSpan1::from_raw_1based(1, c_end)?,
                u32::try_from(q_len).unwrap_or(u32::MAX),
                0,
                0,
                0,
                String::new(),
            )
        };
    let centroid_seq_id = SeqId::new(meta.first_seq_id)?;

    Some(TransitiveClusterHit {
        cluster_id,
        centroid_seq_id,
        alignment_score: aln.score,
        bit_score: 0.0,
        e_value: 1.0,
        pct_id_to_query: aln.pct_id,
        pct_id_aligned: aln.pct_id_aligned,
        core_pct_id: aln.core_pct_id,
        cov_query: aln.cov_query,
        cov_target: aln.cov_target,
        query_span,
        centroid_span,
        centroid_len: meta.centroid_len,
        member_count: meta.member_count,
        aln_len,
        matches_1d,
        mismatches_1d,
        gap_opens,
        cigar,
        query_to_centroid: aln.query_to_centroid,
    })
}

/// Maximum pre-filter candidate pool size for query-frame filtered MSA synthesis, matching
/// `HHFILTER_MAX_POOL_ROWS = 2_048` (`INV-MSA-QUERY-FILTER-ZERO-OVERHEAD-3`).
const MAX_QUERY_FILTER_PREFILTER_ROWS: usize = 2_048;

/// Panic-free pre-filter candidate pool sizing (`1..=MAX_QUERY_FILTER_PREFILTER_ROWS`) safe for
/// unbounded `max_rows = None` (`usize::MAX`) and large limits (`>= 2_050`, e.g. `MAX_EXPORT_ROWS`).
#[inline]
const fn bounded_query_prefilter_pool(max_member_rows: usize) -> usize {
    let scaled = max_member_rows.saturating_mul(8);
    if scaled == 0 {
        1
    } else if scaled > MAX_QUERY_FILTER_PREFILTER_ROWS {
        MAX_QUERY_FILTER_PREFILTER_ROWS
    } else {
        scaled
    }
}

#[inline]
fn clamp_subsampling_for_member_slab(
    subsampling: MsaSubsamplingMode,
    max_member_rows: usize,
) -> MsaSubsamplingMode {
    match subsampling {
        MsaSubsamplingMode::MaxDiversityHhfilter {
            max_seq_identity,
            target_depth,
        } => {
            let clamped = u16::try_from(max_member_rows.clamp(1, usize::from(u16::MAX)))
                .unwrap_or(u16::MAX)
                .min(target_depth.get());
            MsaSubsamplingMode::MaxDiversityHhfilter {
                max_seq_identity,
                target_depth: NonZeroU16::new(clamped).unwrap_or(NonZeroU16::MIN),
            }
        }
        other => other,
    }
}

struct FilteredMemberSlabOutcome {
    member_slab: ExportedA3mSlab,
    query_filter_dropped_count: u32,
    sdp_dropped_count: u32,
    sdp_matched_any: bool,
}

fn filter_member_slab_by_query_and_sdp(
    raw_member_slab: &ExportedA3mSlab,
    query_residues: &[Residue],
    query_filter: QueryFrameMsaFilter,
    sdp_constraints: &[ColumnConstraint],
) -> anyhow::Result<FilteredMemberSlabOutcome> {
    let q_len = query_residues.len();
    let has_sdp = !sdp_constraints.is_empty();
    let mut filtered_chunk = crate::reader::A3mChunkSlab::default();
    let mut query_filter_dropped_count = 0u32;
    let mut sdp_dropped_count = 0u32;
    let mut sdp_matched_any = false;
    let mut scratch_row = if has_sdp {
        vec![CENTROID_GAP_BYTE; q_len]
    } else {
        Vec::new()
    };
    let mut scratch_ins = if has_sdp {
        vec![0u16; q_len]
    } else {
        Vec::new()
    };
    let mut scratch_opt_res = Vec::with_capacity(if has_sdp { q_len } else { 0 });

    for (span, hdr, seq) in raw_member_slab.iter_rows() {
        let metrics = pvault_core::search::compute_projected_a3m_metrics(query_residues, seq, None);
        if !query_filter.matches(metrics.qid, metrics.qcov) {
            query_filter_dropped_count = query_filter_dropped_count.saturating_add(1);
            continue;
        }
        if has_sdp {
            parse_a3m_row_to_query_columns(seq, &mut scratch_row, Some(&mut scratch_ins));
            if !row_passes_query_sdp(
                &scratch_row,
                &scratch_ins,
                sdp_constraints,
                &mut scratch_opt_res,
            ) {
                sdp_dropped_count = sdp_dropped_count.saturating_add(1);
                continue;
            }
            sdp_matched_any = true;
        }
        filtered_chunk.push_row_slices(span.seq_id, hdr.as_bytes(), seq)?;
    }

    Ok(FilteredMemberSlabOutcome {
        member_slab: ExportedA3mSlab::from_single_chunk(filtered_chunk),
        query_filter_dropped_count,
        sdp_dropped_count,
        sdp_matched_any,
    })
}

#[derive(Copy, Clone)]
pub(crate) struct CrossClusterProjectSpec {
    pub(crate) max_total_rows: NonZeroU32,
    pub(crate) subsampling: MsaSubsamplingMode,
    pub(crate) clone_prune_ceiling: ClonePruneCeiling,
    pub(crate) header_format: MsaHeaderFormat,
    pub(crate) filter_mode: ColabFoldFilterMode,
    /// When `true` (`Joint1d3di`-anchored clusters present), bypasses 1D PSSM realignment via
    /// `PrecomputedPssm::Cached(None)` so 1D Gotoh never overwrites structurally verified 3Di
    /// alignments (`INV-E64-TWILIGHT-3DI-FOLD-GATE-3`).
    pub(crate) disable_1d_pssm_realign: bool,
}

pub(crate) fn project_cross_cluster_a3m_slab_with_mode<S: VaultStorage>(
    svc: &VaultService<S>,
    ctx: &CrossClusterQueryContext<'_>,
    active_hits: &[TransitiveClusterHit],
    spec: CrossClusterProjectSpec,
) -> anyhow::Result<ExportedA3mSlab> {
    let mut msa_q = MultiClusterMsaQuery::new(ctx.query_label, ctx.query_residues);
    msa_q.max_clusters = NonZeroU16::new(
        u16::try_from(active_hits.len().clamp(1, usize::from(u16::MAX))).unwrap_or(1),
    )
    .unwrap_or(NonZeroU16::MIN);
    msa_q.max_total_seqs = spec.max_total_rows;
    msa_q.max_seqs_per_cluster = spec.max_total_rows;
    msa_q.filter = ClusterFacetFilter {
        candidate_seqs: ctx.candidate_seqs,
        ..Default::default()
    };
    msa_q.header_format = spec.header_format;
    msa_q.subsampling = spec.subsampling;
    msa_q.filter_mode = spec.filter_mode;
    msa_q.clone_prune_ceiling = spec.clone_prune_ceiling;

    let pssm_policy = if spec.disable_1d_pssm_realign {
        PrecomputedPssm::Cached(None)
    } else {
        PrecomputedPssm::Compute
    };
    let bundle = synthesize_query_msa_from_clusters_with_pssm(
        svc.reader(),
        &msa_q,
        active_hits.to_vec(),
        pssm_policy,
    )?;
    Ok(bundle.member_slab)
}

fn project_cross_cluster_a3m_slab<S: VaultStorage>(
    svc: &VaultService<S>,
    ctx: &CrossClusterQueryContext<'_>,
    active_hits: &[TransitiveClusterHit],
    spec: CrossClusterProjectSpec,
) -> anyhow::Result<ExportedA3mSlab> {
    if spec.disable_1d_pssm_realign {
        // Structurally verified Joint1d3di cohorts must bypass 1D BLOSUM62 qsc filtering and 1D
        // PSSM realignment so twilight-zone (< 30% ID) homologs are never silently evicted or
        // misaligned (`INV-E64-TWILIGHT-3DI-FOLD-GATE-3`).
        let raw_slab = project_cross_cluster_a3m_slab_with_mode(
            svc,
            ctx,
            active_hits,
            CrossClusterProjectSpec {
                filter_mode: ColabFoldFilterMode::NoFilter,
                ..spec
            },
        )?;
        return Ok(crate::reader::subsample_exported_a3m_slab(
            raw_slab,
            spec.subsampling,
        ));
    }

    let slab = project_cross_cluster_a3m_slab_with_mode(svc, ctx, active_hits, spec)?;
    if !slab.is_empty() {
        return Ok(slab);
    }

    // Fallback for small/fragment narrowed handles where ColabFold's qcov/qsc gate rejected every
    // surviving member: retry with `NoFilter` (still strictly bounded by `max_total_rows` and
    // `candidate_seqs`) so valid filtered handle hits are never dropped silently.
    let fallback_slab = project_cross_cluster_a3m_slab_with_mode(
        svc,
        ctx,
        active_hits,
        CrossClusterProjectSpec {
            filter_mode: ColabFoldFilterMode::NoFilter,
            ..spec
        },
    )?;
    Ok(crate::reader::subsample_exported_a3m_slab(
        fallback_slab,
        spec.subsampling,
    ))
}

fn decode_projected_member_pool<S: VaultStorage>(
    svc: &VaultService<S>,
    query_residues: &[Residue],
    slab: &ExportedA3mSlab,
    sdp_constraints: &[ColumnConstraint],
    max_bytes: usize,
) -> ProjectedMemberPool {
    let q_len = query_residues.len();
    let reader = svc.reader();
    let view = reader.index_view();
    let meta_idx = reader.metadata();
    let mut tax_cache = SeqTaxRankCache::default();
    let mut seen_sids: HashSet<u32> = HashSet::with_capacity(slab.len());
    let mut rows: Vec<DecodedQueryRow> = Vec::with_capacity(slab.len());
    let mut flat_matrix: Vec<u8> =
        Vec::with_capacity(slab.len().saturating_mul(q_len).min(max_bytes));
    let mut scratch_row = vec![CENTROID_GAP_BYTE; q_len];
    let mut scratch_ins = if sdp_constraints.is_empty() {
        Vec::new()
    } else {
        vec![0u16; q_len]
    };
    let mut scratch_opt_res =
        Vec::with_capacity(if sdp_constraints.is_empty() { 0 } else { q_len });
    let mut sdp_dropped_count = 0u32;
    let mut consumed_bytes = 0usize;

    for (span, hdr, seq) in slab.iter_rows() {
        let Some(sid) = span.seq_id else {
            continue;
        };
        let row_bytes = hdr.len().saturating_add(seq.len()).saturating_add(4);
        if consumed_bytes.saturating_add(row_bytes) > max_bytes && !rows.is_empty() {
            break;
        }
        consumed_bytes = consumed_bytes.saturating_add(row_bytes);

        if !seen_sids.insert(sid.get()) {
            continue;
        }
        parse_a3m_row_to_query_columns(
            seq,
            &mut scratch_row,
            (!sdp_constraints.is_empty()).then_some(scratch_ins.as_mut_slice()),
        );
        if !sdp_constraints.is_empty()
            && !row_passes_query_sdp(
                &scratch_row,
                &scratch_ins,
                sdp_constraints,
                &mut scratch_opt_res,
            )
        {
            sdp_dropped_count = sdp_dropped_count.saturating_add(1);
            continue;
        }
        let (query_pct_id, cov_to_query) =
            compute_row_query_identity_and_cov(&scratch_row, query_residues);
        let entry = view.seq_entry(sid);
        let cluster_id = view.cluster_id_for_seq(sid).unwrap_or(ClusterId::ZERO);
        let is_centroid = view
            .cluster_meta(cluster_id)
            .is_some_and(|m| m.first_seq_id == sid.get());
        let tax_id = meta_idx.seq_tax_id_cached(sid, &mut tax_cache);
        let row_offset = rows.len();
        flat_matrix.extend_from_slice(&scratch_row);
        rows.push(DecodedQueryRow {
            seq_id: sid,
            cluster_id,
            tax_id,
            query_pct_id,
            cov_to_query,
            pct_id_to_centroid: entry.map_or(query_pct_id, |e| e.pct_id_to_centroid),
            cov_to_centroid: entry.map_or(cov_to_query, |e| e.cov_to_centroid),
            seq_len: entry.map_or_else(|| u16::try_from(q_len).unwrap_or(u16::MAX), |e| e.seq_len),
            is_centroid,
            row_offset,
        });
    }

    ProjectedMemberPool {
        rows,
        flat_matrix,
        sdp_dropped_count,
    }
}

/// Stratifies biological leaves round-robin via the unified metadata-only rank-ordinal
/// taxonomy-DFS + soft-termini + `%id`-decile stratifier (`INV-STRAT-TAX-DFS-1`), returning
/// indices into `pool.rows`.
fn select_stratified_cross_cluster_reps<S: VaultStorage>(
    svc: &VaultService<S>,
    rows: &[DecodedQueryRow],
    max_bio_leaves: usize,
    quotas: &CladeSamplingQuotas<'_>,
) -> Vec<usize> {
    if rows.len() <= max_bio_leaves {
        return (0..rows.len()).collect();
    }
    let reader = svc.reader();
    let meta_idx = reader.metadata();
    let candidates: Vec<crate::reader::stratify::StratifyCandidate> = rows
        .iter()
        .map(|r| {
            let tax_id_raw = r.tax_id.map_or(0, TaxId::get);
            let tax_dfs_key = crate::reader::stratify::resolve_tax_dfs_key(meta_idx, tax_id_raw);
            let termini_tier =
                crate::reader::stratify::termini_priority_tier(reader.seq_termini_at(r.seq_id));
            crate::reader::stratify::StratifyCandidate {
                raw_seq_id: r.seq_id.get(),
                tax_id_raw,
                tax_dfs_key,
                secondary_group_id: r.cluster_id.get(),
                pct_id: r.query_pct_id,
                cov: r.cov_to_query,
                termini_tier,
            }
        })
        .collect();
    if quotas.is_empty() {
        return crate::reader::stratify::select_tax_stratified_indices(
            &candidates,
            crate::reader::stratify::StratifyConfig::new(max_bio_leaves, None),
        );
    }

    let mut og_idx = Vec::new();
    let mut fg_idx = Vec::new();
    let mut bg_idx = Vec::new();
    let mut rest_idx = Vec::new();
    for (i, c) in candidates.iter().enumerate() {
        if quotas.outgroup.is_some_and(|bm| bm.contains(c.raw_seq_id)) {
            og_idx.push(i);
        } else if quotas
            .foreground
            .is_some_and(|bm| bm.contains(c.raw_seq_id))
        {
            fg_idx.push(i);
        } else if quotas
            .background
            .is_some_and(|bm| bm.contains(c.raw_seq_id))
        {
            bg_idx.push(i);
        } else {
            rest_idx.push(i);
        }
    }
    let og_q = if og_idx.is_empty() {
        0
    } else {
        og_idx.len().min((max_bio_leaves / 4).max(1))
    };
    let (fg_q, bg_q, rest_q) = allocate_ingroup_clade_quotas(
        fg_idx.len(),
        bg_idx.len(),
        rest_idx.len(),
        max_bio_leaves.saturating_sub(og_q),
    );
    let mut picked = Vec::with_capacity(max_bio_leaves);
    for (bucket, budget) in [
        (&og_idx, og_q),
        (&fg_idx, fg_q),
        (&bg_idx, bg_q),
        (&rest_idx, rest_q),
    ] {
        if budget == 0 || bucket.is_empty() {
            continue;
        }
        let sub: Vec<_> = bucket.iter().map(|&i| candidates[i]).collect();
        for local in crate::reader::stratify::select_tax_stratified_indices(
            &sub,
            crate::reader::stratify::StratifyConfig::new(budget, None),
        ) {
            picked.push(bucket[local]);
        }
    }
    picked.sort_unstable();
    picked.dedup();
    picked
}

/// Closed identity-frame discriminator preventing cross-frame `%ID` comparisons when assigning
/// cluster members to representative leaves (`E59` R1 Axis 3).
#[derive(Copy, Clone, Debug)]
enum MemberIdentityHint {
    /// Identity to the originating query sequence (used for decoded `pool.rows`).
    QueryFrame(u8),
    /// Identity to the owning `.pvault` cluster centroid (used for non-decoded `RawSeqEntry` members).
    CentroidFrame(u8),
}

/// Flat CSR grouping of representative leaf indices (`<= 256`) by ascending `cluster_id`.
struct ClusterRepGroups {
    /// `(raw_cluster_id, start_in_leaves, end_in_leaves)` sorted strictly by `raw_cluster_id`.
    clusters: Vec<(u32, usize, usize)>,
    /// Flat leaf indices (`0..k`) ordered by `raw_cluster_id`.
    leaf_indices: Vec<usize>,
}

impl ClusterRepGroups {
    fn from_rep_rows(rep_rows: &[&DecodedQueryRow]) -> Self {
        let mut pairs: Vec<(u32, usize)> = rep_rows
            .iter()
            .enumerate()
            .map(|(leaf_idx, row)| (row.cluster_id.get(), leaf_idx))
            .collect();
        pairs.sort_unstable();
        let mut clusters = Vec::new();
        let mut leaf_indices = Vec::with_capacity(pairs.len());
        let mut i = 0usize;
        while i < pairs.len() {
            let cid = pairs[i].0;
            let start = leaf_indices.len();
            while i < pairs.len() && pairs[i].0 == cid {
                leaf_indices.push(pairs[i].1);
                i += 1;
            }
            clusters.push((cid, start, leaf_indices.len()));
        }
        Self {
            clusters,
            leaf_indices,
        }
    }

    fn reps_for_cluster(&self, raw_cid: u32) -> Option<&[usize]> {
        let pos = self
            .clusters
            .binary_search_by_key(&raw_cid, |&(cid, _, _)| cid)
            .ok()?;
        let (_, start, end) = self.clusters[pos];
        Some(&self.leaf_indices[start..end])
    }
}

fn find_best_rep_among(
    rep_rows: &[&DecodedQueryRow],
    candidate_leaves: &[usize],
    tax_id: Option<TaxId>,
    hint: MemberIdentityHint,
) -> Option<usize> {
    let mut best_leaf: Option<usize> = None;
    let mut best_rank: (u8, u8) = (0, 0);
    for &leaf_idx in candidate_leaves {
        let rep = rep_rows[leaf_idx];
        let same_tax = u8::from(tax_id.is_some() && rep.tax_id == tax_id);
        let prox = match hint {
            MemberIdentityHint::QueryFrame(q_id) => {
                100u8.saturating_sub(rep.query_pct_id.abs_diff(q_id))
            }
            MemberIdentityHint::CentroidFrame(c_id) => {
                100u8.saturating_sub(rep.pct_id_to_centroid.abs_diff(c_id))
            }
        };
        let rank = (same_tax, prox);
        if best_leaf.is_none() || rank > best_rank {
            best_leaf = Some(leaf_idx);
            best_rank = rank;
        }
    }
    best_leaf
}

fn assign_decoded_rows_flat(
    pool: &ProjectedMemberPool,
    rep_rows: &[&DecodedQueryRow],
    groups: &ClusterRepGroups,
    leaf_counts: &mut [u32],
) -> (Vec<(u16, u32)>, HashSet<u32>) {
    let mut decoded_pairs: Vec<(u16, u32)> = Vec::with_capacity(pool.rows.len());
    let mut decoded_sids: HashSet<u32> = HashSet::with_capacity(pool.rows.len());
    let all_leaves: Vec<usize> = (0..rep_rows.len()).collect();

    for (leaf_idx, rep) in rep_rows.iter().enumerate() {
        let sid = rep.seq_id.get();
        if decoded_sids.insert(sid) {
            decoded_pairs.push((u16::try_from(leaf_idx).unwrap_or(0), sid));
            leaf_counts[leaf_idx] = leaf_counts[leaf_idx].saturating_add(1);
        }
    }
    for row in &pool.rows {
        let sid = row.seq_id.get();
        if !decoded_sids.insert(sid) {
            continue;
        }
        let candidates = groups
            .reps_for_cluster(row.cluster_id.get())
            .unwrap_or(&all_leaves);
        if let Some(leaf_idx) = find_best_rep_among(
            rep_rows,
            candidates,
            row.tax_id,
            MemberIdentityHint::QueryFrame(row.query_pct_id),
        ) {
            decoded_pairs.push((u16::try_from(leaf_idx).unwrap_or(0), sid));
            leaf_counts[leaf_idx] = leaf_counts[leaf_idx].saturating_add(1);
        }
    }
    (decoded_pairs, decoded_sids)
}

fn count_represented_non_decoded_cardinality<S: VaultStorage>(
    svc: &VaultService<S>,
    groups: &ClusterRepGroups,
    cand_bm: &RoaringBitmap,
    decoded_sids: &HashSet<u32>,
) -> u32 {
    let reader = svc.reader();
    let mut extra: u64 = 0;
    for &(raw_cid, _, _) in &groups.clusters {
        let Some(cid) = ClusterId::new(raw_cid) else {
            continue;
        };
        let Some(meta) = reader.cluster_meta(cid) else {
            continue;
        };
        let range = meta.seq_id_range();
        let total_in_cluster = cand_bm.range_cardinality(range.clone());
        let decoded_in_cluster = decoded_sids
            .iter()
            .filter(|&&sid| sid >= range.start && sid < range.end)
            .count() as u64;
        extra = extra.saturating_add(total_in_cluster.saturating_sub(decoded_in_cluster));
    }
    u32::try_from((decoded_sids.len() as u64).saturating_add(extra)).unwrap_or(u32::MAX)
}

fn collect_multi_rep_non_decoded_assignments<S: VaultStorage>(
    svc: &VaultService<S>,
    rep_rows: &[&DecodedQueryRow],
    groups: &ClusterRepGroups,
    cand_bm: &RoaringBitmap,
    decoded_sids: &HashSet<u32>,
    leaf_counts: &mut [u32],
) -> Vec<(u16, u32)> {
    let reader = svc.reader();
    let meta_idx = reader.metadata();
    let mut tax_cache = SeqTaxRankCache::default();
    let mut multi_rep_pairs: Vec<(u16, u32)> = Vec::new();

    for &(raw_cid, start, end) in &groups.clusters {
        let Some(cid) = ClusterId::new(raw_cid) else {
            continue;
        };
        let Some(meta) = reader.cluster_meta(cid) else {
            continue;
        };
        let reps = &groups.leaf_indices[start..end];
        let range = meta.seq_id_range();
        if reps.len() == 1 {
            // O(1) count for single-rep clusters without scanning seq_entry or taxonomy.
            let total_in_cluster = cand_bm.range_cardinality(range.clone());
            let decoded_in_cluster = decoded_sids
                .iter()
                .filter(|&&sid| sid >= range.start && sid < range.end)
                .count() as u64;
            let extra = u32::try_from(total_in_cluster.saturating_sub(decoded_in_cluster))
                .unwrap_or(u32::MAX);
            leaf_counts[reps[0]] = leaf_counts[reps[0]].saturating_add(extra);
            continue;
        }
        for raw_sid in cand_bm.range(range) {
            if decoded_sids.contains(&raw_sid) {
                continue;
            }
            let sid = SeqId::new(raw_sid);
            let tax_id = sid.and_then(|s| meta_idx.seq_tax_id_cached(s, &mut tax_cache));
            let centroid_pct_id = sid
                .and_then(|s| reader.seq_entry(s))
                .map_or(50, |e| e.pct_id_to_centroid);
            if let Some(leaf_idx) = find_best_rep_among(
                rep_rows,
                reps,
                tax_id,
                MemberIdentityHint::CentroidFrame(centroid_pct_id),
            ) {
                multi_rep_pairs.push((u16::try_from(leaf_idx).unwrap_or(0), raw_sid));
                leaf_counts[leaf_idx] = leaf_counts[leaf_idx].saturating_add(1);
            }
        }
    }
    multi_rep_pairs
}

fn scatter_partition_csr<S: VaultStorage>(
    svc: &VaultService<S>,
    groups: &ClusterRepGroups,
    decoded_pairs: &[(u16, u32)],
    multi_rep_pairs: &[(u16, u32)],
    single_rep_scatter: Option<(&RoaringBitmap, &HashSet<u32>)>,
    leaf_counts: &[u32],
) -> LeafMemberPartition {
    let k = leaf_counts.len();
    let mut init_offsets = Vec::with_capacity(k + 1);
    let mut running = 0usize;
    init_offsets.push(0u32);
    for &cnt in leaf_counts {
        running = running.saturating_add(cnt as usize);
        init_offsets.push(u32::try_from(running).unwrap_or(u32::MAX));
    }
    let mut init_seq_ids = vec![0u32; running];
    let mut cursors: Vec<usize> = init_offsets[..k].iter().map(|&o| o as usize).collect();

    for &(leaf_u16, sid) in decoded_pairs.iter().chain(multi_rep_pairs.iter()) {
        let leaf = usize::from(leaf_u16);
        let pos = cursors[leaf];
        if pos < init_seq_ids.len() {
            init_seq_ids[pos] = sid;
            cursors[leaf] = pos + 1;
        }
    }
    if let Some((cand_bm, decoded_sids)) = single_rep_scatter {
        let reader = svc.reader();
        for &(raw_cid, start, end) in &groups.clusters {
            if end - start != 1 {
                continue;
            }
            let Some(cid) = ClusterId::new(raw_cid) else {
                continue;
            };
            let Some(meta) = reader.cluster_meta(cid) else {
                continue;
            };
            let leaf = groups.leaf_indices[start];
            let end_limit = init_offsets[leaf + 1] as usize;
            for raw_sid in cand_bm.range(meta.seq_id_range()) {
                if decoded_sids.contains(&raw_sid) {
                    continue;
                }
                let pos = cursors[leaf];
                if pos < end_limit {
                    init_seq_ids[pos] = raw_sid;
                    cursors[leaf] = pos + 1;
                }
            }
        }
    }
    for leaf in 0..k {
        let s = init_offsets[leaf] as usize;
        let e = init_offsets[leaf + 1] as usize;
        init_seq_ids[s..e].sort_unstable();
    }

    LeafMemberPartition {
        bio_rep_count: k,
        init_offsets,
        init_seq_ids,
    }
}

fn build_cross_cluster_leaf_partition<S: VaultStorage>(
    svc: &VaultService<S>,
    pool: &ProjectedMemberPool,
    rep_indices: &[usize],
    candidate_seqs: Option<&RoaringBitmap>,
    sdp_active: bool,
    materialize_non_decoded: bool,
) -> (LeafMemberPartition, u32) {
    let k = rep_indices.len();
    let rep_rows: Vec<&DecodedQueryRow> = rep_indices.iter().map(|&i| &pool.rows[i]).collect();
    let groups = ClusterRepGroups::from_rep_rows(&rep_rows);
    let mut leaf_counts = vec![0u32; k];

    // 1–2. Assign all SDP-verified decoded members (<= 2,048 rows) in query frame.
    let (decoded_pairs, decoded_sids) =
        assign_decoded_rows_flat(pool, &rep_rows, &groups, &mut leaf_counts);

    // 3. For non-SDP handles, either compute exact total cardinality in O(clusters) when
    //    `slice_subclade == false`, or perform flat 2-pass CSR assignment with bounded `decoded_sids`.
    let (multi_rep_pairs, single_rep_scatter, total_represented) =
        if !sdp_active && let Some(cand_bm) = candidate_seqs {
            if materialize_non_decoded {
                let pairs = collect_multi_rep_non_decoded_assignments(
                    svc,
                    &rep_rows,
                    &groups,
                    cand_bm,
                    &decoded_sids,
                    &mut leaf_counts,
                );
                let total: u32 = leaf_counts.iter().copied().fold(0u32, u32::saturating_add);
                (pairs, Some((cand_bm, &decoded_sids)), total)
            } else {
                let total =
                    count_represented_non_decoded_cardinality(svc, &groups, cand_bm, &decoded_sids);
                (Vec::new(), None, total)
            }
        } else {
            let total: u32 = leaf_counts.iter().copied().fold(0u32, u32::saturating_add);
            (Vec::new(), None, total)
        };

    // 4. Flat prefix-sum CSR allocation & direct scatter (zero jagged Vec<Vec<u32>>).
    let partition = scatter_partition_csr(
        svc,
        &groups,
        &decoded_pairs,
        &multi_rep_pairs,
        single_rep_scatter,
        &leaf_counts,
    );
    (partition, total_represented)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "total_leaves <= 256 fits in u16 and q_len <= MAX_COLABFOLD_QUERY_RESIDUES fits in u16"
)]
fn build_cross_cluster_leaf_nodes_and_matrix<S: VaultStorage>(
    svc: &VaultService<S>,
    query_residues: &[Residue],
    query_label: &str,
    pool: &ProjectedMemberPool,
    rep_indices: &[usize],
    partition: &LeafMemberPartition,
) -> (Vec<TreeNode>, Vec<u8>) {
    let q_len = query_residues.len();
    let total_leaves = rep_indices.len().saturating_add(1);
    let max_nodes = (2 * total_leaves).saturating_sub(1).max(1);
    let mut nodes = Vec::with_capacity(max_nodes);
    let mut aligned_matrix = vec![CENTROID_GAP_BYTE; total_leaves * q_len];
    let meta_idx = svc.reader().metadata();
    let leaf_sids: Vec<SeqId> = rep_indices
        .iter()
        .map(|&row_idx| pool.rows[row_idx].seq_id)
        .collect();
    let leaf_headers = meta_idx.get_headers_batch(&leaf_sids);

    for ((leaf_idx, &row_idx), header_res) in rep_indices.iter().enumerate().zip(leaf_headers) {
        let row = &pool.rows[row_idx];
        let src = &pool.flat_matrix[row.row_offset * q_len..(row.row_offset + 1) * q_len];
        aligned_matrix[leaf_idx * q_len..(leaf_idx + 1) * q_len].copy_from_slice(src);

        let (accession, description) = header_res.map_or_else(
            |_| (format!("seq_{}", row.seq_id.get()), None),
            |(acc, desc)| (acc, (!desc.is_empty()).then_some(desc)),
        );
        let taxon_label = row.tax_id.map_or_else(
            || "Unclassified".to_owned(),
            |tid| meta_idx.taxon_display_label(tid),
        );
        let rep_count = partition.init_offsets[leaf_idx + 1] - partition.init_offsets[leaf_idx];
        let node_id = TreeNodeId::new(leaf_idx as u16).unwrap_or(TreeNodeId::ROOT_ZERO);
        nodes.push(TreeNode {
            node_id,
            parent: None,
            left_child: None,
            right_child: None,
            branch_length: 0.0,
            distance_from_root: 0.0,
            leaf_span_start: leaf_idx as u16,
            leaf_span_len: 1,
            represented_seq_count: rep_count,
            kind: TreeNodeKind::Leaf(TreeLeafMeta {
                seq_id: Some(row.seq_id),
                accession,
                description,
                tax_id: row.tax_id,
                taxon_label,
                pct_id_to_centroid: Percentage::clamped(row.pct_id_to_centroid),
                cov_to_centroid: Percentage::clamped(row.cov_to_centroid),
                query_pct_id: Some(Percentage::clamped(row.query_pct_id)),
                seq_len: row.seq_len,
                is_centroid: row.is_centroid,
                is_pinned_construct: false,
                selected_col_residue: None,
            }),
        });
    }

    // Anchor originating query as the final pinned leaf (`seq_id = None`, `query_pct_id = 100`).
    let q_leaf_idx = rep_indices.len();
    let q_row = &mut aligned_matrix[q_leaf_idx * q_len..(q_leaf_idx + 1) * q_len];
    for (dst, &aa) in q_row.iter_mut().zip(query_residues.iter()) {
        let code = aa.as_u8();
        *dst = if code < 20 { code } else { CENTROID_GAP_BYTE };
    }
    let q_node_id = TreeNodeId::new(q_leaf_idx as u16).unwrap_or(TreeNodeId::ROOT_ZERO);
    let label = if query_label.trim().is_empty() {
        "Query".to_owned()
    } else {
        query_label.trim().to_owned()
    };
    nodes.push(TreeNode {
        node_id: q_node_id,
        parent: None,
        left_child: None,
        right_child: None,
        branch_length: 0.0,
        distance_from_root: 0.0,
        leaf_span_start: q_leaf_idx as u16,
        leaf_span_len: 1,
        represented_seq_count: 0,
        kind: TreeNodeKind::Leaf(TreeLeafMeta {
            seq_id: None,
            accession: label,
            description: Some("Originating query anchor sequence".to_owned()),
            tax_id: None,
            taxon_label: "Query Anchor".to_owned(),
            pct_id_to_centroid: Percentage::FULL,
            cov_to_centroid: Percentage::FULL,
            query_pct_id: Some(Percentage::FULL),
            seq_len: q_len.min(usize::from(u16::MAX)) as u16,
            is_centroid: false,
            is_pinned_construct: true,
            selected_col_residue: None,
        }),
    });

    (nodes, aligned_matrix)
}

struct CrossClusterTaxonSummary {
    mean_pct_id: u64,
    distinct_tax_count: usize,
    top_superkingdoms: Vec<TaxonCountDto>,
    top_clades: Vec<TaxonCountDto>,
    top_tax_ids: Vec<TaxonCountDto>,
}

fn collect_cross_cluster_taxon_summary<S: VaultStorage>(
    svc: &VaultService<S>,
    pool: &ProjectedMemberPool,
    total_represented: u32,
) -> CrossClusterTaxonSummary {
    let mut tax_counts: HashMap<TaxId, u64> = HashMap::new();
    let mut sum_query_pct = 0u64;
    for r in &pool.rows {
        sum_query_pct += u64::from(r.query_pct_id);
        if let Some(tid) = r.tax_id {
            *tax_counts.entry(tid).or_insert(0) += 1;
        }
    }
    let distinct_tax_count = tax_counts.len();
    let meta_idx = svc.reader().metadata();
    let (top_tax_ids, top_superkingdoms, top_clades) =
        super::overview::rollup_cluster_taxon_summary(meta_idx, tax_counts);
    let mean_pct_id = if pool.rows.is_empty() {
        100
    } else {
        let _ = total_represented;
        sum_query_pct / (pool.rows.len() as u64)
    };
    CrossClusterTaxonSummary {
        mean_pct_id,
        distinct_tax_count,
        top_superkingdoms,
        top_clades,
        top_tax_ids,
    }
}

fn resolve_cross_cluster_clade_and_asr(
    tree: &PhylogeneticTree,
    target_node: TreeNodeId,
    opts: &CrossClusterInspectOptions<'_>,
) -> anyhow::Result<(Option<RoaringBitmap>, Option<AncestralNodeReconstruction>)> {
    if !opts.slice_subclade && opts.asr_model.is_none() {
        return Ok((None, None));
    }
    let Some(bm) = tree.clade_bitmap(target_node) else {
        anyhow::bail!("Invalid phylogenetic TreeNodeId {}", target_node.get());
    };
    if bm.is_empty() {
        let is_pinned = tree
            .nodes
            .get(target_node.as_usize())
            .is_some_and(|n| matches!(&n.kind, TreeNodeKind::Leaf(m) if m.is_pinned_construct));
        if is_pinned {
            anyhow::bail!(
                "TreeNodeId {} is the synthetic pinned query anchor leaf (0 database members); choose an internal clade node or biological leaf instead",
                target_node.get()
            );
        }
        anyhow::bail!(
            "TreeNodeId {} represents 0 database sequences",
            target_node.get()
        );
    }
    let asr_out = match opts.asr_model {
        Some(model) => Some(tree.reconstruct_ancestral_node(target_node, model)?),
        None => None,
    };
    Ok((opts.slice_subclade.then_some(bm), asr_out))
}

/// Exports a single-cluster query-projected `.a3m` MSA with active query-frame filtering
/// (`min_query_pct_id` / `min_query_cov`) directly from a [`pvault_storage::reader::VaultReader`].
pub fn materialize_single_cluster_query_filtered_msa_with_reader<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    req: &SingleClusterQueryMsaRequest<'_>,
) -> anyhow::Result<(ExportedA3mSlab, u32)> {
    let q_len = req.query_residues.len();
    anyhow::ensure!(q_len > 0, "Query sequence cannot be empty");
    let _ = reader
        .index_view()
        .cluster_meta(req.cluster_id)
        .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", req.cluster_id.get()))?;
    let max_total_inclusive = req.max_rows.map_or(usize::MAX, |n| n.get() as usize).max(1);
    let max_member_rows = max_total_inclusive.saturating_sub(1);
    let query_ascii: Vec<u8> = req
        .query_residues
        .iter()
        .map(|r| r.to_ascii_upper())
        .collect();
    let mut out_chunk = crate::reader::A3mChunkSlab::default();
    out_chunk.push_row_slices(None, b"query", &query_ascii)?;
    if max_member_rows == 0 {
        return Ok((ExportedA3mSlab::from_single_chunk(out_chunk), 0));
    }

    let prefilter_members = bounded_query_prefilter_pool(max_member_rows);
    let prefilter_max_rows =
        NonZeroU32::new(u32::try_from(prefilter_members.saturating_add(1)).unwrap_or(u32::MAX));
    let export_query = crate::reader::MsaExportQuery {
        cluster_id: req.cluster_id,
        mode: crate::reader::MsaProjectionMode::QueryProjected {
            query: req.query_residues,
            cols: None,
        },
        filter: req.filter.clone(),
        prosite_pattern: None,
        sdp_constraints: req.sdp_constraints,
        max_rows: prefilter_max_rows,
        header_format: req.header_format,
    };
    let raw_slab = crate::reader::VaultExportExt::export_cluster_a3m_subsampled_slab(
        reader,
        &export_query,
        MsaSubsamplingMode::TopIdentity,
    )?;
    let mut member_chunk = crate::reader::A3mChunkSlab::default();
    for (idx, (span, hdr, seq)) in raw_slab.iter_rows().enumerate() {
        if idx == 0 && span.seq_id.is_none() {
            continue;
        }
        member_chunk.push_row_slices(span.seq_id, hdr.as_bytes(), seq)?;
    }
    let filtered = filter_member_slab_by_query_and_sdp(
        &ExportedA3mSlab::from_single_chunk(member_chunk),
        req.query_residues,
        req.query_filter,
        &[],
    )?;
    let member_subsampling =
        clamp_subsampling_for_member_slab(req.subsampling, max_member_rows.max(1));
    let subsampled_members = if filtered.member_slab.is_empty() {
        filtered.member_slab
    } else {
        crate::reader::subsample_exported_a3m_slab(filtered.member_slab, member_subsampling)
    };
    for (span, hdr, seq) in subsampled_members.iter_rows() {
        if out_chunk.rows.len() >= max_total_inclusive {
            break;
        }
        out_chunk.push_row_slices(span.seq_id, hdr.as_bytes(), seq)?;
    }
    Ok((
        ExportedA3mSlab::from_single_chunk(out_chunk),
        filtered.query_filter_dropped_count,
    ))
}

impl<S: VaultStorage> VaultService<S> {
    /// Inspects a provenance-free multi-cluster union bitmap (auto-anchored on the largest
    /// surviving cluster, tie-broken by `.p3d` availability then lowest `ClusterId`, or pinned via
    /// `spec.explicit_anchor`, `INV-E64-UNION-AUTO-ANCHOR-4`).
    pub fn inspect_union_clusters(
        &self,
        spec: &CrossClusterUnionAnchorSpec<'_>,
        opts: &CrossClusterInspectOptions<'_>,
    ) -> anyhow::Result<CrossClusterInspectionOutcome> {
        let anchor = resolve_union_anchor_frame(self, spec)?;
        let ctx = CrossClusterQueryContext::from_union_anchor(&anchor, spec.candidate_seqs);
        self.inspect_cross_cluster_query(&ctx, opts)
    }

    /// Materializes a transitive `.a3m` MSA across a provenance-free multi-cluster union bitmap
    /// (`INV-E64-UNION-AUTO-ANCHOR-4`).
    pub fn materialize_union_msa(
        &self,
        spec: &CrossClusterUnionAnchorSpec<'_>,
        opts: &CrossClusterMsaOptions<'_>,
    ) -> anyhow::Result<CrossClusterMsaOutcome> {
        self.materialize_union_msa_with_cov_reverify(spec, opts, None)
    }

    /// Materializes a transitive `.a3m` MSA across a provenance-free multi-cluster union bitmap
    /// with optional export-time canonical `X`-excluded `WHERE cov` re-verification
    /// (`INV-E64-UNION-AUTO-ANCHOR-4`, `INV-MSA-IUPAC-X-UNOBSERVED-1`).
    pub fn materialize_union_msa_with_cov_reverify(
        &self,
        spec: &CrossClusterUnionAnchorSpec<'_>,
        opts: &CrossClusterMsaOptions<'_>,
        where_cov_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<CrossClusterMsaOutcome> {
        let anchor = resolve_union_anchor_frame(self, spec)?;
        let ctx = CrossClusterQueryContext::from_union_anchor(&anchor, spec.candidate_seqs);
        self.materialize_cross_cluster_msa_with_cov_reverify(&ctx, opts, where_cov_expr)
    }

    /// Inspects a query-anchored or union-anchored cross-cluster handle, building a bounded
    /// `<= 4 MiB` projected A3M, `BioNJ`/UPGMA tree (`LgGamma4Ml` default), conservation/Neff
    /// profile, per-cluster 3Di/1D alignment & abstention telemetry, and optional LG+Γ4 ASR
    /// subclade slice (`INV-E59-CROSS-CLUSTER-BOUNDS-4`, `INV-E64-TWILIGHT-3DI-FOLD-GATE-3`).
    pub fn inspect_cross_cluster_query(
        &self,
        ctx: &CrossClusterQueryContext<'_>,
        opts: &CrossClusterInspectOptions<'_>,
    ) -> anyhow::Result<CrossClusterInspectionOutcome> {
        let q_len = ctx.query_residues.len();
        anyhow::ensure!(q_len > 0, "Originating query sequence cannot be empty");
        validate_query_frame_sdp_constraints(q_len, opts.sdp_constraints)?;

        let reconciled = reconcile_clusters_with_3di_gate(self, ctx)?;
        let bytes_per_row = q_len.saturating_add(96).max(128);
        let max_rows_by_mem = (MAX_CROSS_CLUSTER_INSPECT_A3M_BYTES / bytes_per_row)
            .clamp(opts.max_leaves.as_usize(), 2_048);
        let max_total_u32 = NonZeroU32::new(u32::try_from(max_rows_by_mem).unwrap_or(2_048))
            .unwrap_or(NonZeroU32::MIN);

        let slab = project_cross_cluster_a3m_slab(
            self,
            ctx,
            &reconciled.hits,
            CrossClusterProjectSpec {
                max_total_rows: max_total_u32,
                subsampling: MsaSubsamplingMode::TopIdentity,
                clone_prune_ceiling: ClonePruneCeiling::Disabled,
                header_format: MsaHeaderFormat::AccessionOnly,
                filter_mode: ColabFoldFilterMode::Filtered,
                disable_1d_pssm_realign: reconciled.has_joint_3di,
            },
        )?;
        let pool = decode_projected_member_pool(
            self,
            ctx.query_residues,
            &slab,
            opts.sdp_constraints,
            MAX_CROSS_CLUSTER_INSPECT_A3M_BYTES,
        );
        if pool.rows.is_empty() {
            if !opts.sdp_constraints.is_empty() {
                anyhow::bail!(
                    "Zero surviving sequences passed query-frame SDP rules ({} dropped)",
                    pool.sdp_dropped_count
                );
            }
            anyhow::bail!("Zero surviving sequences projected onto the originating query frame");
        }

        let mut quotas = opts.sampling_quotas;
        if quotas.outgroup.is_none()
            && let Some(ref og) = opts.outgroup
        {
            quotas.outgroup = og.matched_seq_ids;
        }
        let max_bio = opts.max_leaves.as_usize().saturating_sub(1).max(1);
        let rep_indices = select_stratified_cross_cluster_reps(self, &pool.rows, max_bio, &quotas);
        let (partition, total_represented) = build_cross_cluster_leaf_partition(
            self,
            &pool,
            &rep_indices,
            ctx.candidate_seqs,
            !opts.sdp_constraints.is_empty(),
            opts.slice_subclade,
        );
        let (leaf_nodes, aligned_matrix) = build_cross_cluster_leaf_nodes_and_matrix(
            self,
            ctx.query_residues,
            ctx.query_label,
            &pool,
            &rep_indices,
            &partition,
        );
        let primary_cid = ctx
            .anchor_cluster_id
            .or_else(|| reconciled.hits.first().map(|h| h.cluster_id))
            .unwrap_or(ClusterId::ZERO);

        let tree = build_phylogeny_from_aligned_matrix(AlignedMatrixTreeInput {
            cluster_id: primary_cid,
            alignment_basis: ctx.tree_alignment_basis(),
            algorithm: opts.algorithm,
            metric: opts.metric,
            min_col_occupancy: opts.min_col_occupancy,
            total_active_seqs: total_represented,
            reference_residues: ctx.query_residues.to_vec(),
            aligned_matrix,
            leaf_nodes,
            partition,
            outgroup: opts.outgroup.as_ref().map(OutgroupSpec::to_owned_spec),
            newick_label_mode: opts.newick_label_mode,
        })?;

        let target_node = opts.node_id.or(tree.root).unwrap_or(TreeNodeId::ROOT_ZERO);
        let (clade_bitmap, asr) = resolve_cross_cluster_clade_and_asr(&tree, target_node, opts)?;
        let (dto, column_conservation) =
            self.build_cross_cluster_inspection_dto(ctx, opts, &reconciled, &pool, &tree);

        let sdp_matched_count = (!opts.sdp_constraints.is_empty())
            .then(|| u32::try_from(pool.rows.len()).unwrap_or(u32::MAX));
        Ok(CrossClusterInspectionOutcome {
            dto,
            tree,
            target_node,
            clade_bitmap,
            asr,
            cluster_count: reconciled.cluster_count,
            clusters_evaluated: reconciled.clusters_evaluated,
            sdp_matched_count,
            column_conservation,
        })
    }

    fn build_cross_cluster_inspection_dto(
        &self,
        ctx: &CrossClusterQueryContext<'_>,
        opts: &CrossClusterInspectOptions<'_>,
        reconciled: &ReconciledClusters,
        pool: &ProjectedMemberPool,
        tree: &PhylogeneticTree,
    ) -> (
        ClusterInspectionDto,
        Vec<super::dto::ClusterColumnConservationRow>,
    ) {
        let primary_cid = tree.cluster_id;
        let total_represented = tree.total_active_seqs;
        let q_len = ctx.query_residues.len();
        let profile_rows = pool.rows.len().min(1_024);
        let profile = compute_conservation_profile_from_flat_matrix(
            primary_cid,
            ctx.query_residues.to_vec(),
            &pool.flat_matrix[..profile_rows * q_len],
            profile_rows,
            total_represented,
        );
        let consensus_preview: String = profile
            .columns
            .iter()
            .take(64)
            .map(|c| char::from(c.dominant_residue.to_ascii_upper()))
            .collect();
        let col_dtos = Self::build_most_conserved_columns(&profile, opts.top_k_cols);
        let column_conservation = Self::build_all_column_conservation_rows(&profile, None);
        let taxon_summary = collect_cross_cluster_taxon_summary(self, pool, total_represented);
        let frame_label = if ctx.query_label.trim().is_empty() {
            "query".to_owned()
        } else {
            ctx.query_label.trim().to_owned()
        };

        let dto = ClusterInspectionDto {
            cluster_id: primary_cid.get(),
            entity_kind: self.reader.entity_kind(),
            family_id: None,
            family_name: None,
            centroid_seq_id: reconciled
                .hits
                .first()
                .map_or(0, |h| h.centroid_seq_id.get()),
            centroid_accession: frame_label.clone(),
            centroid_description: format!(
                "Query-anchored cross-cluster cohort ({} surviving clusters)",
                reconciled.cluster_count
            ),
            centroid_is_fragment: false,
            member_count: total_represented,
            intact_n_term_count: None,
            intact_c_term_count: None,
            centroid_len: u16::try_from(q_len).unwrap_or(u16::MAX),
            mean_pct_id: taxon_summary.mean_pct_id,
            distinct_tax_count: taxon_summary.distinct_tax_count,
            neff: profile.neff,
            neff_per_sqrt_len: profile.neff_per_sqrt_len,
            cluster_neff: None,
            neff_basis: Some(pvault_core::types::NeffBasisKind::RawSampleEkebergPool),
            msa_pool_rows: Some(u32::try_from(profile_rows).unwrap_or(u32::MAX)),
            foldability_tier: profile.foldability_tier.as_str().to_owned(),
            conserved_columns_frame_accession: Some(frame_label),
            most_conserved_columns: col_dtos,
            top_superkingdoms: taxon_summary.top_superkingdoms,
            top_clades: taxon_summary.top_clades,
            top_tax_ids: taxon_summary.top_tax_ids,
            consensus_preview,
            spatial_conservation: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
            alignment_basis: Some(ctx.tree_alignment_basis()),
            saturated_pair_fraction: tree.saturated_pair_fraction,
            cluster_count: Some(reconciled.cluster_count),
            clusters_evaluated: (reconciled.clusters_evaluated < reconciled.cluster_count)
                .then_some(reconciled.clusters_evaluated),
            anchor_cluster_id: ctx.anchor_cluster_id.map(ClusterId::get),
            anchor_origin: Some(ctx.anchor_origin),
            cluster_alignments: reconciled.cluster_alignments.clone(),
            abstained_clusters: reconciled.abstained_clusters.clone(),
        };
        (dto, column_conservation)
    }

    /// Materializes a query-anchored or union-anchored `.a3m` MSA across surviving clusters using
    /// the shared 3Di-gated reconciler and `synthesize_query_msa_from_clusters_with_pssm` pipeline
    /// (`INV-E59-CROSS-CLUSTER-BOUNDS-4`, `INV-E59-MAX-ID-MONOTONIC-5`,
    /// `INV-MSA-QUERY-FILTER-ZERO-OVERHEAD-3`, `INV-E64-TWILIGHT-3DI-FOLD-GATE-3`).
    pub fn materialize_cross_cluster_msa(
        &self,
        ctx: &CrossClusterQueryContext<'_>,
        opts: &CrossClusterMsaOptions<'_>,
    ) -> anyhow::Result<CrossClusterMsaOutcome> {
        self.materialize_cross_cluster_msa_with_cov_reverify(ctx, opts, None)
    }

    /// Materializes a query-anchored `.a3m` MSA across a provenance-backed handle's surviving
    /// clusters with optional zero-reingest centroid-frame `WHERE cov` re-verification
    /// (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
    pub fn materialize_cross_cluster_msa_with_cov_reverify(
        &self,
        ctx: &CrossClusterQueryContext<'_>,
        opts: &CrossClusterMsaOptions<'_>,
        where_cov_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<CrossClusterMsaOutcome> {
        let q_len = ctx.query_residues.len();
        anyhow::ensure!(q_len > 0, "Originating query sequence cannot be empty");
        let query_filter =
            QueryFrameMsaFilter::try_from_raw(opts.min_query_pct_id, opts.min_query_cov)?;
        validate_query_frame_sdp_constraints(q_len, opts.sdp_constraints)?;
        let cov_reverify =
            CanonicalCovReverify::new(where_cov_expr, pvault_core::types::PercentageRange::ALL);

        let reconciled = reconcile_clusters_with_3di_gate(self, ctx)?;
        let candidate_seq_count = ctx.candidate_seqs.map_or_else(
            || {
                reconciled
                    .hits
                    .iter()
                    .fold(0u32, |acc, h| acc.saturating_add(h.member_count))
            },
            |bm| u32::try_from(bm.len()).unwrap_or(u32::MAX),
        );

        let max_total_inclusive = opts.max_sequences.get() as usize;
        let max_member_rows = max_total_inclusive.saturating_sub(1);
        let query_ascii: Vec<u8> = ctx
            .query_residues
            .iter()
            .map(|r| r.to_ascii_upper())
            .collect();
        let query_header = if ctx.query_label.trim().is_empty() {
            "query"
        } else {
            ctx.query_label.trim()
        };

        let mut out_chunk = crate::reader::A3mChunkSlab::default();
        out_chunk.push_row_slices(None, query_header.as_bytes(), &query_ascii)?;

        if max_member_rows == 0 && opts.sdp_constraints.is_empty() {
            return Ok(CrossClusterMsaOutcome {
                slab: ExportedA3mSlab::from_single_chunk(out_chunk),
                query_len: q_len,
                alignment_basis: ctx.tree_alignment_basis(),
                anchor_cluster_id: ctx.anchor_cluster_id.map(ClusterId::get),
                anchor_origin: ctx.anchor_origin,
                cluster_count: reconciled.cluster_count,
                clusters_evaluated: reconciled.clusters_evaluated,
                candidate_seq_count,
                sdp_dropped_count: 0,
                query_filter_dropped_count: 0,
                cluster_alignments: reconciled.cluster_alignments,
                abstained_clusters: reconciled.abstained_clusters,
            });
        }

        if query_filter.is_active() || cov_reverify.is_active() {
            return self.materialize_cross_cluster_msa_query_filtered(
                CrossClusterQueryFilteredSpec {
                    ctx,
                    opts,
                    query_filter,
                    cov_reverify,
                    reconciled,
                    candidate_seq_count,
                },
                out_chunk,
            );
        }

        self.materialize_cross_cluster_msa_default(
            ctx,
            opts,
            reconciled,
            candidate_seq_count,
            out_chunk,
        )
    }

    fn materialize_cross_cluster_msa_default(
        &self,
        ctx: &CrossClusterQueryContext<'_>,
        opts: &CrossClusterMsaOptions<'_>,
        reconciled: ReconciledClusters,
        candidate_seq_count: u32,
        mut out_chunk: crate::reader::A3mChunkSlab,
    ) -> anyhow::Result<CrossClusterMsaOutcome> {
        let q_len = ctx.query_residues.len();
        let max_total_inclusive = opts.max_sequences.get() as usize;
        let max_member_rows = max_total_inclusive.saturating_sub(1);
        let member_budget =
            NonZeroU32::new(u32::try_from(max_member_rows.max(1)).unwrap_or(u32::MAX))
                .unwrap_or(NonZeroU32::MIN);
        let raw_slab = project_cross_cluster_a3m_slab(
            self,
            ctx,
            &reconciled.hits,
            CrossClusterProjectSpec {
                max_total_rows: member_budget,
                subsampling: opts.subsampling,
                clone_prune_ceiling: opts.clone_prune_ceiling,
                header_format: opts.header_format,
                filter_mode: ColabFoldFilterMode::Filtered,
                disable_1d_pssm_realign: reconciled.has_joint_3di,
            },
        )?;

        let mut sdp_dropped_count = 0u32;
        let mut sdp_matched_any = false;
        let mut scratch_row = if opts.sdp_constraints.is_empty() {
            Vec::new()
        } else {
            vec![CENTROID_GAP_BYTE; q_len]
        };
        let mut scratch_ins = if opts.sdp_constraints.is_empty() {
            Vec::new()
        } else {
            vec![0u16; q_len]
        };
        let mut scratch_opt_res = Vec::with_capacity(if opts.sdp_constraints.is_empty() {
            0
        } else {
            q_len
        });

        for (span, hdr, seq) in raw_slab.iter_rows() {
            if !opts.sdp_constraints.is_empty() {
                parse_a3m_row_to_query_columns(seq, &mut scratch_row, Some(&mut scratch_ins));
                if !row_passes_query_sdp(
                    &scratch_row,
                    &scratch_ins,
                    opts.sdp_constraints,
                    &mut scratch_opt_res,
                ) {
                    sdp_dropped_count = sdp_dropped_count.saturating_add(1);
                    continue;
                }
                sdp_matched_any = true;
            }
            if out_chunk.rows.len() >= max_total_inclusive {
                break;
            }
            out_chunk.push_row_slices(span.seq_id, hdr.as_bytes(), seq)?;
        }

        if !sdp_matched_any && !opts.sdp_constraints.is_empty() {
            anyhow::bail!(
                "Zero surviving sequences passed query-frame SDP rules ({sdp_dropped_count} dropped)"
            );
        }

        Ok(CrossClusterMsaOutcome {
            slab: ExportedA3mSlab::from_single_chunk(out_chunk),
            query_len: q_len,
            alignment_basis: ctx.tree_alignment_basis(),
            anchor_cluster_id: ctx.anchor_cluster_id.map(ClusterId::get),
            anchor_origin: ctx.anchor_origin,
            cluster_count: reconciled.cluster_count,
            clusters_evaluated: reconciled.clusters_evaluated,
            candidate_seq_count,
            sdp_dropped_count,
            query_filter_dropped_count: 0,
            cluster_alignments: reconciled.cluster_alignments,
            abstained_clusters: reconciled.abstained_clusters,
        })
    }

    fn filter_cross_cluster_pass_slab(
        &self,
        raw_slab: &ExportedA3mSlab,
        query_residues: &[Residue],
        query_filter: QueryFrameMsaFilter,
        cov_reverify: CanonicalCovReverify<'_>,
        sdp_constraints: &[ColumnConstraint],
    ) -> anyhow::Result<FilteredMemberSlabOutcome> {
        let mut cov_reverify_dropped = 0u32;
        let cov_filtered_slab: Option<ExportedA3mSlab> = if cov_reverify.is_active() {
            let sids: Vec<SeqId> = raw_slab
                .iter_rows()
                .filter_map(|(span, _, _)| span.seq_id)
                .collect();
            let passing_bm =
                filter_seq_ids_by_canonical_cov_to_centroid(self.reader(), &sids, cov_reverify)?;
            let mut kept_chunk = crate::reader::A3mChunkSlab::default();
            for (span, hdr, seq) in raw_slab.iter_rows() {
                if span
                    .seq_id
                    .is_some_and(|sid| !passing_bm.contains(sid.get()))
                {
                    cov_reverify_dropped = cov_reverify_dropped.saturating_add(1);
                    continue;
                }
                kept_chunk.push_row_slices(span.seq_id, hdr.as_bytes(), seq)?;
            }
            Some(ExportedA3mSlab::from_single_chunk(kept_chunk))
        } else {
            None
        };
        let active_slab = cov_filtered_slab.as_ref().unwrap_or(raw_slab);
        let mut outcome = filter_member_slab_by_query_and_sdp(
            active_slab,
            query_residues,
            query_filter,
            sdp_constraints,
        )?;
        outcome.query_filter_dropped_count = outcome
            .query_filter_dropped_count
            .saturating_add(cov_reverify_dropped);
        Ok(outcome)
    }

    fn project_and_filter_cross_cluster_members(
        &self,
        spec: &CrossClusterQueryFilteredSpec<'_>,
        prefilter_budget: NonZeroU32,
    ) -> anyhow::Result<FilteredMemberSlabOutcome> {
        let initial_mode = if spec.reconciled.has_joint_3di {
            ColabFoldFilterMode::NoFilter
        } else {
            ColabFoldFilterMode::Filtered
        };
        let filtered_raw = project_cross_cluster_a3m_slab_with_mode(
            self,
            spec.ctx,
            &spec.reconciled.hits,
            CrossClusterProjectSpec {
                max_total_rows: prefilter_budget,
                subsampling: MsaSubsamplingMode::TopIdentity,
                clone_prune_ceiling: spec.opts.clone_prune_ceiling,
                header_format: spec.opts.header_format,
                filter_mode: initial_mode,
                disable_1d_pssm_realign: spec.reconciled.has_joint_3di,
            },
        )?;
        let mut filtered = self.filter_cross_cluster_pass_slab(
            &filtered_raw,
            spec.ctx.query_residues,
            spec.query_filter,
            spec.cov_reverify,
            spec.opts.sdp_constraints,
        )?;
        // Fallback to `NoFilter` only when the `Filtered` pass yielded 0 passing rows and joint
        // 3Di framing was not already run unfiltered (e.g., fragment-only handles with explicit
        // `min_query_cov < 50` or `WHERE cov` on fragments).
        if filtered.member_slab.is_empty() && !spec.reconciled.has_joint_3di {
            let nofilter_raw = project_cross_cluster_a3m_slab_with_mode(
                self,
                spec.ctx,
                &spec.reconciled.hits,
                CrossClusterProjectSpec {
                    max_total_rows: prefilter_budget,
                    subsampling: MsaSubsamplingMode::TopIdentity,
                    clone_prune_ceiling: ClonePruneCeiling::Disabled,
                    header_format: spec.opts.header_format,
                    filter_mode: ColabFoldFilterMode::NoFilter,
                    disable_1d_pssm_realign: false,
                },
            )?;
            let fallback = self.filter_cross_cluster_pass_slab(
                &nofilter_raw,
                spec.ctx.query_residues,
                spec.query_filter,
                spec.cov_reverify,
                spec.opts.sdp_constraints,
            )?;
            if !fallback.member_slab.is_empty()
                || fallback.query_filter_dropped_count > filtered.query_filter_dropped_count
                || fallback.sdp_dropped_count > filtered.sdp_dropped_count
            {
                filtered = fallback;
            }
        }
        Ok(filtered)
    }

    fn materialize_cross_cluster_msa_query_filtered(
        &self,
        spec: CrossClusterQueryFilteredSpec<'_>,
        mut out_chunk: crate::reader::A3mChunkSlab,
    ) -> anyhow::Result<CrossClusterMsaOutcome> {
        let q_len = spec.ctx.query_residues.len();
        let max_total_inclusive = spec.opts.max_sequences.get() as usize;
        let max_member_rows = max_total_inclusive.saturating_sub(1);
        let prefilter_rows = if spec.cov_reverify.is_active() {
            // Bound multi-million-row handles strictly <= MAX_COLABFOLD_MSA_ROWS without
            // shrinking caller requests in 4,097..=MAX_COLABFOLD_MSA_ROWS (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
            max_member_rows
                .min(MAX_COLABFOLD_MSA_ROWS as usize)
                .max(max_member_rows.saturating_mul(2).min(4_096))
                .max(1)
        } else {
            bounded_query_prefilter_pool(max_member_rows)
        };
        let prefilter_budget = NonZeroU32::new(u32::try_from(prefilter_rows).unwrap_or(u32::MAX))
            .unwrap_or(NonZeroU32::MIN);

        let filtered = self.project_and_filter_cross_cluster_members(&spec, prefilter_budget)?;
        let CrossClusterQueryFilteredSpec {
            ctx,
            opts,
            reconciled,
            candidate_seq_count,
            ..
        } = spec;

        if !opts.sdp_constraints.is_empty()
            && !filtered.sdp_matched_any
            && filtered.sdp_dropped_count > 0
        {
            anyhow::bail!(
                "Zero surviving sequences passed query-frame SDP rules ({} dropped)",
                filtered.sdp_dropped_count
            );
        }

        let member_subsampling =
            clamp_subsampling_for_member_slab(opts.subsampling, max_member_rows.max(1));
        let subsampled_members = if filtered.member_slab.is_empty() {
            filtered.member_slab
        } else {
            crate::reader::subsample_exported_a3m_slab(filtered.member_slab, member_subsampling)
        };
        for (span, hdr, seq) in subsampled_members.iter_rows() {
            if out_chunk.rows.len() >= max_total_inclusive {
                break;
            }
            out_chunk.push_row_slices(span.seq_id, hdr.as_bytes(), seq)?;
        }

        Ok(CrossClusterMsaOutcome {
            slab: ExportedA3mSlab::from_single_chunk(out_chunk),
            query_len: q_len,
            alignment_basis: ctx.tree_alignment_basis(),
            anchor_cluster_id: ctx.anchor_cluster_id.map(ClusterId::get),
            anchor_origin: ctx.anchor_origin,
            cluster_count: reconciled.cluster_count,
            clusters_evaluated: reconciled.clusters_evaluated,
            candidate_seq_count,
            sdp_dropped_count: filtered.sdp_dropped_count,
            query_filter_dropped_count: filtered.query_filter_dropped_count,
            cluster_alignments: reconciled.cluster_alignments,
            abstained_clusters: reconciled.abstained_clusters,
        })
    }

    /// Exports a single-cluster query-projected `.a3m` MSA with active query-frame filtering
    /// (`min_query_pct_id` / `min_query_cov`), expanding the pre-filter candidate pool even under
    /// `TopIdentity`, filtering prior to member-only subsampling, and preserving row 0 `>query`
    /// (`INV-MSA-QUERY-FILTER-ZERO-OVERHEAD-3`).
    pub fn materialize_single_cluster_query_filtered_msa(
        &self,
        req: &SingleClusterQueryMsaRequest<'_>,
    ) -> anyhow::Result<(ExportedA3mSlab, u32)> {
        materialize_single_cluster_query_filtered_msa_with_reader(self.reader(), req)
    }

    /// Convenience helper for stateless CLI/REST cross-cluster workflows: searches homologous
    /// clusters using [`HomologSearchParams::msa_parity_default`] scoped to `filter` and returns
    /// `(residues, matched_hits, candidate_bitmap)`.
    pub fn resolve_cross_cluster_search_context(
        &self,
        query_seq: &str,
        filter: &crate::service::MetadataFilterSpec,
    ) -> anyhow::Result<(Vec<Residue>, Vec<TransitiveClusterHit>, RoaringBitmap)> {
        let residues: Vec<Residue> = query_seq
            .bytes()
            .filter(|b| !b.is_ascii_whitespace() && *b != b'-')
            .map(|b| {
                Residue::from_ascii(b)
                    .ok_or_else(|| anyhow::anyhow!("Invalid amino acid character '{}'", b as char))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        anyhow::ensure!(!residues.is_empty(), "Query sequence cannot be empty");
        let params = HomologSearchParams::msa_parity_default();
        let limit =
            NonZeroU32::new(u32::try_from(MAX_CROSS_CLUSTER_RECONCILED_CLUSTERS).unwrap_or(256))
                .unwrap_or(NonZeroU32::MIN);
        let (res, hits) = self.search_homologs_with_provenance(
            query_seq,
            &params,
            filter,
            limit,
            MAX_CROSS_CLUSTER_RECONCILED_CLUSTERS,
        )?;
        Ok((residues, hits, res.matched_bitmap))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::AsrSubstitutionModel;
    use crate::service::MetadataFilterSpec;
    use pvault_core::types::{CentroidCol0, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    const E59_TEST_QUERY: &str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";

    fn build_cross_cluster_test_service()
    -> anyhow::Result<(tempfile::TempDir, VaultService<LocalMmapStorage>)> {
        let tmp = tempfile::tempdir()?;
        let sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n",
                "#=GF ID FamA\n",
                "#=GF AC PF90001.1\n",
                "CL0_CENT/1-60 {q0}\n",
                "CL0_M1/1-60   {q0_close}\n",
                "CL0_M2/1-60   {q0_sdp_fail}\n",
                "//\n",
                "# STOCKHOLM 1.0\n",
                "#=GF ID FamB\n",
                "#=GF AC PF90002.1\n",
                "CL1_CENT/1-60 {q1}\n",
                "CL1_M1/1-60   {q1_m1}\n",
                "//\n",
                "# STOCKHOLM 1.0\n",
                "#=GF ID FamC\n",
                "#=GF AC PF90003.1\n",
                "CL2_CENT/1-60 {q2}\n",
                "//\n"
            ),
            q0 = E59_TEST_QUERY,
            q0_close = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVR",
            q0_sdp_fail = "MRTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
            q1 = "MKTAYIAKQRQISFVKSHFSKQLEERLGLIEVQAPILSKVGDGTQDNLSGAEKAVQVKIK",
            q1_m1 = "MKTAYIAKQRQISFVKSHFSKQLEERLGLIEVQAPILSKVGDGTQDNLSGAEKAVQVKIR",
            q2 = "MKTAYIAKQRQISFIKSHFSRQLEERLGLIEVQAPILSRVGDGTQENLSGAEKAVQVKVK",
        );
        let path = tmp.path().join("cross_cluster.pvault");
        let mut w = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
        w.finish(&path)?;
        let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&path)?)?);
        Ok((tmp, VaultService::new(reader)))
    }

    #[test]
    fn test_e59_cross_cluster_inspect_sdp_reconciliation_and_pinned_leaf_guard()
    -> anyhow::Result<()> {
        let (_tmp, svc) = build_cross_cluster_test_service()?;
        let (residues, all_hits, cand_bm) = svc
            .resolve_cross_cluster_search_context(E59_TEST_QUERY, &MetadataFilterSpec::default())?;
        assert!(all_hits.len() >= 2);
        // Deliberately drop cluster 2 from cached provenance to prove on-demand reconciliation.
        let partial_hits: Vec<TransitiveClusterHit> = all_hits
            .iter()
            .filter(|h| h.cluster_id.get() != 2)
            .cloned()
            .collect();

        let sdp_k2 = [ColumnConstraint::ResidueIn {
            col: CentroidCol0::new(1).expect("col1"),
            allowed_mask: 1u32 << Residue::K.as_u8(),
        }];
        let cl0_m2_sid = svc
            .reader()
            .metadata()
            .lookup_accession("CL0_M2/1-60")
            .expect("CL0_M2/1-60 seq_id");
        let cl2_cent_sid = svc
            .reader()
            .metadata()
            .lookup_accession("CL2_CENT/1-60")
            .expect("CL2_CENT/1-60 seq_id");

        let ctx = CrossClusterQueryContext::provenance_query(
            &residues,
            "MY_QUERY_ACC",
            &partial_hits,
            Some(&cand_bm),
            None,
        );
        let out = svc.inspect_cross_cluster_query(
            &ctx,
            &CrossClusterInspectOptions {
                algorithm: TreeAlgorithm::NeighborJoining,
                metric: EvolutionaryDistanceMetric::LgGamma4Ml,
                max_leaves: TreeLeafLimit::new_clamped(32),
                min_col_occupancy: ColumnOccupancyThreshold::default(),
                top_k_cols: 8,
                sdp_constraints: &sdp_k2,
                slice_subclade: true,
                node_id: None,
                asr_model: Some(AsrSubstitutionModel::LgEmpirical),
                ..CrossClusterInspectOptions::default()
            },
        )?;
        assert_eq!(
            out.dto.alignment_basis,
            Some(TreeAlignmentBasis::QueryAnchoredCrossClusterA3m)
        );
        assert_eq!(
            out.dto.conserved_columns_frame_accession.as_deref(),
            Some("MY_QUERY_ACC")
        );
        assert!(out.dto.saturated_pair_fraction.is_some());
        assert_eq!(out.tree.metric, EvolutionaryDistanceMetric::LgGamma4Ml);
        let clade_bm = out.clade_bitmap.as_ref().expect("clade bitmap");
        assert!(!clade_bm.contains(cl0_m2_sid.get()));
        assert!(clade_bm.contains(cl2_cent_sid.get()));
        let pinned_leaf_id = out
            .tree
            .nodes
            .iter()
            .find_map(|n| match &n.kind {
                TreeNodeKind::Leaf(m) if m.is_pinned_construct => Some(n.node_id),
                _ => None,
            })
            .expect("pinned query leaf");
        assert!(out.tree.nodes.iter().any(|n| matches!(
            &n.kind,
            TreeNodeKind::Leaf(m) if !m.is_pinned_construct && m.query_pct_id.is_some()
        )));

        let pinned_err = svc
            .inspect_cross_cluster_query(
                &ctx,
                &CrossClusterInspectOptions {
                    algorithm: TreeAlgorithm::NeighborJoining,
                    metric: EvolutionaryDistanceMetric::LgGamma4Ml,
                    max_leaves: TreeLeafLimit::new_clamped(32),
                    min_col_occupancy: ColumnOccupancyThreshold::default(),
                    top_k_cols: 8,
                    sdp_constraints: &sdp_k2,
                    slice_subclade: true,
                    node_id: Some(pinned_leaf_id),
                    asr_model: None,
                    ..CrossClusterInspectOptions::default()
                },
            )
            .expect_err("slicing pinned synthetic query leaf must fail closed");
        assert!(pinned_err.to_string().contains("pinned query anchor leaf"));
        Ok(())
    }

    #[test]
    fn test_e59_cross_cluster_materialize_msa_max_id_preserves_close_orthologs()
    -> anyhow::Result<()> {
        let (_tmp, svc) = build_cross_cluster_test_service()?;
        let (residues, all_hits, cand_bm) = svc
            .resolve_cross_cluster_search_context(E59_TEST_QUERY, &MetadataFilterSpec::default())?;
        let sdp_k2 = [ColumnConstraint::ResidueIn {
            col: CentroidCol0::new(1).expect("col1"),
            allowed_mask: 1u32 << Residue::K.as_u8(),
        }];
        let ctx = CrossClusterQueryContext::provenance_query(
            &residues,
            "MY_QUERY_ACC",
            &all_hits,
            Some(&cand_bm),
            None,
        );
        let msa_100 = svc.materialize_cross_cluster_msa(
            &ctx,
            &CrossClusterMsaOptions {
                max_sequences: NonZeroU32::new(64).expect("64"),
                subsampling: MsaSubsamplingMode::TopIdentity,
                clone_prune_ceiling: ClonePruneCeiling::Disabled,
                header_format: MsaHeaderFormat::AccessionOnly,
                sdp_constraints: &sdp_k2,
                min_query_pct_id: None,
                min_query_cov: None,
            },
        )?;
        let msa_90 = svc.materialize_cross_cluster_msa(
            &ctx,
            &CrossClusterMsaOptions {
                max_sequences: NonZeroU32::new(64).expect("64"),
                subsampling: MsaSubsamplingMode::MaxDiversityHhfilter {
                    max_seq_identity: Percentage::clamped(90),
                    target_depth: NonZeroU16::new(64).expect("64"),
                },
                clone_prune_ceiling: ClonePruneCeiling::Default90Within95Bucket,
                header_format: MsaHeaderFormat::AccessionOnly,
                sdp_constraints: &sdp_k2,
                min_query_pct_id: None,
                min_query_cov: None,
            },
        )?;
        assert!(msa_100.slab.len() > msa_90.slab.len());
        Ok(())
    }

    #[test]
    fn test_e59_non_decoded_assignment_uses_centroid_frame_and_skips_when_not_slicing()
    -> anyhow::Result<()> {
        let (_tmp, svc) = build_cross_cluster_test_service()?;
        let (_, _, cand_bm) = svc
            .resolve_cross_cluster_search_context(E59_TEST_QUERY, &MetadataFilterSpec::default())?;

        // Construct a synthetic 2-leaf pool from Cluster 0 where:
        // - Leaf 0 (CL0_CENT, seq_id=0): high query_pct_id=99, LOW pct_id_to_centroid=40
        // - Leaf 1 (CL0_M1,   seq_id=1): low  query_pct_id=30, HIGH pct_id_to_centroid=98
        // Non-decoded Cluster 0 member CL0_M2 (seq_id=2) has real pct_id_to_centroid ~98 in vault:
        // under CentroidFrame matching it MUST land in Leaf 1 (NOT Leaf 0 despite Leaf 0's query_pct_id=99)!
        let pool = ProjectedMemberPool {
            rows: vec![
                DecodedQueryRow {
                    seq_id: SeqId::new(0).expect("s0"),
                    cluster_id: ClusterId::ZERO,
                    tax_id: None,
                    query_pct_id: 99,
                    cov_to_query: 100,
                    pct_id_to_centroid: 40,
                    cov_to_centroid: 100,
                    seq_len: 60,
                    is_centroid: true,
                    row_offset: 0,
                },
                DecodedQueryRow {
                    seq_id: SeqId::new(1).expect("s1"),
                    cluster_id: ClusterId::ZERO,
                    tax_id: None,
                    query_pct_id: 30,
                    cov_to_query: 100,
                    pct_id_to_centroid: 98,
                    cov_to_centroid: 100,
                    seq_len: 60,
                    is_centroid: false,
                    row_offset: 1,
                },
            ],
            flat_matrix: vec![0u8; 120],
            sdp_dropped_count: 0,
        };
        let rep_indices = [0usize, 1usize];

        // 1. When materialize_non_decoded = true (slice_subclade = true):
        //    CL0_M2 (seq_id=2) is materialized into Leaf 1 (closest pct_id_to_centroid=98).
        let (part_slice, total_slice) = build_cross_cluster_leaf_partition(
            &svc,
            &pool,
            &rep_indices,
            Some(&cand_bm),
            false,
            true,
        );
        assert_eq!(total_slice, 3);
        let leaf0_sids = &part_slice.init_seq_ids
            [part_slice.init_offsets[0] as usize..part_slice.init_offsets[1] as usize];
        let leaf1_sids = &part_slice.init_seq_ids
            [part_slice.init_offsets[1] as usize..part_slice.init_offsets[2] as usize];
        assert_eq!(leaf0_sids, &[0]);
        assert_eq!(leaf1_sids, &[1, 2]);

        // 2. When materialize_non_decoded = false (slice_subclade = false):
        //    total_represented is still exact (3), while init_seq_ids holds ONLY decoded rows (2).
        let (part_noslice, total_noslice) = build_cross_cluster_leaf_partition(
            &svc,
            &pool,
            &rep_indices,
            Some(&cand_bm),
            false,
            false,
        );
        assert_eq!(total_noslice, 3);
        assert_eq!(part_noslice.init_seq_ids.len(), 2);
        Ok(())
    }

    #[test]
    fn test_cross_cluster_msa_max_sequences_includes_query_anchor() -> anyhow::Result<()> {
        let (_tmp, svc) = build_cross_cluster_test_service()?;
        let (residues, all_hits, cand_bm) = svc
            .resolve_cross_cluster_search_context(E59_TEST_QUERY, &MetadataFilterSpec::default())?;
        let ctx = CrossClusterQueryContext::provenance_query(
            &residues,
            "ANCHOR_Q",
            &all_hits,
            Some(&cand_bm),
            None,
        );
        for cap in [1u32, 2u32, 3u32] {
            let msa = svc.materialize_cross_cluster_msa(
                &ctx,
                &CrossClusterMsaOptions {
                    max_sequences: NonZeroU32::new(cap).expect("cap"),
                    subsampling: MsaSubsamplingMode::TopIdentity,
                    clone_prune_ceiling: ClonePruneCeiling::Disabled,
                    header_format: MsaHeaderFormat::AccessionOnly,
                    sdp_constraints: &[],
                    min_query_pct_id: None,
                    min_query_cov: None,
                },
            )?;
            assert!(
                msa.slab.len() <= cap as usize,
                "max_sequences={cap} must include >query anchor; got {} rows",
                msa.slab.len()
            );
            assert!(!msa.slab.is_empty());
        }
        Ok(())
    }

    struct QueryFrameTestFixture {
        _tmp: tempfile::TempDir,
        svc: VaultService<LocalMmapStorage>,
        residues: Vec<Residue>,
        hits: Vec<TransitiveClusterHit>,
        pct90_bm: RoaringBitmap,
    }

    fn build_query_frame_filter_test_fixture() -> anyhow::Result<QueryFrameTestFixture> {
        let tmp = tempfile::tempdir()?;
        let q = E59_TEST_QUERY;
        let ortho_98 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVR";
        let ortho_95 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVAAA";
        let frag_50 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLI------------------------------";
        let para_cent = "MKTAYIAKQRQISFVKSHFSAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
        let para_mem = "MKTAYIAKQRQISFVKSHFSAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAG";
        let sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n",
                "#=GF ID OrthoFam\n",
                "#=GF AC PF91001.1\n",
                "ORTHO_98/1-60 {ortho_98}\n",
                "ORTHO_95/1-60 {ortho_95}\n",
                "FRAG_50/1-30  {frag_50}\n",
                "//\n",
                "# STOCKHOLM 1.0\n",
                "#=GF ID ParalogFam\n",
                "#=GF AC PF91002.1\n",
                "PARA_CENT/1-60 {para_cent}\n",
                "PARA_MEM/1-60  {para_mem}\n",
                "//\n",
            ),
            ortho_98 = ortho_98,
            ortho_95 = ortho_95,
            frag_50 = frag_50,
            para_cent = para_cent,
            para_mem = para_mem,
        );
        let path = tmp.path().join("query_frame_filter.pvault");
        let mut w = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
        w.finish(&path)?;
        let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&path)?)?);
        let svc = VaultService::new(reader);

        let residues: Vec<Residue> = q.bytes().filter_map(Residue::from_ascii).collect();
        let mut align_scratch = AlignerScratch::default();
        let hit0 = build_on_demand_cluster_hit(
            &svc,
            &residues,
            ClusterId::new(0).expect("c0"),
            &mut align_scratch,
        )
        .expect("hit0");
        let hit1 = build_on_demand_cluster_hit(
            &svc,
            &residues,
            ClusterId::new(1).expect("c1"),
            &mut align_scratch,
        )
        .expect("hit1");
        let pct90_bm = svc
            .resolve_candidate_bitmap(&MetadataFilterSpec::parse_where(Some("pct_id >= 90"))?)?
            .expect("pct_id >= 90 bitmap");
        Ok(QueryFrameTestFixture {
            _tmp: tmp,
            svc,
            residues,
            hits: vec![hit0, hit1],
            pct90_bm,
        })
    }

    #[test]
    fn test_query_frame_filter_default_bit_identical_and_paralog_filter() -> anyhow::Result<()> {
        let fx = build_query_frame_filter_test_fixture()?;
        let ctx = CrossClusterQueryContext::provenance_query(
            &fx.residues,
            "KRAS_QUERY",
            &fx.hits,
            Some(&fx.pct90_bm),
            None,
        );
        let default_sub = MsaSubsamplingMode::MaxDiversityHhfilter {
            max_seq_identity: Percentage::clamped(90),
            target_depth: NonZeroU16::new(32).expect("32"),
        };
        let default_opts = CrossClusterMsaOptions {
            max_sequences: NonZeroU32::new(32).expect("32"),
            subsampling: default_sub,
            clone_prune_ceiling: ClonePruneCeiling::Default90Within95Bucket,
            header_format: MsaHeaderFormat::AccessionOnly,
            sdp_constraints: &[],
            min_query_pct_id: None,
            min_query_cov: None,
        };
        let default_a = fx.svc.materialize_cross_cluster_msa(&ctx, &default_opts)?;
        let default_b = fx.svc.materialize_cross_cluster_msa(&ctx, &default_opts)?;
        assert_eq!(default_a.query_filter_dropped_count, 0);
        let bytes_a = crate::reader::format_exported_a3m_slab_bytes(&default_a.slab, None);
        assert_eq!(
            bytes_a,
            crate::reader::format_exported_a3m_slab_bytes(&default_b.slab, None)
        );
        let default_text = String::from_utf8(bytes_a)?;
        assert!(default_text.contains("PARA_CENT") || default_text.contains("PARA_MEM"));

        let filtered_50 = fx.svc.materialize_cross_cluster_msa(
            &ctx,
            &CrossClusterMsaOptions {
                max_sequences: NonZeroU32::new(32).expect("32"),
                subsampling: MsaSubsamplingMode::TopIdentity,
                clone_prune_ceiling: ClonePruneCeiling::Disabled,
                header_format: MsaHeaderFormat::AccessionOnly,
                sdp_constraints: &[],
                min_query_pct_id: Some(50),
                min_query_cov: None,
            },
        )?;
        let f50_text = String::from_utf8(crate::reader::format_exported_a3m_slab_bytes(
            &filtered_50.slab,
            None,
        ))?;
        assert!(f50_text.starts_with(">KRAS_QUERY\n"));
        assert!(f50_text.contains("ORTHO_98"));
        assert!(!f50_text.contains("PARA_CENT"));
        assert!(!f50_text.contains("PARA_MEM"));
        assert!(filtered_50.query_filter_dropped_count >= 2);
        Ok(())
    }

    #[test]
    fn test_query_frame_filter_max_id_boundary_cov_single_cluster_and_ast() -> anyhow::Result<()> {
        let fx = build_query_frame_filter_test_fixture()?;
        let ctx = CrossClusterQueryContext::provenance_query(
            &fx.residues,
            "KRAS_QUERY",
            &fx.hits,
            Some(&fx.pct90_bm),
            None,
        );
        let hh90 = MsaSubsamplingMode::MaxDiversityHhfilter {
            max_seq_identity: Percentage::clamped(90),
            target_depth: NonZeroU16::new(32).expect("32"),
        };
        let high_id = fx.svc.materialize_cross_cluster_msa(
            &ctx,
            &CrossClusterMsaOptions {
                max_sequences: NonZeroU32::new(32).expect("32"),
                subsampling: hh90,
                clone_prune_ceiling: ClonePruneCeiling::Default90Within95Bucket,
                header_format: MsaHeaderFormat::AccessionOnly,
                sdp_constraints: &[],
                min_query_pct_id: Some(95),
                min_query_cov: None,
            },
        )?;
        assert!(
            high_id.slab.len() >= 2,
            "min_query_pct_id=95 with max_id=90 must retain >=1 biological homolog alongside >query"
        );

        let cov_80 = fx.svc.materialize_cross_cluster_msa(
            &ctx,
            &CrossClusterMsaOptions {
                max_sequences: NonZeroU32::new(32).expect("32"),
                subsampling: MsaSubsamplingMode::TopIdentity,
                clone_prune_ceiling: ClonePruneCeiling::Disabled,
                header_format: MsaHeaderFormat::AccessionOnly,
                sdp_constraints: &[],
                min_query_pct_id: Some(50),
                min_query_cov: Some(80),
            },
        )?;
        let cov80_text = String::from_utf8(crate::reader::format_exported_a3m_slab_bytes(
            &cov_80.slab,
            None,
        ))?;
        assert!(cov80_text.contains("ORTHO_98"));
        assert!(!cov80_text.contains("FRAG_50"));

        assert!(
            fx.svc
                .materialize_cross_cluster_msa(
                    &ctx,
                    &CrossClusterMsaOptions {
                        max_sequences: NonZeroU32::new(32).expect("32"),
                        subsampling: MsaSubsamplingMode::TopIdentity,
                        clone_prune_ceiling: ClonePruneCeiling::Disabled,
                        header_format: MsaHeaderFormat::AccessionOnly,
                        sdp_constraints: &[],
                        min_query_pct_id: Some(101),
                        min_query_cov: None,
                    },
                )
                .is_err()
        );

        let (single_slab, single_dropped) = fx.svc.materialize_single_cluster_query_filtered_msa(
            &SingleClusterQueryMsaRequest {
                cluster_id: ClusterId::new(0).expect("c0"),
                query_residues: &fx.residues,
                filter: ClusterFacetFilter::default(),
                sdp_constraints: &[],
                max_rows: NonZeroU32::new(2),
                header_format: MsaHeaderFormat::AccessionOnly,
                subsampling: MsaSubsamplingMode::TopIdentity,
                query_filter: QueryFrameMsaFilter::try_from_raw(Some(95), Some(80))?,
            },
        )?;
        assert_eq!(single_slab.len(), 2);
        assert!(single_dropped >= 1);

        assert!(
            crate::dsl::FilterExpr::parse("pct_id >= 40 AND tax_id = 9606")?
                .references_centroid_similarity()
        );
        assert!(crate::dsl::FilterExpr::parse("cov >= 70")?.references_centroid_similarity());
        assert!(
            crate::dsl::FilterExpr::parse("ABS(pct_id - 50) <= 10")?
                .references_centroid_similarity()
        );
        assert!(!crate::dsl::FilterExpr::parse("tax_id = 9606")?.references_centroid_similarity());
        assert!(
            !crate::dsl::FilterExpr::parse("description CONTAINS 'pct_id'")?
                .references_centroid_similarity()
        );
        Ok(())
    }

    #[test]
    fn test_query_frame_filter_large_and_unbounded_limits_never_panic() -> anyhow::Result<()> {
        let fx = build_query_frame_filter_test_fixture()?;
        let ctx = CrossClusterQueryContext::provenance_query(
            &fx.residues,
            "KRAS_QUERY",
            &fx.hits,
            Some(&fx.pct90_bm),
            None,
        );
        let qf = QueryFrameMsaFilter::try_from_raw(Some(50), Some(70))?;

        // 1. Single-cluster CLI default (`max_rows: None` -> `usize::MAX`) and REST default (`5_000`).
        for max_rows in [None, NonZeroU32::new(5_000)] {
            let (slab, dropped) = fx.svc.materialize_single_cluster_query_filtered_msa(
                &SingleClusterQueryMsaRequest {
                    cluster_id: ClusterId::new(0).expect("c0"),
                    query_residues: &fx.residues,
                    filter: ClusterFacetFilter::default(),
                    sdp_constraints: &[],
                    max_rows,
                    header_format: MsaHeaderFormat::AccessionOnly,
                    subsampling: MsaSubsamplingMode::TopIdentity,
                    query_filter: qf,
                },
            )?;
            assert!(slab.len() >= 2);
            assert!(dropped >= 1);
        }

        // 2. Cross-cluster MCP/SDK/CLI with `max_sequences >= 2_050` (`4_096`).
        let large_cc = fx.svc.materialize_cross_cluster_msa(
            &ctx,
            &CrossClusterMsaOptions {
                max_sequences: NonZeroU32::new(4_096).expect("4096"),
                subsampling: MsaSubsamplingMode::TopIdentity,
                clone_prune_ceiling: ClonePruneCeiling::Disabled,
                header_format: MsaHeaderFormat::AccessionOnly,
                sdp_constraints: &[],
                min_query_pct_id: Some(50),
                min_query_cov: Some(70),
            },
        )?;
        assert!(large_cc.slab.len() >= 2);
        assert!(large_cc.query_filter_dropped_count >= 2);

        // 3. Out-of-bounds ClusterId with `max_rows = Some(1)` (`max_member_rows == 0`) must still
        // fail closed instead of silently returning a fabricated `>query` A3M.
        let oob_err = fx
            .svc
            .materialize_single_cluster_query_filtered_msa(&SingleClusterQueryMsaRequest {
                cluster_id: ClusterId::new(999_999).expect("oob"),
                query_residues: &fx.residues,
                filter: ClusterFacetFilter::default(),
                sdp_constraints: &[],
                max_rows: NonZeroU32::new(1),
                header_format: MsaHeaderFormat::AccessionOnly,
                subsampling: MsaSubsamplingMode::TopIdentity,
                query_filter: qf,
            })
            .expect_err("out-of-bounds cluster_id must fail closed even at max_rows=1");
        assert!(oob_err.to_string().contains("out of bounds"));
        Ok(())
    }

    #[test]
    fn test_cross_cluster_zero_reingest_cov_reverify_and_nofilter_recovery() -> anyhow::Result<()> {
        use crate::dsl::FilterExpr;
        use crate::reader::search::VaultSearchExt;
        use pvault_core::types::{Residue, TopologyMode};
        use pvault_ingest::build_cluster_from_a3m_bytes;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::writer::VaultWriter;
        use roaring::RoaringBitmap;

        let cent_str = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL"; // 50 aa
        let cent: Vec<Residue> = cent_str.bytes().filter_map(Residue::from_ascii).collect();
        let x_str = format!("{}{}", &cent_str[..30], "X".repeat(20)); // 60% canonical cov
        let clean_str = format!("{}V{}", &cent_str[..10], &cent_str[11..]);
        let a3m = format!(
            ">CENT_CC OX=9606\n{cent_str}\n\
             >G0KUT3_CC OX=9606\n{x_str}\n\
             >CLEAN_CC OX=9606\n{clean_str}\n"
        );
        let mut cl = build_cluster_from_a3m_bytes(a3m.as_bytes(), "CC_LEGACY")?.expect("cluster");
        // Simulate pre-fix `.pvault` where X inflated stored cov to 94%!
        assert_eq!(cl.members[1].cov_to_centroid, 60);
        cl.members[1].cov_to_centroid = 94;

        let dir = tempfile::tempdir()?;
        let vp = dir.path().join("cc_legacy_cov.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        writer.add_cluster(cl)?;
        writer.finish(&vp)?;

        let reader = std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&vp)?)?);
        let svc = VaultService::new(reader);
        let hits = svc.reader().search_homologous_clusters(&cent, 30, None);
        let mut bm = RoaringBitmap::new();
        for sid in 0..3u32 {
            bm.insert(sid);
        }
        let ctx = CrossClusterQueryContext::provenance_query(&cent, "Q_CC", &hits, Some(&bm), None);
        let where_cov = FilterExpr::parse("cov >= 80")?;
        let res = svc.materialize_cross_cluster_msa_with_cov_reverify(
            &ctx,
            &CrossClusterMsaOptions {
                max_sequences: NonZeroU32::new(16).expect("16"),
                subsampling: MsaSubsamplingMode::TopIdentity,
                clone_prune_ceiling: ClonePruneCeiling::Disabled,
                header_format: MsaHeaderFormat::AccessionOnly,
                sdp_constraints: &[],
                min_query_pct_id: None,
                min_query_cov: None,
            },
            Some(&where_cov),
        )?;
        let hdrs: Vec<&str> = res.slab.iter_rows().map(|(_, h, _)| h).collect();
        assert!(
            !hdrs.contains(&"G0KUT3_CC"),
            "Cross-cluster cov reverify must reject legacy X-inflated G0KUT3_CC: {hdrs:?}"
        );
        assert!(
            hdrs.contains(&"CLEAN_CC"),
            "Clean full-coverage member must survive cross-cluster cov reverify: {hdrs:?}"
        );
        assert!(res.query_filter_dropped_count >= 1);
        Ok(())
    }
}
