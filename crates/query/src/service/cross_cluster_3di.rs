//! 3Di-Anchored Multi-Cluster Reconciliation, Best-Member `.p3djoin` Resolution & Twilight-Zone
//! Fold Gating (`pvault_query::service::cross_cluster_3di`, `E64`,
//! `INV-E64-BEST-MEMBER-P3DJOIN-2`, `INV-E64-TWILIGHT-3DI-FOLD-GATE-3`,
//! `INV-E64-UNION-AUTO-ANCHOR-4`).

use crate::p3d_join::P3dJoinEntry;
use crate::reader::search::TransitiveClusterHit;
use crate::service::VaultService;
use crate::service::cross_cluster::{
    CrossClusterQueryContext, MAX_CROSS_CLUSTER_RECONCILED_CLUSTERS, build_on_demand_cluster_hit,
};
use crate::service::dto::{
    CrossClusterAbstainedClusterDto, CrossClusterAbstentionReason,
    CrossClusterAbstentionSummaryDto, CrossClusterAlignmentMethod, CrossClusterAnchorOrigin,
    CrossClusterClusterAlignmentDto,
};
use pvault_3d::metrics::compute_kabsch_tm_score_normalized;
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::search::{
    AlignerScratch, CompositionBiasMode, JointQueryCompBias, JointScoringWeights,
    OwnedJointQueryCompBias, align_joint_1d_3di_with_scores_and_bias_into_scratch,
    build_sequence_delta_from_aligned_pairs,
};
use pvault_core::types::{
    CentroidColSpan1, ClusterId, ConstructSpan1, DeltaOp, P3dChainId, Residue, SeqHash64, SeqId,
    SequenceDelta, State3Di,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{CrossTableJoinKey, ResolvedP3dChain};
use roaring::RoaringBitmap;
use std::collections::HashMap;
use std::num::NonZeroU16;

/// Minimum aligned 1D sequence identity (`%`) for admitting a secondary cluster without `.p3d`
/// structural verification (`INV-E64-TWILIGHT-3DI-FOLD-GATE-3`).
pub const TWILIGHT_ZONE_MIN_1D_PCT_ID: u8 = 30;

/// Minimum Zhang & Skolnick (2004/2005) / Xu & Zhang (2010) Kabsch `TM-score` (normalized by
/// `min(L_anchor, L_secondary)`) required to admit a twilight-zone (`< 30%` ID) cluster via
/// joint `1D+3Di` alignment (`INV-E64-TWILIGHT-3DI-FOLD-GATE-3`).
pub const CROSS_CLUSTER_MIN_3DI_TM_SCORE: f32 = 0.50;

/// Minimum aligned core coverage (`%` of `min(L_anchor, L_secondary)`) required for both the
/// twilight-zone `Joint1d3di` fold gate and the `>= 30%`-ID `Sequence1dGotoh` gate
/// (`INV-E64-TWILIGHT-3DI-FOLD-GATE-3`).
pub const CROSS_CLUSTER_MIN_CORE_COV_PCT: u8 = 50;

/// Maximum 3D-linked members inspected per cluster when selecting the highest-priority `.p3djoin`
/// structural representative (`INV-E64-BEST-MEMBER-P3DJOIN-2`).
pub const MAX_CLUSTER_3D_REP_CANDIDATES: usize = 64;

/// Minimum aligned pairs required for non-degenerate Kabsch superposition and 1D admission.
const MIN_ALIGNED_CORE_PAIRS: usize = 4;

/// Borrowed 3D anchor coordinates (`State3Di-v2` + finite `Cα` per anchor column) passed into
/// [`CrossClusterQueryContext`] (`INV-E64-TWILIGHT-3DI-FOLD-GATE-3`).
#[derive(Copy, Clone, Debug)]
pub struct CrossClusterAnchor3d<'a> {
    pub states_3di: &'a [State3Di],
    pub ca_coords: &'a [Option<[f32; 3]>],
}

/// Owned 3D structural representative projected onto a cluster's 0-based centroid columns
/// (`0..centroid_len`, `INV-E64-BEST-MEMBER-P3DJOIN-2`).
#[derive(Clone, Debug)]
pub struct OwnedCluster3dRep {
    pub states_3di: Vec<State3Di>,
    pub ca_coords: Vec<Option<[f32; 3]>>,
}

impl OwnedCluster3dRep {
    #[inline]
    #[must_use]
    pub fn as_anchor_3d(&self) -> CrossClusterAnchor3d<'_> {
        CrossClusterAnchor3d {
            states_3di: &self.states_3di,
            ca_coords: &self.ca_coords,
        }
    }
}

/// Cohesive request for resolving a deterministic union-handle anchor cluster frame
/// (`INV-E64-UNION-AUTO-ANCHOR-4`).
#[derive(Copy, Clone, Debug)]
pub struct CrossClusterUnionAnchorSpec<'a> {
    pub candidate_seqs: &'a RoaringBitmap,
    pub explicit_anchor: Option<ClusterId>,
}

/// Resolved anchor cluster frame for provenance-free multi-cluster union handles and explicit
/// `--anchor` / `anchor_cluster` workflows (`INV-E64-UNION-AUTO-ANCHOR-4`).
#[derive(Clone, Debug)]
pub struct ResolvedUnionAnchorFrame {
    pub anchor_cluster_id: ClusterId,
    pub anchor_origin: CrossClusterAnchorOrigin,
    pub residues: Vec<Residue>,
    pub label: String,
    pub rep_3d: Option<OwnedCluster3dRep>,
}

/// Output of the single canonical 3Di-gated cluster reconciler consumed by `inspect`,
/// `materialize_msa`, and `contrast` (`INV-E64-TWILIGHT-3DI-FOLD-GATE-3`).
#[derive(Clone, Debug)]
pub(crate) struct ReconciledClusters {
    pub(crate) hits: Vec<TransitiveClusterHit>,
    pub(crate) cluster_count: u32,
    pub(crate) clusters_evaluated: u32,
    pub(crate) has_joint_3di: bool,
    pub(crate) cluster_alignments: Vec<CrossClusterClusterAlignmentDto>,
    pub(crate) abstained_clusters: Option<CrossClusterAbstentionSummaryDto>,
}

#[derive(Default)]
struct AbstentionAccumulator {
    twilight_no_3d: u32,
    fold_mismatch: u32,
    no_valid_alignment: u32,
    clusters: Vec<CrossClusterAbstainedClusterDto>,
}

impl AbstentionAccumulator {
    fn record(&mut self, entry: CrossClusterAbstainedClusterDto) {
        match entry.reason {
            CrossClusterAbstentionReason::TwilightZoneNo3dAnchor => {
                self.twilight_no_3d = self.twilight_no_3d.saturating_add(1);
            }
            CrossClusterAbstentionReason::FoldMismatchBelowTmThreshold => {
                self.fold_mismatch = self.fold_mismatch.saturating_add(1);
            }
            CrossClusterAbstentionReason::NoValidAlignment => {
                self.no_valid_alignment = self.no_valid_alignment.saturating_add(1);
            }
        }
        self.clusters.push(entry);
    }

    fn finish(self) -> Option<CrossClusterAbstentionSummaryDto> {
        let total = self
            .twilight_no_3d
            .saturating_add(self.fold_mismatch)
            .saturating_add(self.no_valid_alignment);
        if total == 0 {
            return None;
        }
        Some(CrossClusterAbstentionSummaryDto {
            total_abstained_clusters: total,
            twilight_zone_no_3d_anchor_count: self.twilight_no_3d,
            fold_mismatch_below_tm_threshold_count: self.fold_mismatch,
            no_valid_alignment_count: self.no_valid_alignment,
            clusters: self.clusters,
        })
    }
}

/// Formats an actionable fail-closed error summary from [`CrossClusterAbstentionSummaryDto`].
#[must_use]
pub(crate) fn format_abstention_summary_clause(
    summary: Option<&CrossClusterAbstentionSummaryDto>,
) -> String {
    let Some(s) = summary else {
        return "0 abstained clusters".to_owned();
    };
    let mut parts = Vec::new();
    if s.twilight_zone_no_3d_anchor_count > 0 {
        parts.push(format!(
            "{} twilight_zone_no_3d_anchor (< {TWILIGHT_ZONE_MIN_1D_PCT_ID}% 1D ID without .p3d anchor)",
            s.twilight_zone_no_3d_anchor_count
        ));
    }
    if s.fold_mismatch_below_tm_threshold_count > 0 {
        parts.push(format!(
            "{} fold_mismatch_below_tm_threshold (TM-score < {CROSS_CLUSTER_MIN_3DI_TM_SCORE:.2} or core_cov < {CROSS_CLUSTER_MIN_CORE_COV_PCT}%)",
            s.fold_mismatch_below_tm_threshold_count
        ));
    }
    if s.no_valid_alignment_count > 0 {
        parts.push(format!("{} no_valid_alignment", s.no_valid_alignment_count));
    }
    format!(
        "{} abstained cluster(s): {}",
        s.total_abstained_clusters,
        parts.join(", ")
    )
}

#[inline]
fn is_finite_coord(xyz: [f32; 3]) -> bool {
    xyz[0].is_finite() && xyz[1].is_finite() && xyz[2].is_finite()
}

#[inline]
const fn dummy_backbone_with_ca(ca: [f32; 3]) -> BackboneResidueAtoms {
    BackboneResidueAtoms {
        n: ca,
        ca,
        c: ca,
        o: ca,
        cb: ca,
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "pct is explicitly clamped to 0..=100 before u8 cast"
)]
fn compute_core_cov_pct(aligned_core_cols: usize, min_len: usize) -> u8 {
    if min_len == 0 {
        return 0;
    }
    aligned_core_cols
        .saturating_mul(100)
        .checked_div(min_len)
        .map_or(0, |v| v.min(100) as u8)
}

fn project_loaded_chain_to_centroid_3d<S: VaultStorage>(
    svc: &VaultService<S>,
    cluster_id: ClusterId,
    seq_id: SeqId,
    centroid_len: usize,
    chain: &ResolvedP3dChain,
) -> Option<OwnedCluster3dRep> {
    if centroid_len == 0 || chain.states_3di.is_empty() || chain.residues.is_empty() {
        return None;
    }
    let atoms0 = chain
        .ensemble
        .state0
        .reconstruct_full(&chain.residues)
        .ok()?;
    let active_len = atoms0
        .len()
        .min(chain.residues.len())
        .min(chain.states_3di.len());
    if active_len < MIN_ALIGNED_CORE_PAIRS {
        return None;
    }
    let member_residues = svc.reader().decode_sequence(seq_id).ok()?;
    let active_residues = &chain.residues[..active_len];
    let atom_to_c1 = svc.project_cluster_atoms_to_centroid_cols(
        cluster_id,
        seq_id,
        &member_residues,
        active_residues,
    )?;

    let mut states_3di = vec![State3Di::Unknown; centroid_len];
    let mut ca_coords = vec![None; centroid_len];
    let mut finite_ca_count = 0usize;
    let mut non_unknown_3di = 0usize;
    for (a_idx, col1_opt) in atom_to_c1.into_iter().take(active_len).enumerate() {
        let Some(col1) = col1_opt else {
            continue;
        };
        let c0 = col1.to_0based().as_usize();
        if c0 >= centroid_len || ca_coords[c0].is_some() {
            continue;
        }
        let ca = atoms0[a_idx].ca;
        if !is_finite_coord(ca) {
            continue;
        }
        ca_coords[c0] = Some(ca);
        finite_ca_count += 1;
        let st = chain.states_3di[a_idx];
        states_3di[c0] = st;
        if st != State3Di::Unknown {
            non_unknown_3di += 1;
        }
    }
    if finite_ca_count < MIN_ALIGNED_CORE_PAIRS || non_unknown_3di == 0 {
        return None;
    }
    Some(OwnedCluster3dRep {
        states_3di,
        ca_coords,
    })
}

fn load_and_slice_state0_for_join_entry(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    entry: P3dJoinEntry,
) -> Option<ResolvedP3dChain> {
    // INV-P3D-STATE0-HINGE-6: load State 0 only (zero conformation 1..M decode).
    let mut chain = p3d.load_chain_state0(entry.chain_id).ok()?;
    let full_len = chain.span.len();
    let s0 = usize::from(entry.chain_start_0based);
    let e0 = s0.saturating_add(usize::from(entry.chain_atom_len));
    if entry.chain_atom_len == 0 || e0 > full_len {
        return None;
    }
    // INV-P3DJOIN-BIJECTIVE-WINDOW-8 / INV-P3D-SUBCHAIN-SPAN-START-1: slice strictly to the
    // certified bijective sub-window and enforce ChimericResolutionPolicy::LinearSingleSegment.
    if (s0..e0) != (0..full_len) && !chain.slice_to_range(s0..e0) {
        return None;
    }
    if chain.ref_segments.len() > 1 {
        return None;
    }
    Some(chain)
}

fn collect_cluster_p3djoin_candidates<S: VaultStorage>(
    svc: &VaultService<S>,
    cluster_id: ClusterId,
    centroid_sid: SeqId,
    seq_range: core::ops::Range<u32>,
) -> Vec<(SeqId, P3dJoinEntry)> {
    let mut out = Vec::new();
    if let Some(join_idx) = svc.p3d_join_bitmaps() {
        if !join_idx.clusters_with_3d.contains(cluster_id.get()) {
            return out;
        }
        let acc_bm = svc.p3d_acc_matches_for_universe(join_idx);
        if acc_bm.contains(centroid_sid.get())
            && let Some(entry) = svc.resolve_p3d_chain_for_seq(centroid_sid)
        {
            out.push((centroid_sid, entry));
        }
        for raw_sid in acc_bm.range(seq_range) {
            if out.len() >= MAX_CLUSTER_3D_REP_CANDIDATES {
                break;
            }
            if raw_sid == centroid_sid.get() {
                continue;
            }
            if let Some(sid) = SeqId::new(raw_sid)
                && let Some(entry) = svc.resolve_p3d_chain_for_seq(sid)
            {
                out.push((sid, entry));
            }
        }
        return out;
    }

    if svc.is_coindexed_p3d()
        && let Some(p3d) = svc.structure_vault()
    {
        let num_chains = p3d.index_view().header().num_chains;
        for raw_sid in seq_range {
            if out.len() >= MAX_CLUSTER_3D_REP_CANDIDATES {
                break;
            }
            if u64::from(raw_sid) < num_chains
                && svc.universe_mask().is_none_or(|u| u.contains(raw_sid))
                && let Some(sid) = SeqId::new(raw_sid)
                && let Some(entry) = svc.resolve_p3d_chain_for_seq(sid)
            {
                out.push((sid, entry));
            }
        }
    }
    out
}

fn resolve_cluster_3d_fallback_unindexed<S: VaultStorage>(
    svc: &VaultService<S>,
    cluster_id: ClusterId,
    centroid_len: usize,
    seq_range: core::ops::Range<u32>,
) -> Option<OwnedCluster3dRep> {
    let p3d = svc.structure_vault()?;
    let p3d_view = p3d.index_view();
    let target_len = u16::try_from(centroid_len).ok();
    let mut ranked: Vec<(pvault_storage::p3d::ChainPriorityRankKey, SeqId, P3dChainId)> =
        Vec::new();
    for raw_sid in seq_range.take(32) {
        if svc.universe_mask().is_some_and(|u| !u.contains(raw_sid)) {
            continue;
        }
        let Some(sid) = SeqId::new(raw_sid) else {
            continue;
        };
        let Ok(residues) = svc.reader().decode_sequence(sid) else {
            continue;
        };
        if residues.is_empty() {
            continue;
        }
        let mut cids =
            p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(&residues)));
        if cids.is_empty()
            && let Ok(acc) = svc.reader().metadata().get_accession(sid)
            && let Some(cid) = p3d.resolve_primary_chain_id_for_selector(&acc)
        {
            cids.push(cid);
        }
        if let Some(&best_cid) = cids
            .iter()
            .min_by_key(|&&cid| p3d_view.chain_priority_key(cid, target_len))
        {
            ranked.push((
                p3d_view.chain_priority_key(best_cid, target_len),
                sid,
                best_cid,
            ));
        }
    }
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (_, sid, cid) in ranked {
        let Ok(chain) = p3d.load_chain_state0(cid) else {
            continue;
        };
        if chain.ref_segments.len() > 1 {
            continue;
        }
        if let Some(rep) =
            project_loaded_chain_to_centroid_3d(svc, cluster_id, sid, centroid_len, &chain)
        {
            return Some(rep);
        }
    }
    None
}

/// Resolves the highest-priority `.p3djoin` structural representative for `cluster_id`, slicing
/// strictly to its bijective sub-window and projecting `State3Di-v2` + State-0 finite `Cα`
/// coordinates onto `0..centroid_len` via stored intra-cluster `DeltaOp` alignment
/// (`INV-E64-BEST-MEMBER-P3DJOIN-2`, `INV-P3D-HOISTED-VIEW-PRIORITY`,
/// `INV-P3DJOIN-BIJECTIVE-WINDOW-8`).
#[must_use]
pub fn resolve_best_cluster_3d_representative<S: VaultStorage>(
    svc: &VaultService<S>,
    cluster_id: ClusterId,
) -> Option<OwnedCluster3dRep> {
    let p3d = svc.structure_vault()?;
    let meta = svc.reader().cluster_meta(cluster_id)?;
    let centroid_len = usize::from(meta.centroid_len);
    if centroid_len < MIN_ALIGNED_CORE_PAIRS {
        return None;
    }
    let centroid_sid = SeqId::new(meta.first_seq_id)?;
    let seq_range = meta.seq_id_range();

    if svc.p3d_join_bitmaps().is_some() || svc.is_coindexed_p3d() {
        let mut candidates =
            collect_cluster_p3djoin_candidates(svc, cluster_id, centroid_sid, seq_range);
        if candidates.is_empty() {
            return None;
        }
        // INV-P3D-HOISTED-VIEW-PRIORITY: hoist P3dPinnedIndexView once across all candidates.
        let p3d_view = p3d.index_view();
        let target_len = Some(meta.centroid_len);
        candidates.sort_by_key(|&(sid, entry)| {
            (
                u8::from(!entry.is_exact_1d_equiv()),
                p3d_view.chain_priority_key(entry.chain_id, target_len),
                u8::from(sid != centroid_sid),
                sid.get(),
            )
        });
        for (sid, entry) in candidates {
            let Some(chain) = load_and_slice_state0_for_join_entry(p3d, entry) else {
                continue;
            };
            if let Some(rep) =
                project_loaded_chain_to_centroid_3d(svc, cluster_id, sid, centroid_len, &chain)
            {
                return Some(rep);
            }
        }
        return None;
    }

    resolve_cluster_3d_fallback_unindexed(svc, cluster_id, centroid_len, seq_range)
}

/// Resolves an optional `.p3d` structural anchor for an arbitrary query sequence (`ProvenanceQuery`)
/// via exact sequence-hash lookup when `ctx.anchor_3d` was not already carried by provenance.
fn resolve_query_seq_p3d_anchor<S: VaultStorage>(
    svc: &VaultService<S>,
    query_residues: &[Residue],
) -> Option<OwnedCluster3dRep> {
    let p3d = svc.structure_vault()?;
    let q_len = query_residues.len();
    if q_len < MIN_ALIGNED_CORE_PAIRS {
        return None;
    }
    let target_len = u16::try_from(q_len).ok();
    let p3d_view = p3d.index_view();
    let mut cids = p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
        query_residues,
    )));
    cids.sort_by_key(|&cid| p3d_view.chain_priority_key(cid, target_len));
    for cid in cids.into_iter().take(4) {
        let Ok(chain) = p3d.load_chain_state0(cid) else {
            continue;
        };
        if chain.residues.len() != q_len || chain.states_3di.len() != q_len {
            continue;
        }
        let Ok(atoms0) = chain.ensemble.state0.reconstruct_full(&chain.residues) else {
            continue;
        };
        if atoms0.len() != q_len {
            continue;
        }
        let mut ca_coords = Vec::with_capacity(q_len);
        let mut finite_cnt = 0usize;
        for a in &atoms0 {
            if is_finite_coord(a.ca) {
                ca_coords.push(Some(a.ca));
                finite_cnt += 1;
            } else {
                ca_coords.push(None);
            }
        }
        let has_3di = chain.states_3di.iter().any(|&s| s != State3Di::Unknown);
        if finite_cnt >= MIN_ALIGNED_CORE_PAIRS && has_3di {
            return Some(OwnedCluster3dRep {
                states_3di: chain.states_3di,
                ca_coords,
            });
        }
    }
    None
}

/// Resolves the deterministic anchor cluster frame for a provenance-free multi-cluster union
/// (`INV-E64-UNION-AUTO-ANCHOR-4`):
/// - Explicit `spec.explicit_anchor`: validates cluster exists and has `> 0` surviving members.
/// - Auto-anchor (`None`): picks the cluster maximizing `(surviving_seq_count, cluster_has_3d,
///   Reverse(cluster_id))` with lazy $O(1)$ `.p3djoin` tie-breaking.
pub fn resolve_union_anchor_frame<S: VaultStorage>(
    svc: &VaultService<S>,
    spec: &CrossClusterUnionAnchorSpec<'_>,
) -> anyhow::Result<ResolvedUnionAnchorFrame> {
    if spec.candidate_seqs.is_empty() {
        anyhow::bail!("Union candidate bitmap is empty; cannot select an anchor cluster");
    }
    let reader = svc.reader();
    let (anchor_cid, anchor_origin) = if let Some(explicit_cid) = spec.explicit_anchor {
        let meta = reader.cluster_meta(explicit_cid).ok_or_else(|| {
            anyhow::anyhow!(
                "Anchor cluster_id {} is out of bounds for this vault",
                explicit_cid.get()
            )
        })?;
        let surviving = spec.candidate_seqs.range_cardinality(meta.seq_id_range());
        anyhow::ensure!(
            surviving > 0,
            "Anchor cluster_id {} has 0 surviving sequences in the active union/WHERE scope",
            explicit_cid.get()
        );
        (
            explicit_cid,
            CrossClusterAnchorOrigin::ExplicitAnchorCluster,
        )
    } else {
        let surviving_clusters = reader.clusters_for_bitmap(spec.candidate_seqs);
        let mut best: Option<(u64, bool, ClusterId)> = None;
        for raw_cid in &surviving_clusters {
            let Some(cid) = ClusterId::new(raw_cid) else {
                continue;
            };
            let cnt = reader.cluster_meta(cid).map_or(0, |m| {
                spec.candidate_seqs.range_cardinality(m.seq_id_range())
            });
            if cnt == 0 {
                continue;
            }
            match best {
                None => best = Some((cnt, svc.cluster_has_3d(cid), cid)),
                Some((best_cnt, best_3d, best_cid)) => {
                    if cnt > best_cnt {
                        best = Some((cnt, svc.cluster_has_3d(cid), cid));
                    } else if cnt == best_cnt {
                        let cand_3d = svc.cluster_has_3d(cid);
                        if (cand_3d, core::cmp::Reverse(cid.get()))
                            > (best_3d, core::cmp::Reverse(best_cid.get()))
                        {
                            best = Some((cnt, cand_3d, cid));
                        }
                    }
                }
            }
        }
        let (_, _, chosen) = best.ok_or_else(|| {
            anyhow::anyhow!("No surviving clusters match the union handle/WHERE filter")
        })?;
        (chosen, CrossClusterAnchorOrigin::AutoLargestCluster)
    };

    let profile = reader.unpack_centroid_profile(anchor_cid)?;
    anyhow::ensure!(
        !profile.residues.is_empty(),
        "Anchor cluster {} has an empty centroid sequence",
        anchor_cid.get()
    );
    let meta = reader
        .cluster_meta(anchor_cid)
        .ok_or_else(|| anyhow::anyhow!("Anchor cluster {} metadata missing", anchor_cid.get()))?;
    let label = reader
        .explicit_family_for_cluster(anchor_cid)
        .map(|(_, fname)| fname.into_owned())
        .or_else(|| {
            SeqId::new(meta.first_seq_id)
                .and_then(|sid| reader.metadata().get_accession(sid).ok())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| format!("cluster_{}", anchor_cid.get()));
    let rep_3d = resolve_best_cluster_3d_representative(svc, anchor_cid);

    Ok(ResolvedUnionAnchorFrame {
        anchor_cluster_id: anchor_cid,
        anchor_origin,
        residues: profile.residues,
        label,
        rep_3d,
    })
}

fn build_anchor_self_hit<S: VaultStorage>(
    svc: &VaultService<S>,
    anchor_cid: ClusterId,
    anchor_len: usize,
) -> Option<TransitiveClusterHit> {
    let meta = svc.reader().cluster_meta(anchor_cid)?;
    let centroid_seq_id = SeqId::new(meta.first_seq_id)?;
    let len_u16 = u16::try_from(anchor_len).ok()?;
    let len_nz = NonZeroU16::new(len_u16)?;
    let query_span = ConstructSpan1::from_raw_1based(1, len_u16)?;
    let centroid_span = CentroidColSpan1::from_raw_1based(1, len_u16)?;
    Some(TransitiveClusterHit {
        cluster_id: anchor_cid,
        centroid_seq_id,
        alignment_score: i32::from(len_u16).saturating_mul(5),
        bit_score: f32::from(len_u16),
        e_value: 0.0,
        pct_id_to_query: 100,
        pct_id_aligned: 100,
        core_pct_id: 100,
        cov_query: 100,
        cov_target: 100,
        query_span,
        centroid_span,
        centroid_len: meta.centroid_len,
        member_count: meta.member_count,
        aln_len: u32::from(len_u16),
        matches_1d: len_u16,
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: format!("{len_u16}M"),
        query_to_centroid: SequenceDelta {
            start_pos: 0,
            ops: vec![DeltaOp::Match { len: len_nz }],
        },
    })
}

struct Joint3DiAttemptOutcome {
    hit: Option<TransitiveClusterHit>,
    pct_id_1d: u8,
    tm_score: Option<f32>,
    aligned_core_cols: u16,
    core_cov_pct: u8,
    passed_fold_gate: bool,
}

impl Joint3DiAttemptOutcome {
    #[inline]
    const fn failed(
        pct_id_1d: u8,
        tm_score: Option<f32>,
        aligned_core_cols: u16,
        core_cov_pct: u8,
    ) -> Self {
        Self {
            hit: None,
            pct_id_1d,
            tm_score,
            aligned_core_cols,
            core_cov_pct,
            passed_fold_gate: false,
        }
    }
}

fn build_joint_3di_transitive_hit<S: VaultStorage>(
    svc: &VaultService<S>,
    cluster_id: ClusterId,
    anchor_aa: &[Residue],
    sec_aa: &[Residue],
    joint: &pvault_core::search::Joint3DiAlignment,
    tm_score: f32,
) -> Option<TransitiveClusterHit> {
    let delta = build_sequence_delta_from_aligned_pairs(anchor_aa, sec_aa, &joint.aligned_pairs)?;
    let meta = svc.reader().cluster_meta(cluster_id)?;
    let centroid_seq_id = SeqId::new(meta.first_seq_id)?;
    let local = pvault_core::search::LocalCigarAlignment::from_sequence_delta(&delta)?;
    Some(TransitiveClusterHit {
        cluster_id,
        centroid_seq_id,
        alignment_score: joint.score,
        bit_score: tm_score * 100.0,
        e_value: 0.0,
        pct_id_to_query: joint.pct_id_1d,
        pct_id_aligned: joint.pct_id_1d,
        core_pct_id: joint.pct_id_1d,
        cov_query: joint.cov_query,
        cov_target: joint.cov_target,
        query_span: local.query_span,
        centroid_span: local.target_span,
        centroid_len: meta.centroid_len,
        member_count: meta.member_count,
        aln_len: local.aln_len.get(),
        matches_1d: local.matches_1d,
        mismatches_1d: local.mismatches_1d,
        gap_opens: local.gap_opens,
        cigar: local.cigar,
        query_to_centroid: delta,
    })
}

fn attempt_joint_1d_3di_cluster_alignment<S: VaultStorage>(
    svc: &VaultService<S>,
    gctx: &GateEvalContext<'_>,
    anchor_3d: CrossClusterAnchor3d<'_>,
    cluster_id: ClusterId,
    sec_aa: &[Residue],
    sec_3d: &OwnedCluster3dRep,
    scratch: &mut AlignerScratch,
) -> Joint3DiAttemptOutcome {
    let anchor_aa = gctx.anchor_aa;
    let min_len = anchor_aa.len().min(sec_aa.len()).max(1);
    let joint = align_joint_1d_3di_with_scores_and_bias_into_scratch(
        anchor_aa,
        anchor_3d.states_3di,
        sec_aa,
        &sec_3d.states_3di,
        JointScoringWeights::from_weights(1, 2),
        gctx.hoisted_bias,
        scratch,
    );
    if joint.aligned_pairs.is_empty() {
        return Joint3DiAttemptOutcome::failed(0, Some(0.0), 0, 0);
    }

    let mut aligned_q = Vec::with_capacity(joint.aligned_pairs.len());
    let mut aligned_t = Vec::with_capacity(joint.aligned_pairs.len());
    for &(q_u16, t_u16) in &joint.aligned_pairs {
        let q_i = usize::from(q_u16);
        let t_i = usize::from(t_u16);
        if let (Some(Some(q_ca)), Some(Some(t_ca))) =
            (anchor_3d.ca_coords.get(q_i), sec_3d.ca_coords.get(t_i))
            && is_finite_coord(*q_ca)
            && is_finite_coord(*t_ca)
        {
            aligned_q.push(dummy_backbone_with_ca(*q_ca));
            aligned_t.push(dummy_backbone_with_ca(*t_ca));
        }
    }

    let aligned_core_3d = aligned_q.len();
    let core_cov_pct = compute_core_cov_pct(aligned_core_3d, min_len);
    let aligned_core_u16 = u16::try_from(aligned_core_3d).unwrap_or(u16::MAX);
    if aligned_core_3d < MIN_ALIGNED_CORE_PAIRS {
        return Joint3DiAttemptOutcome::failed(
            joint.pct_id_1d,
            Some(0.0),
            aligned_core_u16,
            core_cov_pct,
        );
    }

    let tm_score = compute_kabsch_tm_score_normalized(&aligned_q, &aligned_t, min_len).tm_score;
    let passed = tm_score.is_finite()
        && tm_score >= CROSS_CLUSTER_MIN_3DI_TM_SCORE
        && core_cov_pct >= CROSS_CLUSTER_MIN_CORE_COV_PCT;
    if !passed {
        return Joint3DiAttemptOutcome::failed(
            joint.pct_id_1d,
            tm_score.is_finite().then_some(tm_score),
            aligned_core_u16,
            core_cov_pct,
        );
    }

    let Some(hit) =
        build_joint_3di_transitive_hit(svc, cluster_id, anchor_aa, sec_aa, &joint, tm_score)
    else {
        return Joint3DiAttemptOutcome::failed(
            joint.pct_id_1d,
            Some(tm_score),
            aligned_core_u16,
            core_cov_pct,
        );
    };
    Joint3DiAttemptOutcome {
        hit: Some(hit),
        pct_id_1d: joint.pct_id_1d,
        tm_score: Some(tm_score),
        aligned_core_cols: aligned_core_u16,
        core_cov_pct,
        passed_fold_gate: true,
    }
}

enum ClusterGateVerdict {
    Admitted {
        hit: TransitiveClusterHit,
        telemetry: CrossClusterClusterAlignmentDto,
    },
    Abstained(CrossClusterAbstainedClusterDto),
}

struct GateEvalContext<'a> {
    anchor_aa: &'a [Residue],
    anchor_cluster_id: Option<ClusterId>,
    anchor_3d: Option<CrossClusterAnchor3d<'a>>,
    hoisted_bias: JointQueryCompBias<'a>,
}

fn evaluate_1d_gate(
    anchor_len: usize,
    sec_len: usize,
    hit: &TransitiveClusterHit,
) -> (bool, u8, u16, u8) {
    let min_len = anchor_len.min(sec_len).max(1);
    let aligned_cols = usize::from(hit.matches_1d).saturating_add(usize::from(hit.mismatches_1d));
    let cov_min = compute_core_cov_pct(aligned_cols, min_len);
    let passes = hit.pct_id_aligned >= TWILIGHT_ZONE_MIN_1D_PCT_ID
        && cov_min >= CROSS_CLUSTER_MIN_CORE_COV_PCT
        && aligned_cols >= MIN_ALIGNED_CORE_PAIRS;
    (
        passes,
        hit.pct_id_aligned,
        u16::try_from(aligned_cols).unwrap_or(u16::MAX),
        cov_min,
    )
}

fn abstain_from_1d_and_3d_failure(
    cid: ClusterId,
    failed_3d: Option<Joint3DiAttemptOutcome>,
    pct_id_1d: u8,
    aligned_cols_1d: u16,
    cov_min_1d: u8,
) -> ClusterGateVerdict {
    if let Some(attempt) = failed_3d {
        return ClusterGateVerdict::Abstained(CrossClusterAbstainedClusterDto {
            cluster_id: cid.get(),
            reason: CrossClusterAbstentionReason::FoldMismatchBelowTmThreshold,
            pct_id_1d: pct_id_1d.max(attempt.pct_id_1d),
            tm_score: attempt.tm_score,
            aligned_core_cols: attempt.aligned_core_cols,
            core_cov_pct: attempt.core_cov_pct,
        });
    }
    ClusterGateVerdict::Abstained(CrossClusterAbstainedClusterDto {
        cluster_id: cid.get(),
        reason: CrossClusterAbstentionReason::TwilightZoneNo3dAnchor,
        pct_id_1d,
        tm_score: None,
        aligned_core_cols: aligned_cols_1d,
        core_cov_pct: cov_min_1d,
    })
}

fn evaluate_cluster_against_anchor<S: VaultStorage>(
    svc: &VaultService<S>,
    gctx: &GateEvalContext<'_>,
    cid: ClusterId,
    cached_hit: Option<&TransitiveClusterHit>,
    scratch: &mut AlignerScratch,
) -> ClusterGateVerdict {
    let anchor_len = gctx.anchor_aa.len();
    if gctx.anchor_cluster_id == Some(cid)
        && let Some(self_hit) = build_anchor_self_hit(svc, cid, anchor_len)
    {
        return ClusterGateVerdict::Admitted {
            hit: self_hit,
            telemetry: CrossClusterClusterAlignmentDto {
                cluster_id: cid.get(),
                alignment_method: CrossClusterAlignmentMethod::AnchorSelf,
                pct_id_1d: 100,
                tm_score: gctx.anchor_3d.map(|_| 1.0),
                aligned_core_cols: u16::try_from(anchor_len).unwrap_or(u16::MAX),
                core_cov_pct: 100,
            },
        };
    }

    let Ok(profile) = svc.reader().unpack_centroid_profile(cid) else {
        return ClusterGateVerdict::Abstained(CrossClusterAbstainedClusterDto {
            cluster_id: cid.get(),
            reason: CrossClusterAbstentionReason::NoValidAlignment,
            pct_id_1d: 0,
            tm_score: None,
            aligned_core_cols: 0,
            core_cov_pct: 0,
        });
    };
    if profile.residues.is_empty() {
        return ClusterGateVerdict::Abstained(CrossClusterAbstainedClusterDto {
            cluster_id: cid.get(),
            reason: CrossClusterAbstentionReason::NoValidAlignment,
            pct_id_1d: 0,
            tm_score: None,
            aligned_core_cols: 0,
            core_cov_pct: 0,
        });
    }

    // Rule 3: When BOTH anchor and secondary have usable `.p3d` structural coordinates, attempt
    // canonical Foldseek joint 1D+3Di DP + Kabsch TM-score >= 0.50 & core_cov >= 50% first.
    let mut failed_3d: Option<Joint3DiAttemptOutcome> = None;
    if let Some(a3d) = gctx.anchor_3d
        && let Some(sec_3d) = resolve_best_cluster_3d_representative(svc, cid)
    {
        let attempt = attempt_joint_1d_3di_cluster_alignment(
            svc,
            gctx,
            a3d,
            cid,
            &profile.residues,
            &sec_3d,
            scratch,
        );
        if attempt.passed_fold_gate
            && let Some(hit) = attempt.hit
        {
            return ClusterGateVerdict::Admitted {
                hit,
                telemetry: CrossClusterClusterAlignmentDto {
                    cluster_id: cid.get(),
                    alignment_method: CrossClusterAlignmentMethod::Joint1d3di,
                    pct_id_1d: attempt.pct_id_1d,
                    tm_score: attempt.tm_score,
                    aligned_core_cols: attempt.aligned_core_cols,
                    core_cov_pct: attempt.core_cov_pct,
                },
            };
        }
        failed_3d = Some(attempt);
    }

    // Rule 3 fallback / Rule 4: Evaluate 1D Gotoh (reusing cached hit if present).
    if let Some(h1d) = cached_hit
        .cloned()
        .or_else(|| build_on_demand_cluster_hit(svc, gctx.anchor_aa, cid, scratch))
    {
        let (passes_1d, pct_id_1d, aligned_cols, cov_min) =
            evaluate_1d_gate(anchor_len, profile.residues.len(), &h1d);
        if passes_1d {
            return ClusterGateVerdict::Admitted {
                hit: h1d,
                telemetry: CrossClusterClusterAlignmentDto {
                    cluster_id: cid.get(),
                    alignment_method: CrossClusterAlignmentMethod::Sequence1dGotoh,
                    pct_id_1d,
                    tm_score: failed_3d.as_ref().and_then(|a| a.tm_score),
                    aligned_core_cols: aligned_cols,
                    core_cov_pct: cov_min,
                },
            };
        }
        return abstain_from_1d_and_3d_failure(cid, failed_3d, pct_id_1d, aligned_cols, cov_min);
    }
    abstain_from_1d_and_3d_failure(cid, failed_3d, 0, 0, 0)
}

fn rank_target_clusters_for_reconciliation<S: VaultStorage>(
    svc: &VaultService<S>,
    ctx: &CrossClusterQueryContext<'_>,
    cached_map: &HashMap<u32, &TransitiveClusterHit>,
) -> anyhow::Result<(Vec<ClusterId>, u32)> {
    let reader = svc.reader();
    let Some(cand_bm) = ctx.candidate_seqs else {
        if ctx.matched_clusters.is_empty() {
            anyhow::bail!("No matched clusters available for cross-cluster query projection");
        }
        let cluster_count = u32::try_from(ctx.matched_clusters.len()).unwrap_or(u32::MAX);
        let cids: Vec<ClusterId> = ctx
            .matched_clusters
            .iter()
            .take(MAX_CROSS_CLUSTER_RECONCILED_CLUSTERS)
            .map(|h| h.cluster_id)
            .collect();
        return Ok((cids, cluster_count));
    };

    if cand_bm.is_empty() {
        anyhow::bail!("No surviving sequences match the handle/WHERE filter");
    }
    let surviving_clusters = reader.clusters_for_bitmap(cand_bm);
    let cluster_count = u32::try_from(surviving_clusters.len()).unwrap_or(u32::MAX);
    if cluster_count == 0 {
        anyhow::bail!("No surviving clusters match the handle/WHERE filter");
    }

    let anchor_raw = ctx.anchor_cluster_id.map(ClusterId::get);
    let mut ranked: Vec<(bool, u64, bool, u32)> = Vec::with_capacity(
        usize::try_from(surviving_clusters.len()).unwrap_or(MAX_CROSS_CLUSTER_RECONCILED_CLUSTERS),
    );
    for raw_cid in &surviving_clusters {
        let Some(cid) = ClusterId::new(raw_cid) else {
            continue;
        };
        let surviving_cnt = reader
            .cluster_meta(cid)
            .map_or(0, |m| cand_bm.range_cardinality(m.seq_id_range()));
        if surviving_cnt == 0 {
            continue;
        }
        ranked.push((
            anchor_raw == Some(raw_cid),
            surviving_cnt,
            cached_map.contains_key(&raw_cid),
            raw_cid,
        ));
    }
    ranked.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    ranked.truncate(MAX_CROSS_CLUSTER_RECONCILED_CLUSTERS);
    let cids: Vec<ClusterId> = ranked
        .into_iter()
        .filter_map(|(_, _, _, raw_cid)| ClusterId::new(raw_cid))
        .collect();
    Ok((cids, cluster_count))
}

/// Single canonical 3Di-gated cluster reconciler shared across `inspect_cross_cluster_query`,
/// `materialize_cross_cluster_msa`, and `contrast_cross_cluster_with_full_sdps`
/// (`INV-E64-TWILIGHT-3DI-FOLD-GATE-3`, `INV-E59-CROSS-CLUSTER-BOUNDS-4`).
pub(crate) fn reconcile_clusters_with_3di_gate<S: VaultStorage>(
    svc: &VaultService<S>,
    ctx: &CrossClusterQueryContext<'_>,
) -> anyhow::Result<ReconciledClusters> {
    let cached_map: HashMap<u32, &TransitiveClusterHit> = ctx
        .matched_clusters
        .iter()
        .map(|h| (h.cluster_id.get(), h))
        .collect();
    let (target_cids, cluster_count) =
        rank_target_clusters_for_reconciliation(svc, ctx, &cached_map)?;

    // Resolve anchor 3D representation once (borrowing caller's anchor_3d when supplied, else
    // resolving anchor cluster's best `.p3djoin` rep or exact seq-hash `.p3d` match for query).
    let owned_anchor_3d: Option<OwnedCluster3dRep> = if ctx.anchor_3d.is_some() {
        None
    } else if let Some(anchor_cid) = ctx.anchor_cluster_id {
        resolve_best_cluster_3d_representative(svc, anchor_cid)
    } else {
        resolve_query_seq_p3d_anchor(svc, ctx.query_residues)
    };
    let anchor_3d = ctx.anchor_3d.or_else(|| {
        owned_anchor_3d
            .as_ref()
            .map(OwnedCluster3dRep::as_anchor_3d)
    });

    // Hoist query/anchor local 1D+3Di compositional bias once outside the per-cluster DP loop.
    let owned_bias = anchor_3d.map(|a3d| {
        OwnedJointQueryCompBias::compute(
            ctx.query_residues,
            a3d.states_3di,
            1,
            2,
            CompositionBiasMode::LocalSlidingWindow20,
        )
    });
    let hoisted_bias = owned_bias
        .as_ref()
        .map_or(JointQueryCompBias::NONE, OwnedJointQueryCompBias::as_view);
    let gctx = GateEvalContext {
        anchor_aa: ctx.query_residues,
        anchor_cluster_id: ctx.anchor_cluster_id,
        anchor_3d,
        hoisted_bias,
    };

    let mut hits = Vec::with_capacity(target_cids.len());
    let mut cluster_alignments = Vec::with_capacity(target_cids.len());
    let mut abstained = AbstentionAccumulator::default();
    let mut has_joint_3di = false;
    let mut align_scratch = AlignerScratch::default();

    for cid in target_cids {
        let cached = cached_map.get(&cid.get()).copied();
        match evaluate_cluster_against_anchor(svc, &gctx, cid, cached, &mut align_scratch) {
            ClusterGateVerdict::Admitted { hit, telemetry } => {
                if telemetry.alignment_method == CrossClusterAlignmentMethod::Joint1d3di {
                    has_joint_3di = true;
                }
                hits.push(hit);
                cluster_alignments.push(telemetry);
            }
            ClusterGateVerdict::Abstained(entry) => abstained.record(entry),
        }
    }

    let abstained_clusters = abstained.finish();
    if hits.is_empty() {
        anyhow::bail!(
            "No surviving clusters passed the cross-cluster alignment / twilight-zone 3Di fold gate ({})",
            format_abstention_summary_clause(abstained_clusters.as_ref())
        );
    }

    let clusters_evaluated = u32::try_from(hits.len()).unwrap_or(u32::MAX);
    Ok(ReconciledClusters {
        hits,
        cluster_count,
        clusters_evaluated,
        has_joint_3di,
        cluster_alignments,
        abstained_clusters,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colabfold::ClonePruneCeiling;
    use crate::reader::{MsaHeaderFormat, MsaSubsamplingMode, TreeAlignmentBasis};
    use crate::service::{
        ContrastAlignmentFrame, ContrastCladesParams, CrossClusterInspectOptions,
        CrossClusterMsaOptions, UnionClusterContrastRequest,
    };
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, StructureSource, TaxId, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::f32::consts::PI;
    use std::io::Cursor;
    use std::num::NonZeroU32;
    use std::sync::Arc;
    use std::time::Instant;

    fn make_helix_hairpin_angles(len: usize) -> Vec<(f32, f32, f32)> {
        let mid = len / 2;
        (0..len)
            .map(|i| {
                if i + 2 >= mid && i <= mid + 2 {
                    (-90.0 * PI / 180.0, 120.0 * PI / 180.0, PI)
                } else {
                    (-60.0 * PI / 180.0, -45.0 * PI / 180.0, PI)
                }
            })
            .collect()
    }

    fn make_extended_strand_angles(len: usize) -> Vec<(f32, f32, f32)> {
        (0..len)
            .map(|i| {
                if i % 9 == 4 {
                    (60.0 * PI / 180.0, 40.0 * PI / 180.0, PI)
                } else {
                    (-135.0 * PI / 180.0, 135.0 * PI / 180.0, PI)
                }
            })
            .collect()
    }

    fn to_residues(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    struct E64TwilightFixture {
        _tmp: tempfile::TempDir,
        svc_with_3d: VaultService<LocalMmapStorage>,
        svc_no_3d: VaultService<LocalMmapStorage>,
        all_bm: RoaringBitmap,
        cl0_bm: RoaringBitmap,
        cl1_bm: RoaringBitmap,
        cl2_bm: RoaringBitmap,
        cl3_bm: RoaringBitmap,
    }

    fn write_e64_twilight_p3d(
        p3d_path: &std::path::Path,
        cl0_c: &str,
        cl1_1: &str,
        cl2_c: &str,
    ) -> anyhow::Result<()> {
        let mut pw = StructureVaultWriter::new();
        let hairpin_angles = make_helix_hairpin_angles(48);
        let strand_angles = make_extended_strand_angles(48);

        // Attach .p3d for CL0_CENT (hairpin), CL1_M1 (NON-CENTROID member, identical hairpin!),
        // and CL2_CENT (unrelated extended beta-strand). Leave CL1_CENT and CL3_* without .p3d!
        for (acc, seq_str, angles, tax) in [
            ("CL0_CENT/1-48", cl0_c, &hairpin_angles, 9606u32),
            ("CL1_M1/1-48", cl1_1, &hairpin_angles, 1085u32),
            ("CL2_CENT/1-48", cl2_c, &strand_angles, 562u32),
        ] {
            let res = to_residues(seq_str);
            let atoms = synthesize_ideal_backbone(&res, angles);
            let frame0 = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None)?;
            let states_3di = extract_3di_sequence(&atoms);
            pw.add_chain(P3dChainInput {
                accession: acc.to_owned(),
                secondary_accession: None,
                description: format!("Synthetic 3D fold {acc}"),
                tax_id: TaxId::new(tax),
                span: CanonicalSpan0::from_raw(0, 48).expect("span48"),
                resolution: None,
                source: StructureSource::AfdbSwissProt,
                col0_quality_q: 92,
                col1_worst_quality_q: 88,
                residues: res,
                states_3di,
                state0_frame: frame0,
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })?;
        }
        pw.finish(p3d_path)
    }

    fn build_e64_twilight_fixture() -> anyhow::Result<E64TwilightFixture> {
        let cl0_c = "MKTAYIAKQAQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNL";
        let cl0_1 = "MKTAYIAKQAQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNI";
        let cl0_2 = "MKTAYIAKQAQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNV";
        let cl1_c = "WFHNPCDEMWHPWTGNRDGYKWVFFKMEPMQDWCNVMRKWFHNPCEKW";
        let cl1_1 = "WFHNPCDEMWHPWTGNRDGYKWVFFKMEPMQDWCNVMRKWFHNPCEKR";
        let cl2_c = "CPYGHWFNMQCPYGHWFNMQCPYGHWFNMQCPYGHWFNMQCPYGHWFN";
        let cl2_1 = "CPYGHWFNMQCPYGHWFNMQCPYGHWFNMQCPYGHWFNMQCPYGHWFQ";
        let cl3_c = "MKTAYIAKQWQISFVKSHFSKQLEERLGLIEVQAPILSKVGDGTQENL";
        let cl3_1 = "MKTAYIAKQWQISFVKSHFSKQLEERLGLIEVQAPILSKVGDGTQENI";
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID FormI\n#=GF AC PF94001.1\n\
             #=GS CL0_CENT OS Homo sapiens (OX=9606)\n#=GS CL0_M1 OS Homo sapiens (OX=9606)\n#=GS CL0_M2 OS Homo sapiens (OX=9606)\n\
             CL0_CENT/1-48 {cl0_c}\nCL0_M1/1-48 {cl0_1}\nCL0_M2/1-48 {cl0_2}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID FormII\n#=GF AC PF94002.1\n\
             #=GS CL1_CENT OS Rhodospirillum rubrum (OX=1085)\n#=GS CL1_M1 OS Rhodospirillum rubrum (OX=1085)\n\
             CL1_CENT/1-48 {cl1_c}\nCL1_M1/1-48 {cl1_1}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID UnrelBeta\n#=GF AC PF94003.1\n\
             #=GS CL2_CENT OS Escherichia coli (OX=562)\n#=GS CL2_M1 OS Escherichia coli (OX=562)\n\
             CL2_CENT/1-48 {cl2_c}\nCL2_M1/1-48 {cl2_1}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID Hom1DOnly\n#=GF AC PF94004.1\n\
             #=GS CL3_CENT OS Arabidopsis thaliana (OX=3702)\n#=GS CL3_M1 OS Arabidopsis thaliana (OX=3702)\n\
             CL3_CENT/1-48 {cl3_c}\nCL3_M1/1-48 {cl3_1}\n//\n"
        );
        let tmp = tempfile::tempdir()?;
        let vp = tmp.path().join("e64_twilight.pvault");
        let mut w = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
        w.finish(&vp)?;

        let p3d_path = tmp.path().join("e64_twilight.p3d");
        write_e64_twilight_p3d(&p3d_path, cl0_c, cl1_1, cl2_c)?;

        let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vp)?)?);
        let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
            &p3d_path,
        )?)?);
        let svc_with_3d = VaultService::new(Arc::clone(&reader)).with_structure_vault(p3d);
        let svc_no_3d = VaultService::new(reader);

        let bm_for = |cid: u32| -> RoaringBitmap {
            let meta = svc_no_3d
                .reader()
                .cluster_meta(ClusterId::new(cid).expect("cid"))
                .expect("meta");
            let mut bm = RoaringBitmap::new();
            bm.insert_range(meta.seq_id_range());
            bm
        };
        let (cl0_bm, cl1_bm, cl2_bm, cl3_bm) = (bm_for(0), bm_for(1), bm_for(2), bm_for(3));
        let all_bm = &(&(&cl0_bm | &cl1_bm) | &cl2_bm) | &cl3_bm;
        Ok(E64TwilightFixture {
            _tmp: tmp,
            svc_with_3d,
            svc_no_3d,
            all_bm,
            cl0_bm,
            cl1_bm,
            cl2_bm,
            cl3_bm,
        })
    }

    #[test]
    fn e64_twilight_3di_gate_best_member_p3d_abstentions_and_latency() -> anyhow::Result<()> {
        let fx = build_e64_twilight_fixture()?;

        // 1. WITH .p3d attached: Cl0 = AnchorSelf, Cl1 (<20% ID, non-centroid .p3d!) = Joint1d3di
        //    with TM >= 0.50, Cl2 (<20% ID, unrelated beta-strand) = FoldMismatchBelowTmThreshold,
        //    Cl3 (~79% ID, no .p3d) = Sequence1dGotoh. Must finish well under 500 ms!
        let t0 = Instant::now();
        let insp = fx.svc_with_3d.inspect_union_clusters(
            &CrossClusterUnionAnchorSpec {
                candidate_seqs: &fx.all_bm,
                explicit_anchor: None,
            },
            &CrossClusterInspectOptions::default(),
        )?;
        assert!(
            t0.elapsed().as_millis() < 500,
            "E64 multi-cluster 1D+3Di anchoring must stay sub-second (got {:?})",
            t0.elapsed()
        );
        assert_eq!(
            insp.dto.alignment_basis,
            Some(TreeAlignmentBasis::UnionAnchoredCrossClusterA3m)
        );
        assert_eq!(insp.dto.anchor_cluster_id, Some(0));
        assert_eq!(
            insp.dto.anchor_origin,
            Some(CrossClusterAnchorOrigin::AutoLargestCluster)
        );
        let by_cid = |cid: u32| {
            insp.dto
                .cluster_alignments
                .iter()
                .find(|a| a.cluster_id == cid)
        };
        assert_eq!(
            by_cid(0).map(|a| a.alignment_method),
            Some(CrossClusterAlignmentMethod::AnchorSelf)
        );
        let cl1_aln = by_cid(1).expect("Cl1 admitted via Joint1d3di from non-centroid .p3d member");
        assert_eq!(
            cl1_aln.alignment_method,
            CrossClusterAlignmentMethod::Joint1d3di
        );
        assert!(cl1_aln.tm_score.is_some_and(|tm| tm >= 0.50));
        assert!(cl1_aln.core_cov_pct >= 50);
        assert!(by_cid(2).is_none(), "Unrelated beta fold Cl2 must abstain");
        assert_eq!(
            by_cid(3).map(|a| a.alignment_method),
            Some(CrossClusterAlignmentMethod::Sequence1dGotoh)
        );
        let abstained = insp
            .dto
            .abstained_clusters
            .as_ref()
            .expect("Cl2 abstention summary");
        assert_eq!(abstained.total_abstained_clusters, 1);
        assert_eq!(abstained.fold_mismatch_below_tm_threshold_count, 1);
        assert_eq!(abstained.clusters[0].cluster_id, 2);
        assert_eq!(
            abstained.clusters[0].reason,
            CrossClusterAbstentionReason::FoldMismatchBelowTmThreshold
        );
        assert!(abstained.clusters[0].tm_score.is_some_and(|tm| tm < 0.50));

        // 2. MSA materialization preserves twilight-zone Cl1 members without 1D BLOSUM62 qsc drop!
        let msa = fx.svc_with_3d.materialize_union_msa(
            &CrossClusterUnionAnchorSpec {
                candidate_seqs: &fx.all_bm,
                explicit_anchor: None,
            },
            &CrossClusterMsaOptions {
                max_sequences: NonZeroU32::new(64).expect("64"),
                subsampling: MsaSubsamplingMode::TopIdentity,
                clone_prune_ceiling: ClonePruneCeiling::Disabled,
                header_format: MsaHeaderFormat::AccessionOnly,
                sdp_constraints: &[],
                min_query_pct_id: None,
                min_query_cov: None,
            },
        )?;
        let a3m_text = String::from_utf8(crate::reader::format_exported_a3m_slab_bytes(
            &msa.slab, None,
        ))?;
        assert!(a3m_text.contains("CL1_CENT") || a3m_text.contains("CL1_M1"));
        assert!(!a3m_text.contains("CL2_CENT"));

        // 3. WITHOUT .p3d attached: Cl1 (<20% ID) abstains with TwilightZoneNo3dAnchor while
        //    Cl3 (~79% ID) still admits via Sequence1dGotoh.
        let insp_no3d = fx.svc_no_3d.inspect_union_clusters(
            &CrossClusterUnionAnchorSpec {
                candidate_seqs: &fx.all_bm,
                explicit_anchor: None,
            },
            &CrossClusterInspectOptions::default(),
        )?;
        let abs_no3d = insp_no3d
            .dto
            .abstained_clusters
            .as_ref()
            .expect("abstained clusters without .p3d");
        assert_eq!(abs_no3d.twilight_zone_no_3d_anchor_count, 2);
        assert!(
            insp_no3d
                .dto
                .cluster_alignments
                .iter()
                .any(|a| a.cluster_id == 3
                    && a.alignment_method == CrossClusterAlignmentMethod::Sequence1dGotoh)
        );
        Ok(())
    }

    #[test]
    fn e64_union_contrast_symmetry_and_explicit_anchor() -> anyhow::Result<()> {
        let fx = build_e64_twilight_fixture()?;

        // 1. Twilight-zone Cl0 vs Cl1 contrast SUCCEEDS with .p3d (Joint1d3di) and is A<->B symmetric!
        let c_ab = fx.svc_with_3d.contrast_union_clusters_with_full_sdps(
            &UnionClusterContrastRequest {
                group_a_seqs: &fx.cl0_bm,
                group_b_seqs: &fx.cl1_bm,
                group_a_label: "FormI",
                group_b_label: "FormII",
                explicit_anchor: None,
                params: ContrastCladesParams::default(),
            },
        )?;
        let c_ba = fx.svc_with_3d.contrast_union_clusters_with_full_sdps(
            &UnionClusterContrastRequest {
                group_a_seqs: &fx.cl1_bm,
                group_b_seqs: &fx.cl0_bm,
                group_a_label: "FormII",
                group_b_label: "FormI",
                explicit_anchor: None,
                params: ContrastCladesParams::default(),
            },
        )?;
        assert_eq!(
            c_ab.report.alignment_frame,
            ContrastAlignmentFrame::CrossClusterUnionAnchor
        );
        assert_eq!(c_ab.report.anchor_cluster_id, Some(0));
        assert_eq!(c_ab.report.anchor_cluster_id, c_ba.report.anchor_cluster_id);
        assert!(
            c_ab.report
                .cluster_alignments
                .iter()
                .any(|a| a.cluster_id == 1
                    && a.alignment_method == CrossClusterAlignmentMethod::Joint1d3di)
        );

        // 2. Explicit anchor override pins Cluster 1 as anchor frame.
        let c_pin = fx.svc_with_3d.contrast_union_clusters_with_full_sdps(
            &UnionClusterContrastRequest {
                group_a_seqs: &fx.cl0_bm,
                group_b_seqs: &fx.cl1_bm,
                group_a_label: "FormI",
                group_b_label: "FormII",
                explicit_anchor: ClusterId::new(1),
                params: ContrastCladesParams::default(),
            },
        )?;
        assert_eq!(c_pin.report.anchor_cluster_id, Some(1));
        assert_eq!(
            c_pin.report.anchor_origin,
            Some(CrossClusterAnchorOrigin::ExplicitAnchorCluster)
        );

        // 3. Auto-anchor tie-breaking: Cl1 (2 seqs, HAS .p3d) vs Cl3 (2 seqs, NO .p3d) -> Cl1 wins!
        let tie_bm = &fx.cl1_bm | &fx.cl3_bm;
        let tie_anchor = resolve_union_anchor_frame(
            &fx.svc_with_3d,
            &CrossClusterUnionAnchorSpec {
                candidate_seqs: &tie_bm,
                explicit_anchor: None,
            },
        )?;
        assert_eq!(tie_anchor.anchor_cluster_id.get(), 1);
        Ok(())
    }

    #[test]
    fn e64_union_contrast_and_provenance_fail_closed_abstentions() -> anyhow::Result<()> {
        let fx = build_e64_twilight_fixture()?;

        // 1. Contrast against unrelated beta fold Cl2 (with .p3d, TM < 0.50) FAILS CLOSED.
        let err_mismatch = fx
            .svc_with_3d
            .contrast_union_clusters_with_full_sdps(&UnionClusterContrastRequest {
                group_a_seqs: &fx.cl0_bm,
                group_b_seqs: &fx.cl2_bm,
                group_a_label: "FormI",
                group_b_label: "UnrelBeta",
                explicit_anchor: None,
                params: ContrastCladesParams::default(),
            })
            .expect_err("unrelated 3D fold contrast must fail closed");
        assert!(
            err_mismatch
                .to_string()
                .contains("fold_mismatch_below_tm_threshold")
        );

        // 2. Contrast against twilight Cl1 WITHOUT .p3d FAILS CLOSED with twilight_zone_no_3d_anchor.
        let err_no3d = fx
            .svc_no_3d
            .contrast_union_clusters_with_full_sdps(&UnionClusterContrastRequest {
                group_a_seqs: &fx.cl0_bm,
                group_b_seqs: &fx.cl1_bm,
                group_a_label: "FormI",
                group_b_label: "FormII",
                explicit_anchor: None,
                params: ContrastCladesParams::default(),
            })
            .expect_err("twilight-zone contrast without .p3d must fail closed");
        assert!(err_no3d.to_string().contains("twilight_zone_no_3d_anchor"));

        // 3. ProvenanceQuery where 0 clusters pass twilight-zone gate FAILS CLOSED with abstention summary.
        let query_unrel = to_residues("YYYYYYYYYYMMMMMMMMMMCCCCCCCCCCGGGGGGGGGGPPPPPPPP");
        let prov_err = fx
            .svc_no_3d
            .inspect_cross_cluster_query(
                &CrossClusterQueryContext::provenance_query(
                    &query_unrel,
                    "UNREL_Q",
                    &[],
                    Some(&fx.cl0_bm),
                    None,
                ),
                &CrossClusterInspectOptions::default(),
            )
            .expect_err("ProvenanceQuery with 0 admitted clusters must fail closed");
        assert!(prov_err.to_string().contains("twilight_zone_no_3d_anchor"));
        Ok(())
    }
}
