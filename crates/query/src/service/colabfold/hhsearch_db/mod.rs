//! On-the-Fly 3-Tier `pdb70` `HHsearch 1.5` Profile & 6-File `ffindex` Synthesis
//! (`pvault_query::service::colabfold::hhsearch_db`).
//!
//! Closes `CF-KI-01` with `0 B` extra on-disk storage and `re_ingest_required = false`
//! (`INV-CF-PDB70-ZERO-DISK-1`..`INV-CF-PDB70-CAP-5`):
//! - Deduplicates homomeric chains by `(SeqHash64, residues)` before homolog lookup while
//!   computing independent per-chain 3D Kabsch–Sander DSSP tracks (`>ss_dssp`/`>ss_pred`/`>ss_conf`),
//! - Tier 1: $O(1)$ read-only `.p3djoin` lookup (`VaultService::prebuilt_p3d_join_bitmaps`),
//!   DP-cell-capped (`MAX_TIER1_CENTROID_DP_CELLS = 16_777_216`) with $O(L)$ zero-DP identity fast path,
//! - Tier 2: Strictly bounded 1-pass Syncmer fallback (`<= 8` unique probes/batch, `16..=4,096 aa`,
//!   top `1..=2` clusters at `>= 40%` ID and `>= 60%` coverage, `<= 64` projected homologs),
//! - Tier 3: Single-sequence (`NEFF = 1.0`) raw empirical `.hhm` fallback (downstream `HHsearch` applies pseudocounts once),
//! - Emits ASCII-sorted `pdb70_{a3m,hhm}.ff{data,index}` enforcing `MAX_COLABFOLD_TEMPLATE_UNCOMPRESSED_BYTES`
//!   (intentionally omitting `pdb70_cs219.ff{data,index}` so stock `colabfold.py` can create its
//!   `pdb70_cs219.ffindex -> pdb70_a3m.ffindex` symlink and empty `pdb70_cs219.ffdata` cleanly).

mod format;
mod profile_math;

#[cfg(test)]
mod tests;

use self::format::{
    Pdb70FfindexFiles, SynthesizedPdb70Entry, build_sorted_ffindex_files, format_template_a3m,
    format_template_hhm,
};
use self::profile_math::{
    ComputedHmmProfile, FlatProjectedMsa, TemplateDsspTrack, compute_hmm_profile,
};
use crate::colabfold::{
    TarArchiveEntry, compute_stratified_cluster_quotas, select_coverage_aware_range_ids,
    select_strided_slice_ids,
};
use crate::p3d_join::P3dJoinIndex;
use crate::reader::export::VaultExportExt;
use crate::reader::{CentroidProfile, MsaHeaderFormat, TransitiveQueryContext, VaultReader};
use core::cmp::Reverse;
use core::num::NonZeroU16;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use pvault_core::packed::{packed_5bit_byte_len, unpack_residues_5bit_into};
use pvault_core::search::{
    CompositionBiasMode, ScoringMode, SeqAlignmentOptions, SeqLocalCentroidSpec,
    TargetCompBiasMode, align_query_local_sw_scratch_target, align_query_to_centroid,
    align_query_to_centroid_with_seq_options, clip_a3m_terminal_target_overhangs_in_place,
    compute_karlin_altschul_stats_with_num_seqs, compute_local_composition_bias,
    compute_projected_a3m_metrics_ascii, homolog_centroid_len_bounds, with_tls_aligner_scratch,
};
use pvault_core::types::{
    ClusterId, DeltaOp, EmittedRowSpan, P3dChainId, RawClusterMeta, Residue, SeqHash64, SeqId,
    SequenceDelta,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::ResolvedP3dChain;
use pvault_storage::syncmer_index::query_syncmer_shortlist_with_bounds;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::HashMap;

/// Maximum diverse projected homolog rows retained per unique template sequence (excluding master row 0).
pub const TEMPLATE_PROFILE_MAX_HOMOLOGS: usize = 64;

/// Minimum projected homolog identity (`%`) to template master row.
pub const TEMPLATE_HOMOLOG_MIN_PCT_ID: u8 = 20;

/// Minimum projected homolog coverage (`%`) of template master row.
pub const TEMPLATE_HOMOLOG_MIN_COV_PCT: u8 = 50;

/// Maximum `UniRef30` clusters expanded per Tier-2 Syncmer fallback template.
pub const TIER2_SYNCMER_MAX_CLUSTERS: usize = 2;

/// Maximum top Syncmer shortlist centroids refined by SW DP per Tier-2 fallback probe.
/// High-identity (`>= 40%` ID, `>= 60%` coverage) homolog clusters rank well inside the top 64
/// Syncmer shortlist, avoiding 1,024-centroid DP refinement, multidomain sub-window recursion, and
/// brute-force orphan sweeps.
const TIER2_SYNCMER_SHORTLIST_CAP: usize = 64;

/// Maximum Karlin–Altschul E-value admitted for Tier-2 Syncmer cluster fallback.
const TIER2_SYNCMER_MAX_E_VALUE: f64 = 1e-2;

/// Minimum centroid alignment identity (`%`) required for Tier-2 Syncmer cluster admission.
pub const TIER2_SYNCMER_MIN_PCT_ID: u8 = 40;

/// Minimum template coverage (`%`) required for Tier-2 Syncmer cluster admission.
pub const TIER2_SYNCMER_MIN_COV_PCT: u8 = 60;

/// Minimum template residue length eligible for Tier-2 Syncmer fallback.
pub const MIN_TIER2_SYNCMER_QUERY_LEN: usize = 16;

/// Maximum template residue length eligible for Tier-2 Syncmer fallback on `ComputeLane::FastInteractive`
/// (zero silent sequence truncation; longer chains degrade cleanly to Tier 3).
pub const MAX_TIER2_SYNCMER_QUERY_LEN: usize = 4_096;

/// Hard per-batch ceiling on unique sequences executing Tier-2 Syncmer probes on `FastInteractive`.
pub const MAX_TIER2_SYNCMER_PROBES_PER_BATCH: usize = 8;

/// Maximum Smith–Waterman traceback cell budget (`(L + 1) * (centroid_len + 1)`) for non-identical
/// Tier-1 centroid alignment (`16 MiB` trace cap); exact `residues == centroid` runs in $O(L)$ with `0` DP.
pub const MAX_TIER1_CENTROID_DP_CELLS: usize = 16_777_216;

/// Closed 1-byte provenance tier for a synthesized `pdb70` template profile (`INV-CF-PDB70-3TIER-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TemplateProfileTier {
    /// Tier 1: $O(1)$ read-only `.p3djoin` `UniRef30` cluster profile.
    P3dJoinCluster = 1,
    /// Tier 2: Bounded 1-pass Syncmer fallback profile.
    SyncmerFallback = 2,
    /// Tier 3: Single-sequence (`NEFF = 1.0`) raw empirical `.hhm` fallback.
    OrphanSingleSeq = 3,
}

const _: () = assert!(core::mem::size_of::<TemplateProfileTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TemplateProfileTier>>() == 1);

/// Per-tier template chain emission counts reported on `ColabFoldTemplateArchive`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TemplateProfileTierCounts {
    pub tier1_p3djoin: usize,
    pub tier2_syncmer: usize,
    pub tier3_orphan: usize,
}

impl TemplateProfileTierCounts {
    #[inline]
    #[must_use]
    pub const fn total(&self) -> usize {
        self.tier1_p3djoin
            .saturating_add(self.tier2_syncmer)
            .saturating_add(self.tier3_orphan)
    }

    #[inline]
    fn record(&mut self, tier: TemplateProfileTier) {
        match tier {
            TemplateProfileTier::P3dJoinCluster => {
                self.tier1_p3djoin = self.tier1_p3djoin.saturating_add(1);
            }
            TemplateProfileTier::SyncmerFallback => {
                self.tier2_syncmer = self.tier2_syncmer.saturating_add(1);
            }
            TemplateProfileTier::OrphanSingleSeq => {
                self.tier3_orphan = self.tier3_orphan.saturating_add(1);
            }
        }
    }
}

/// Cohesive borrowed sequence-vault context for on-the-fly template profile synthesis.
pub struct TemplateProfileContext<'a, S: VaultStorage> {
    pub reader: Option<&'a VaultReader<S>>,
    pub p3d_join: Option<&'a P3dJoinIndex>,
    pub universe_mask: Option<&'a RoaringBitmap>,
}

impl<S: VaultStorage> Copy for TemplateProfileContext<'_, S> {}

impl<S: VaultStorage> Clone for TemplateProfileContext<'_, S> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: VaultStorage> TemplateProfileContext<'_, S> {
    /// Empty context used by standalone `.p3d`-only callers (always synthesizes Tier-3 BLOSUM62 profiles + real 3D DSSP).
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            reader: None,
            p3d_join: None,
            universe_mask: None,
        }
    }
}

/// Healthy `.p3d` chain retained from `<pdb4_lower>.cif` formatting for 1:1 `pdb70` profile emission.
#[derive(Clone, Debug)]
pub(super) struct EmittedTemplateChain {
    pub(super) pdb_code: [u8; 4],
    pub(super) chain_label: String,
    pub(super) chain: ResolvedP3dChain,
}

impl EmittedTemplateChain {
    /// Canonical case-preserved `pdb70` key (`<pdb4_lower>_<chain_label>`).
    #[must_use]
    pub(super) fn profile_key(&self) -> String {
        let pdb_lower = core::str::from_utf8(&self.pdb_code).unwrap_or("tmpl");
        format!("{pdb_lower}_{}", self.chain_label)
    }
}

/// Materialized 4-file `pdb70` `HHsearch` database bundle + per-tier counts.
#[derive(Clone, Debug, Default)]
pub(super) struct Pdb70FfindexBundle {
    files: Pdb70FfindexFiles,
    pub(super) tier_counts: TemplateProfileTierCounts,
}

impl Pdb70FfindexBundle {
    /// Total uncompressed bytes across all 4 `pdb70_*.ff*` archive entries.
    #[inline]
    #[must_use]
    pub(super) fn total_bytes(&self) -> usize {
        self.files.total_bytes()
    }

    /// Returns the 4 canonical `pdb70` `TarArchiveEntry` slices for POSIX USTAR packing
    /// (`pdb70_{a3m,hhm}.ff{data,index}`; omits `pdb70_cs219.ff*` because stock `colabfold.py`
    /// unconditionally runs `os.symlink("pdb70_a3m.ffindex", "pdb70_cs219.ffindex")` and creates
    /// an empty `pdb70_cs219.ffdata`).
    #[must_use]
    pub(super) fn tar_entries(&self) -> [TarArchiveEntry<'_>; 4] {
        [
            TarArchiveEntry {
                filename: "pdb70_a3m.ffdata",
                payload: self.files.a3m_ffdata.as_slice(),
            },
            TarArchiveEntry {
                filename: "pdb70_a3m.ffindex",
                payload: self.files.a3m_ffindex.as_slice(),
            },
            TarArchiveEntry {
                filename: "pdb70_hhm.ffdata",
                payload: self.files.hhm_ffdata.as_slice(),
            },
            TarArchiveEntry {
                filename: "pdb70_hhm.ffindex",
                payload: self.files.hhm_ffindex.as_slice(),
            },
        ]
    }
}

/// Deduplicated sequence group sharing homolog retrieval, projection, and profile emission math
/// across identical homomeric chains while keeping per-chain 3D DSSP independent.
struct UniqueTemplateSeqGroup {
    canonical_key: String,
    representative_idx: usize,
    chain_indices: Vec<usize>,
    p3d_chain_ids: Vec<P3dChainId>,
}

enum Tier1PhaseOutcome {
    Resolved(Box<FlatProjectedMsa>),
    MissEligibleForTier2,
    DegradeToTier3,
}

struct ResolvedGroupProfile {
    tier: TemplateProfileTier,
    msa: FlatProjectedMsa,
    profile: ComputedHmmProfile,
}

/// Cohesive parameter descriptor for sequential single-cluster member projection.
struct ClusterMemberProjectionSpec<'a> {
    cluster_id: ClusterId,
    meta: &'a RawClusterMeta,
    centroid_profile: &'a CentroidProfile,
    template_residues: &'a [Residue],
    q_to_c: &'a SequenceDelta,
    selected_raw_ids: &'a [u32],
    max_homologs: usize,
}

fn group_emitted_chains_by_sequence(
    chains: &[EmittedTemplateChain],
) -> Vec<UniqueTemplateSeqGroup> {
    let mut groups: Vec<UniqueTemplateSeqGroup> = Vec::with_capacity(chains.len());
    let mut buckets: HashMap<(SeqHash64, usize), Vec<usize>> = HashMap::with_capacity(chains.len());

    for (idx, item) in chains.iter().enumerate() {
        let key = item.profile_key();
        let hash = SeqHash64::compute(&item.chain.residues);
        let bucket_key = (hash, item.chain.residues.len());
        let existing_group = buckets.get(&bucket_key).and_then(|cand_groups| {
            cand_groups.iter().copied().find(|&g_idx| {
                let rep = &chains[groups[g_idx].representative_idx].chain.residues;
                rep.as_slice() == item.chain.residues.as_slice()
            })
        });
        if let Some(g_idx) = existing_group {
            let grp = &mut groups[g_idx];
            if key.as_bytes() < grp.canonical_key.as_bytes() {
                grp.canonical_key = key;
            }
            grp.chain_indices.push(idx);
            if !grp.p3d_chain_ids.contains(&item.chain.chain_id) {
                grp.p3d_chain_ids.push(item.chain.chain_id);
            }
        } else {
            let g_idx = groups.len();
            groups.push(UniqueTemplateSeqGroup {
                canonical_key: key,
                representative_idx: idx,
                chain_indices: vec![idx],
                p3d_chain_ids: vec![item.chain.chain_id],
            });
            buckets.entry(bucket_key).or_default().push(g_idx);
        }
    }

    groups.sort_unstable_by(|a, b| a.canonical_key.as_bytes().cmp(b.canonical_key.as_bytes()));
    groups
}

/// Selects up to `quota` diverse member `SeqId`s from `cluster_id`, respecting `universe_mask`.
fn select_cluster_member_ids<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    meta: &RawClusterMeta,
    quota: usize,
    universe_mask: Option<&RoaringBitmap>,
) -> Vec<u32> {
    if quota == 0 || meta.member_count == 0 {
        return Vec::new();
    }
    if let Some(mask) = universe_mask {
        let start = meta.first_seq_id;
        let end = start.saturating_add(meta.member_count);
        let allowed: Vec<u32> = mask.range(start..end).collect();
        return select_strided_slice_ids(&allowed, quota);
    }
    let empty_bm = RoaringBitmap::new();
    select_coverage_aware_range_ids(reader, cluster_id, meta, 100, quota, &empty_bm)
}

/// Sequentially projects `spec.selected_raw_ids` from `spec.cluster_id` onto `spec.template_residues`
/// using precomputed `spec.q_to_c`, appending qualifying (`>= 20%` ID, `>= 50%` cov) non-duplicate
/// rows into `msa`. Fail-soft on `.pvpack` / member decode errors.
fn project_cluster_members_into_msa<S: VaultStorage>(
    reader: &VaultReader<S>,
    spec: &ClusterMemberProjectionSpec<'_>,
    msa: &mut FlatProjectedMsa,
) {
    if spec.selected_raw_ids.is_empty() || msa.homolog_count() >= spec.max_homologs {
        return;
    }
    let block_bytes =
        if spec.selected_raw_ids.len() == 1 && spec.selected_raw_ids[0] == spec.meta.first_seq_id {
            bytes::Bytes::new()
        } else {
            let Some(extent) = spec.meta.delta_extent() else {
                return;
            };
            let Ok(bytes) = reader.storage().fetch_extent(extent) else {
                return;
            };
            bytes
        };

    let tctx = TransitiveQueryContext {
        cluster_id: spec.cluster_id,
        meta: spec.meta,
        profile: spec.centroid_profile,
        query: spec.template_residues,
        q_to_c: spec.q_to_c,
        block_bytes: &block_bytes,
    };
    let template_len = spec.template_residues.len();
    let mut scratch_row = Vec::with_capacity(template_len.saturating_add(32));

    for &raw_id in spec.selected_raw_ids {
        if msa.homolog_count() >= spec.max_homologs {
            break;
        }
        let Some(seq_id) = SeqId::new(raw_id) else {
            continue;
        };
        scratch_row.clear();
        let Ok((_, raw_span)) =
            reader.project_member_to_query_a3m_into(&tctx, seq_id, None, &mut scratch_row)
        else {
            continue;
        };
        let _ = clip_a3m_terminal_target_overhangs_in_place(
            &mut scratch_row,
            0,
            template_len,
            raw_span,
        );
        let metrics = compute_projected_a3m_metrics_ascii(&msa.master_seq, &scratch_row, None);
        if metrics.qid < TEMPLATE_HOMOLOG_MIN_PCT_ID || metrics.qcov < TEMPLATE_HOMOLOG_MIN_COV_PCT
        {
            continue;
        }
        let seq_len = reader.seq_entry(seq_id).map_or(0, |e| e.seq_len);
        let header = reader.format_member_a3m_header_with_span(
            seq_id,
            seq_len,
            EmittedRowSpan::full_length(seq_len),
            MsaHeaderFormat::AccessionOnly,
        );
        let _ = msa.push_projected_homolog(header.as_bytes(), &scratch_row);
    }
}

fn identity_sequence_delta(len: usize) -> SequenceDelta {
    let mut ops = Vec::with_capacity(len.div_ceil(usize::from(u16::MAX)).max(1));
    let mut rem = len;
    while rem > 0 {
        let chunk = u16::try_from(rem.min(usize::from(u16::MAX))).unwrap_or(u16::MAX);
        if let Some(nz) = NonZeroU16::new(chunk) {
            ops.push(DeltaOp::Match { len: nz });
        }
        rem -= usize::from(chunk);
    }
    SequenceDelta { start_pos: 0, ops }
}

/// Attempts Tier-1 read-only `.p3djoin` cluster profile synthesis for a unique sequence group.
fn try_tier1_p3djoin_for_group<S: VaultStorage>(
    group: &UniqueTemplateSeqGroup,
    template_residues: &[Residue],
    ctx: TemplateProfileContext<'_, S>,
    dp_cell_cap: usize,
) -> Tier1PhaseOutcome {
    let (Some(reader), Some(p3d_join)) = (ctx.reader, ctx.p3d_join) else {
        return Tier1PhaseOutcome::MissEligibleForTier2;
    };
    let view = reader.index_view();

    let mut matched_cluster: Option<(ClusterId, RawClusterMeta)> = None;
    for &p3d_cid in &group.p3d_chain_ids {
        let Some(seq_id) = p3d_join.seq_id_for_chain(p3d_cid) else {
            continue;
        };
        if let Some(mask) = ctx.universe_mask
            && !mask.contains(seq_id.get())
        {
            continue;
        }
        if let Some(cid) = view.cluster_id_for_seq(seq_id)
            && let Some(meta) = view.cluster_meta(cid)
        {
            matched_cluster = Some((cid, meta));
            break;
        }
    }

    let Some((cluster_id, meta)) = matched_cluster else {
        return Tier1PhaseOutcome::MissEligibleForTier2;
    };
    if meta.member_count <= 1 {
        return Tier1PhaseOutcome::MissEligibleForTier2;
    }

    let Ok(centroid_profile) = reader.unpack_centroid_profile(cluster_id) else {
        return Tier1PhaseOutcome::MissEligibleForTier2;
    };
    let q_to_c = if template_residues == centroid_profile.residues.as_slice() {
        // O(L) zero-DP exact identity fast path for arbitrary L.
        identity_sequence_delta(template_residues.len())
    } else {
        let dp_cells = template_residues
            .len()
            .saturating_add(1)
            .saturating_mul(centroid_profile.residues.len().saturating_add(1));
        if dp_cells > dp_cell_cap {
            return Tier1PhaseOutcome::DegradeToTier3;
        }
        with_tls_aligner_scratch(|scratch| {
            align_query_to_centroid_with_seq_options(
                template_residues,
                &centroid_profile.residues,
                SeqAlignmentOptions {
                    min_pct_id: 0,
                    min_score: i32::MIN,
                    comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: Some(&centroid_profile.entropy_bins),
                    precomputed_comp_bias: None,
                },
                scratch,
            )
            .map_or_else(
                || {
                    align_query_to_centroid(template_residues, &centroid_profile.residues)
                        .query_to_centroid
                },
                |aln| aln.query_to_centroid,
            )
        })
    };

    let selected = select_cluster_member_ids(
        reader,
        cluster_id,
        &meta,
        TEMPLATE_PROFILE_MAX_HOMOLOGS.saturating_add(1),
        ctx.universe_mask,
    );
    let mut msa = FlatProjectedMsa::new_master(template_residues, TEMPLATE_PROFILE_MAX_HOMOLOGS);
    let spec = ClusterMemberProjectionSpec {
        cluster_id,
        meta: &meta,
        centroid_profile: &centroid_profile,
        template_residues,
        q_to_c: &q_to_c,
        selected_raw_ids: &selected,
        max_homologs: TEMPLATE_PROFILE_MAX_HOMOLOGS,
    };
    project_cluster_members_into_msa(reader, &spec, &mut msa);

    if msa.homolog_count() > 0 {
        Tier1PhaseOutcome::Resolved(Box::new(msa))
    } else {
        Tier1PhaseOutcome::MissEligibleForTier2
    }
}

struct Tier2ClusterHit {
    cluster_id: ClusterId,
    meta: RawClusterMeta,
    score: i32,
    pct_id_aligned: u8,
    query_to_centroid: SequenceDelta,
}

struct Tier2ShortlistEvalCtx<'a> {
    template_residues: &'a [Residue],
    comp_bias: &'a [i8],
    centroid_arena: &'a [u8],
    q_len_u16: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
}

fn evaluate_tier2_centroid_candidate(
    ctx: &Tier2ShortlistEvalCtx<'_>,
    cid: ClusterId,
    meta: RawClusterMeta,
    scratch: &mut pvault_core::search::AlignerScratch,
) -> Option<Tier2ClusterHit> {
    let len = ctx.template_residues.len();
    let c_len = usize::from(meta.centroid_len);
    if c_len == 0 || len.saturating_mul(c_len) > MAX_TIER1_CENTROID_DP_CELLS {
        return None;
    }
    let off = usize::try_from(meta.centroid_data_offset).unwrap_or(usize::MAX);
    let aa_bytes = packed_5bit_byte_len(c_len);
    let slice = off
        .checked_add(aa_bytes)
        .and_then(|end| ctx.centroid_arena.get(off..end))?;
    if !unpack_residues_5bit_into(slice, c_len, &mut scratch.target_aa) {
        return None;
    }
    let aln = align_query_local_sw_scratch_target(
        ctx.template_residues,
        SeqLocalCentroidSpec {
            opts: SeqAlignmentOptions {
                min_pct_id: TIER2_SYNCMER_MIN_PCT_ID,
                min_score: 20,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: None,
                precomputed_comp_bias: Some(ctx.comp_bias),
            },
            pass1_profile: None,
            target_comp_bias: TargetCompBiasMode::Disabled,
        },
        scratch,
    )?;
    if aln.score <= 0
        || aln.pct_id_aligned < TIER2_SYNCMER_MIN_PCT_ID
        || aln.cov_query < TIER2_SYNCMER_MIN_COV_PCT
    {
        return None;
    }
    let ka = compute_karlin_altschul_stats_with_num_seqs(
        aln.score,
        ctx.q_len_u16,
        meta.centroid_len,
        ctx.db_total_residues,
        ctx.db_num_seqs,
    );
    if ka.e_value > TIER2_SYNCMER_MAX_E_VALUE {
        return None;
    }
    Some(Tier2ClusterHit {
        cluster_id: cid,
        meta,
        score: aln.score,
        pct_id_aligned: aln.pct_id_aligned,
        query_to_centroid: aln.query_to_centroid,
    })
}

fn shortlist_tier2_syncmer_hits<S: VaultStorage>(
    reader: &VaultReader<S>,
    template_residues: &[Residue],
    universe_mask: Option<&RoaringBitmap>,
) -> Vec<Tier2ClusterHit> {
    let view = reader.index_view();
    let Some(syncmer_view) = view.syncmer_index() else {
        return Vec::new();
    };
    let len = template_residues.len();
    let total_clusters = view.num_clusters();
    if total_clusters == 0 {
        return Vec::new();
    }

    let candidates: Vec<usize> = if let Some(shortlist) = query_syncmer_shortlist_with_bounds(
        syncmer_view,
        template_residues,
        &view,
        universe_mask,
        homolog_centroid_len_bounds(len),
        TIER2_SYNCMER_SHORTLIST_CAP,
    ) {
        shortlist
    } else if total_clusters <= TIER2_SYNCMER_SHORTLIST_CAP {
        (0..total_clusters).collect()
    } else {
        return Vec::new();
    };
    if candidates.is_empty() {
        return Vec::new();
    }

    let search_space = view.centroid_search_space().clamped_for_ka();
    let mut comp_bias_buf = Vec::with_capacity(len);
    compute_local_composition_bias(template_residues, &mut comp_bias_buf);
    let eval_ctx = Tier2ShortlistEvalCtx {
        template_residues,
        comp_bias: &comp_bias_buf,
        centroid_arena: view.centroid_arena(),
        q_len_u16: u16::try_from(len).unwrap_or(u16::MAX),
        db_total_residues: search_space.total_residues,
        db_num_seqs: search_space.num_clusters,
    };

    let mut hits = Vec::with_capacity(candidates.len().min(8));
    with_tls_aligner_scratch(|scratch| {
        for c_idx in candidates {
            let Ok(raw_cid) = u32::try_from(c_idx) else {
                continue;
            };
            let Some(cid) = ClusterId::new(raw_cid) else {
                continue;
            };
            let Some(meta) = view.cluster_meta(cid) else {
                continue;
            };
            if let Some(mask) = universe_mask {
                let start = meta.first_seq_id;
                let end = start.saturating_add(meta.member_count);
                if mask.range(start..end).next().is_none() {
                    continue;
                }
            }
            if let Some(hit) = evaluate_tier2_centroid_candidate(&eval_ctx, cid, meta, scratch) {
                hits.push(hit);
            }
        }
    });

    hits.sort_unstable_by_key(|h| {
        (
            Reverse(h.score),
            Reverse(h.pct_id_aligned),
            h.cluster_id.get(),
        )
    });
    hits.truncate(TIER2_SYNCMER_MAX_CLUSTERS);
    hits
}

/// Attempts bounded 1-pass Syncmer fallback (Tier 2) for a single unique template sequence.
fn try_tier2_syncmer_for_sequence<S: VaultStorage>(
    reader: &VaultReader<S>,
    template_residues: &[Residue],
    universe_mask: Option<&RoaringBitmap>,
) -> Option<FlatProjectedMsa> {
    let len = template_residues.len();
    if !(MIN_TIER2_SYNCMER_QUERY_LEN..=MAX_TIER2_SYNCMER_QUERY_LEN).contains(&len) {
        return None;
    }

    let hits = shortlist_tier2_syncmer_hits(reader, template_residues, universe_mask);
    if hits.is_empty() {
        return None;
    }

    let capacities: Vec<usize> = hits
        .iter()
        .map(|h| (h.meta.member_count as usize).min(TEMPLATE_PROFILE_MAX_HOMOLOGS))
        .collect();
    let quotas = compute_stratified_cluster_quotas(&capacities, TEMPLATE_PROFILE_MAX_HOMOLOGS);
    let mut msa = FlatProjectedMsa::new_master(template_residues, TEMPLATE_PROFILE_MAX_HOMOLOGS);
    for (hit, quota) in hits.into_iter().zip(quotas) {
        if quota == 0 || msa.homolog_count() >= TEMPLATE_PROFILE_MAX_HOMOLOGS {
            continue;
        }
        let Ok(centroid_profile) = reader.unpack_centroid_profile(hit.cluster_id) else {
            continue;
        };
        let selected = select_cluster_member_ids(
            reader,
            hit.cluster_id,
            &hit.meta,
            quota.saturating_add(1),
            universe_mask,
        );
        let spec = ClusterMemberProjectionSpec {
            cluster_id: hit.cluster_id,
            meta: &hit.meta,
            centroid_profile: &centroid_profile,
            template_residues,
            q_to_c: &hit.query_to_centroid,
            selected_raw_ids: &selected,
            max_homologs: TEMPLATE_PROFILE_MAX_HOMOLOGS,
        };
        project_cluster_members_into_msa(reader, &spec, &mut msa);
    }

    (msa.homolog_count() > 0).then_some(msa)
}

/// Lock-free cooperative byte budget bounding retained memory across parallel `.cif` and `pdb70`
/// formatting tasks (`INV-CF-PDB70-CAP-5`).
///
/// Any worker whose formatted payload would push retained bytes above `limit` immediately drops its
/// buffer and trips `exceeded`, causing unstarted tasks to bail before decoding or formatting.
pub(super) struct CooperativeByteBudget {
    limit: usize,
    used: AtomicUsize,
    exceeded: AtomicBool,
}

impl CooperativeByteBudget {
    #[inline]
    #[must_use]
    pub(super) const fn new(limit: usize) -> Self {
        Self {
            limit,
            used: AtomicUsize::new(0),
            exceeded: AtomicBool::new(false),
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn is_exceeded(&self) -> bool {
        self.exceeded.load(Ordering::Relaxed)
    }

    /// Atomically reserves `bytes` against `self.limit` without integer wraparound.
    /// Returns `false` and trips `exceeded` when the reservation would breach `self.limit`.
    #[inline]
    #[must_use]
    pub(super) fn try_reserve(&self, bytes: usize) -> bool {
        let mut cur = self.used.load(Ordering::Relaxed);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                self.exceeded.store(true, Ordering::Relaxed);
                return false;
            };
            if next > self.limit {
                self.exceeded.store(true, Ordering::Relaxed);
                return false;
            }
            match self
                .used
                .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn used_bytes(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }
}

/// Cohesive bounds struct allowing deterministic unit tests to exercise DP-cell & Tier-2 probe limits.
#[derive(Copy, Clone, Debug)]
pub(super) struct Pdb70SynthesisBounds {
    pub(super) max_tier2_probes: usize,
    pub(super) max_tier1_dp_cells: usize,
    pub(super) max_remaining_bytes: usize,
    pub(super) total_cap_bytes: usize,
}

fn run_phase_b_tier2_fallbacks<S: VaultStorage>(
    chains: &[EmittedTemplateChain],
    unique_groups: &[UniqueTemplateSeqGroup],
    tier1_outcomes: Vec<Tier1PhaseOutcome>,
    ctx: TemplateProfileContext<'_, S>,
    max_tier2_probes: usize,
) -> Vec<(TemplateProfileTier, FlatProjectedMsa)> {
    let mut resolved = Vec::with_capacity(unique_groups.len());
    let mut tier2_probes_used = 0usize;

    for (grp, outcome) in unique_groups.iter().zip(tier1_outcomes) {
        let rep_residues = &chains[grp.representative_idx].chain.residues;
        match outcome {
            Tier1PhaseOutcome::Resolved(msa) => {
                resolved.push((TemplateProfileTier::P3dJoinCluster, *msa));
            }
            Tier1PhaseOutcome::MissEligibleForTier2 => {
                let can_probe = ctx.reader.is_some()
                    && tier2_probes_used < max_tier2_probes
                    && (MIN_TIER2_SYNCMER_QUERY_LEN..=MAX_TIER2_SYNCMER_QUERY_LEN)
                        .contains(&rep_residues.len());
                if can_probe
                    && let Some(reader) = ctx.reader
                    && reader.index_view().syncmer_index().is_some()
                {
                    tier2_probes_used += 1;
                    if let Some(msa) =
                        try_tier2_syncmer_for_sequence(reader, rep_residues, ctx.universe_mask)
                    {
                        resolved.push((TemplateProfileTier::SyncmerFallback, msa));
                        continue;
                    }
                }
                resolved.push((
                    TemplateProfileTier::OrphanSingleSeq,
                    FlatProjectedMsa::new_master(rep_residues, 0),
                ));
            }
            Tier1PhaseOutcome::DegradeToTier3 => {
                resolved.push((
                    TemplateProfileTier::OrphanSingleSeq,
                    FlatProjectedMsa::new_master(rep_residues, 0),
                ));
            }
        }
    }
    resolved
}

fn format_emitted_chain_entry(
    item: &EmittedTemplateChain,
    gp: &ResolvedGroupProfile,
    dssp: &TemplateDsspTrack,
) -> SynthesizedPdb70Entry {
    let key = item.profile_key();
    let a3m_bytes = format_template_a3m(&key, &gp.msa, dssp);
    let hhm_bytes = format_template_hhm(&key, &item.chain.description, &gp.msa, dssp, &gp.profile);
    SynthesizedPdb70Entry {
        key,
        a3m_bytes,
        hhm_bytes,
    }
}

fn format_emitted_chain_entry_bounded(
    item: &EmittedTemplateChain,
    gp: &ResolvedGroupProfile,
    dssp: &TemplateDsspTrack,
    budget: &CooperativeByteBudget,
) -> Option<SynthesizedPdb70Entry> {
    if budget.is_exceeded() {
        return None;
    }
    let entry = format_emitted_chain_entry(item, gp, dssp);
    let data_bytes = entry
        .a3m_bytes
        .len()
        .saturating_add(entry.hhm_bytes.len())
        .saturating_add(2);
    if !budget.try_reserve(data_bytes) {
        return None;
    }
    Some(entry)
}

fn run_phase_c_format_entries(
    chains: &[EmittedTemplateChain],
    unique_groups: &[UniqueTemplateSeqGroup],
    resolved_msas: Vec<(TemplateProfileTier, FlatProjectedMsa)>,
    dssp_tracks: &[TemplateDsspTrack],
    bounds: Pdb70SynthesisBounds,
) -> anyhow::Result<(Vec<SynthesizedPdb70Entry>, TemplateProfileTierCounts)> {
    let group_profiles: Vec<ResolvedGroupProfile> = if resolved_msas.len() > 1 {
        resolved_msas
            .into_par_iter()
            .map(|(tier, msa)| {
                let profile = compute_hmm_profile(&msa);
                ResolvedGroupProfile { tier, msa, profile }
            })
            .collect()
    } else {
        resolved_msas
            .into_iter()
            .map(|(tier, msa)| {
                let profile = compute_hmm_profile(&msa);
                ResolvedGroupProfile { tier, msa, profile }
            })
            .collect()
    };

    let mut chain_to_group = vec![0usize; chains.len()];
    let mut tier_counts = TemplateProfileTierCounts::default();
    for (g_idx, grp) in unique_groups.iter().enumerate() {
        let tier = group_profiles[g_idx].tier;
        for &c_idx in &grp.chain_indices {
            chain_to_group[c_idx] = g_idx;
            tier_counts.record(tier);
        }
    }

    let budget = CooperativeByteBudget::new(bounds.max_remaining_bytes);
    let raw_entries: Vec<Option<SynthesizedPdb70Entry>> = if chains.len() > 1 {
        (0..chains.len())
            .into_par_iter()
            .map(|c_idx| {
                format_emitted_chain_entry_bounded(
                    &chains[c_idx],
                    &group_profiles[chain_to_group[c_idx]],
                    &dssp_tracks[c_idx],
                    &budget,
                )
            })
            .collect()
    } else {
        (0..chains.len())
            .map(|c_idx| {
                format_emitted_chain_entry_bounded(
                    &chains[c_idx],
                    &group_profiles[chain_to_group[c_idx]],
                    &dssp_tracks[c_idx],
                    &budget,
                )
            })
            .collect()
    };

    if budget.is_exceeded() {
        anyhow::bail!(
            "ColabFold template batch uncompressed payload (>.cif + pdb70 > {} remaining bytes) exceeds maximum of {} bytes",
            bounds.max_remaining_bytes,
            bounds.total_cap_bytes
        );
    }

    let entries: Vec<SynthesizedPdb70Entry> = raw_entries.into_iter().flatten().collect();
    Ok((entries, tier_counts))
}

/// Synthesizes all 4 `pdb70_{a3m,hhm}.ff{data,index}` database files on the fly for the
/// emitted template chains in 3 non-nested Rayon phases (`INV-CF-PDB70-RAYON-NO-NEST-3`).
pub(super) fn synthesize_pdb70_ffindex_bundle<S: VaultStorage>(
    chains: &[EmittedTemplateChain],
    ctx: TemplateProfileContext<'_, S>,
    bounds: Pdb70SynthesisBounds,
) -> anyhow::Result<Pdb70FfindexBundle> {
    if chains.is_empty() {
        return Ok(Pdb70FfindexBundle::default());
    }

    let unique_groups = group_emitted_chains_by_sequence(chains);

    // Phase A: Single outer par_iter over per-chain 3D DSSP and per-unique-sequence Tier-1 p3djoin.
    let dssp_tracks: Vec<TemplateDsspTrack> = if chains.len() > 1 {
        chains
            .par_iter()
            .map(|c| {
                TemplateDsspTrack::from_torsion_frame(&c.chain.ensemble.state0, &c.chain.residues)
            })
            .collect()
    } else {
        chains
            .iter()
            .map(|c| {
                TemplateDsspTrack::from_torsion_frame(&c.chain.ensemble.state0, &c.chain.residues)
            })
            .collect()
    };

    let tier1_outcomes: Vec<Tier1PhaseOutcome> = if unique_groups.len() > 1 {
        unique_groups
            .par_iter()
            .map(|grp| {
                try_tier1_p3djoin_for_group(
                    grp,
                    &chains[grp.representative_idx].chain.residues,
                    ctx,
                    bounds.max_tier1_dp_cells,
                )
            })
            .collect()
    } else {
        unique_groups
            .iter()
            .map(|grp| {
                try_tier1_p3djoin_for_group(
                    grp,
                    &chains[grp.representative_idx].chain.residues,
                    ctx,
                    bounds.max_tier1_dp_cells,
                )
            })
            .collect()
    };

    // Phase B: Sequential bounded Tier-2 Syncmer probes (<= max_tier2_probes) so search uses Rayon cleanly.
    let resolved_msas = run_phase_b_tier2_fallbacks(
        chains,
        &unique_groups,
        tier1_outcomes,
        ctx,
        bounds.max_tier2_probes,
    );

    // Phase C: Single outer par_iter computing per-unique-sequence HMM profiles, then byte-capped per-chain formatting.
    let (mut entries, tier_counts) =
        run_phase_c_format_entries(chains, &unique_groups, resolved_msas, &dssp_tracks, bounds)?;

    let files = build_sorted_ffindex_files(
        &mut entries,
        bounds.max_remaining_bytes,
        bounds.total_cap_bytes,
    )?;

    Ok(Pdb70FfindexBundle { files, tier_counts })
}

#[cfg(test)]
mod search_space_tests {
    use crate::reader::search::{HomologSearchParams, VaultSearchExt};
    use pvault_core::search::{HomologSearchPassMode, compute_karlin_altschul_stats_with_num_seqs};
    use pvault_core::types::{Residue, TopologyMode};
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use std::fmt::Write as _;
    use std::io::Cursor;

    #[test]
    fn hhsearch_db_centroid_search_space_matches_homolog_context_and_excludes_non_centroid_members()
    {
        // Build a 1-cluster vault with 10 members (1 centroid + 9 near-identical members)
        // so all-member `header.total_residues` (~900) is ~10x larger than centroid residues (~90).
        let base_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH";
        let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID FAM_TEST\n#=GF AC PF99901\n");
        for idx in 0..10usize {
            let mut seq = base_seq.to_owned();
            if idx > 0 {
                let mut bytes = seq.into_bytes();
                bytes[10 + idx] = b'A';
                seq = String::from_utf8(bytes).expect("utf8");
            }
            let _ = writeln!(sto, "SEQ_{idx}/1-{} {seq}", base_seq.len());
        }
        sto.push_str("//\n");

        let dir = tempfile::tempdir().expect("tempdir");
        let vault_path = dir.path().join("hhsearch_space.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("parse stockholm");
        writer.finish(&vault_path).expect("finish vault");

        let reader =
            VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open")).expect("reader");
        let view = reader.index_view();
        let search_space = view.centroid_search_space().clamped_for_ka();

        assert_eq!(search_space.num_clusters, 1);
        assert!(
            search_space.total_residues < view.header().total_residues,
            "centroid_search_space ({}) must be strictly smaller than all-member header.total_residues ({})",
            search_space.total_residues,
            view.header().total_residues
        );

        // Verify exact KA E-value parity with single-vault `HomologSearchContext::new` (`VaultSearchExt`).
        let query: Vec<Residue> = base_seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("res"))
            .collect();
        let params = HomologSearchParams {
            pass_mode: HomologSearchPassMode::SinglePassFast,
            ..HomologSearchParams::default()
        };
        let hits = reader.search_homologous_clusters_with_params(&query, &params);
        assert_eq!(hits.len(), 1);
        let expected_ka = compute_karlin_altschul_stats_with_num_seqs(
            hits[0].alignment_score,
            u16::try_from(query.len()).expect("len"),
            hits[0].centroid_len,
            search_space.total_residues,
            search_space.num_clusters,
        );
        assert_eq!(
            hits[0].e_value.to_bits(),
            expected_ka.e_value.to_bits(),
            "hhsearch_db centroid_search_space must yield bit-identical KA E-value to HomologSearchContext::new"
        );
    }
}
