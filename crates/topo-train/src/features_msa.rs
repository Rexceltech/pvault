//! Production-Parity MSA Profile Extraction with Ekeberg (2013) Sequence Reweighting,
//! Zero-Weight All-Gap Row Exclusion, Strict `has_msa_col` Zeroing, and N-Terminal
//! `SoaBiophysView::has_intact_n_term` Filtering (`INV-TOPO-MSA-PARITY-1`).

use crate::types::MsaExtractMode;
use pvault_codec::delta_codec::{
    CENTROID_GAP_BYTE, DeltaDecodeContext, decode_record_to_centroid_columns_with_lut_into,
};
use pvault_core::biophysics::pvtopo::types::is_projected_msa_self_copy;
use pvault_core::epistasis::FLAT_MSA_GAP_BYTE;
use pvault_core::search::{EValueThreshold, HomologSearchPassMode};
use pvault_core::types::{
    CentroidCol, ClusterId, ClusterMemberRole, Construct, ConstructPos0, FrameProjection,
    RawClusterMeta, Residue, SeqId,
};
use pvault_query::reader::conservation::compute_ekeberg_weights_and_neff;
use pvault_query::reader::epistasis_pool::POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD;
use pvault_query::reader::search::{CentroidLengthPolicy, HomologSearchParams, VaultSearchExt};
use pvault_query::service::pvtopo::summarize_pvtopo_flat_msa;
use pvault_storage::backend::VaultStorage;
use pvault_storage::reader::VaultReader;
use std::collections::HashSet;

/// Maximum aligned homolog rows (including anchor Row `0`) sampled per protein.
pub const MAX_MSA_SAMPLED_ROWS: usize = 512;

/// Maximum secondary homologous clusters inspected during `PooledPass1` fallback.
const MAX_POOLED_SECONDARY_CLUSTERS: usize = 64;

/// Maximum rows sampled per secondary cluster during `PooledPass1` fallback.
const MAX_ROWS_PER_SECONDARY_CLUSTER: usize = 8;

/// Extracted per-protein 22-channel MSA profile (`INV-TOPO-MSA-PARITY-1`).
#[derive(Clone, Debug)]
pub struct ExtractedMsaProfile {
    /// Flattened row-major `[seq_len * 22]` tensor:
    /// `[0..20]` Ekeberg-weighted AA freqs, `[20]` Ekeberg-weighted gap frac, `[21]` norm entropy.
    /// Exact `0.0` across all 22 channels whenever `!has_msa_col[c]`.
    pub profile_f32: Vec<f32>,
    /// Per-column `has_msa_col` flags (`|E(c)| >= 2` positively weighted rows).
    pub has_msa_col: Vec<bool>,
    /// Total valid positive-weight rows in the MSA matrix (`>= 1`).
    pub msa_depth: u32,
    /// Exact Ekeberg (2013) `80%`-ID effective depth (`>= 1.0`, finite).
    pub n_eff: f32,
}

/// Reusable scratch buffers for flat 1D MSA row accumulation (`INV-TOPO-MSA-PARITY-1`).
struct FlatMsaBuilder {
    l_cols: usize,
    max_rows: usize,
    flat_msa: Vec<u8>,
    row_intact_n_term: Vec<bool>,
    n_rows: usize,
}

impl FlatMsaBuilder {
    fn new(anchor: &[Residue], max_rows: usize) -> Self {
        let l_cols = anchor.len();
        let cap = max_rows.max(1);
        let mut flat_msa = Vec::with_capacity(cap.min(64).saturating_mul(l_cols));
        for &r in anchor {
            let idx = r.as_usize();
            flat_msa.push(if idx < 20 {
                u8::try_from(idx).unwrap_or(FLAT_MSA_GAP_BYTE)
            } else {
                FLAT_MSA_GAP_BYTE
            });
        }
        let mut row_intact_n_term = Vec::with_capacity(cap.min(64));
        row_intact_n_term.push(true);
        Self {
            l_cols,
            max_rows: cap,
            flat_msa,
            row_intact_n_term,
            n_rows: 1,
        }
    }

    /// Appends a projected homolog row ONLY IF it contains `>= 1` canonical `0..20` residue
    /// (dropping all-gap / zero-weight rows prior to Ekeberg weighting, `INV-TOPO-MSA-PARITY-1`).
    fn push_projected_row(&mut self, row: &[u8], intact_n_term: bool) -> bool {
        if self.n_rows >= self.max_rows || row.len() != self.l_cols {
            return false;
        }
        let has_canonical = row.iter().any(|&b| b < FLAT_MSA_GAP_BYTE);
        if !has_canonical {
            return false;
        }
        self.flat_msa.extend_from_slice(row);
        self.row_intact_n_term.push(intact_n_term);
        self.n_rows += 1;
        true
    }
}

/// Extracts the 22-channel MSA profile for `anchor` from `u30_reader`, respecting `mode`,
/// `quarantined_u30_clusters`, `SoaBiophysView::has_intact_n_term`, and `INV-TOPO-MSA-PARITY-1`.
///
/// Caller MUST have already rejected degenerate all-non-canonical anchors (`0` canonical AAs).
#[must_use]
pub fn extract_msa_profile<S: VaultStorage, BH: std::hash::BuildHasher>(
    u30_reader: &VaultReader<S>,
    anchor: &[Residue],
    primary_u30_cid: Option<u32>,
    primary_u30_seq_id: Option<SeqId>,
    quarantined_u30_clusters: &HashSet<u32, BH>,
    mode: MsaExtractMode,
) -> ExtractedMsaProfile {
    let mut builder = FlatMsaBuilder::new(anchor, MAX_MSA_SAMPLED_ROWS);

    if let Some(cid_raw) = primary_u30_cid
        && let Some(cid) = ClusterId::new(cid_raw)
    {
        append_cluster_members_into(
            u30_reader,
            anchor,
            cid,
            primary_u30_seq_id,
            MAX_MSA_SAMPLED_ROWS.saturating_sub(1),
            &mut builder,
        );
    }

    if mode == MsaExtractMode::PooledPass1 && builder.n_rows < MAX_MSA_SAMPLED_ROWS {
        let primary_neff = if builder.n_rows <= 1 {
            1.0
        } else {
            compute_ekeberg_weights_and_neff(&builder.flat_msa, builder.n_rows, builder.l_cols).neff
        };
        if primary_neff < POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD {
            append_pooled_secondary_clusters(
                u30_reader,
                anchor,
                primary_u30_cid,
                quarantined_u30_clusters,
                &mut builder,
            );
        }
    }

    summarize_flat_msa(
        &builder.flat_msa,
        &builder.row_intact_n_term,
        builder.n_rows,
        builder.l_cols,
    )
}

fn append_pooled_secondary_clusters<S: VaultStorage, BH: std::hash::BuildHasher>(
    u30_reader: &VaultReader<S>,
    anchor: &[Residue],
    primary_u30_cid: Option<u32>,
    quarantined_u30_clusters: &HashSet<u32, BH>,
    builder: &mut FlatMsaBuilder,
) {
    let params = HomologSearchParams {
        min_pct_id: 25,
        min_cov: 50,
        max_e_value: EValueThreshold::new(1e-3),
        pass_mode: HomologSearchPassMode::SinglePassFast,
        centroid_len_policy: CentroidLengthPolicy::StrictNativeBounds,
        ..HomologSearchParams::default()
    };
    let hits = u30_reader.search_homologous_clusters_with_params(anchor, &params);
    for hit in hits.into_iter().take(MAX_POOLED_SECONDARY_CLUSTERS) {
        if builder.n_rows >= builder.max_rows {
            break;
        }
        let cid_raw = hit.cluster_id.get();
        if Some(cid_raw) == primary_u30_cid || quarantined_u30_clusters.contains(&cid_raw) {
            continue;
        }
        let quota = MAX_ROWS_PER_SECONDARY_CLUSTER.min(builder.max_rows - builder.n_rows);
        append_cluster_members_into(u30_reader, anchor, hit.cluster_id, None, quota, builder);
    }
}

fn append_cluster_members_into<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor: &[Residue],
    cluster_id: ClusterId,
    skip_seq_id: Option<SeqId>,
    quota: usize,
    builder: &mut FlatMsaBuilder,
) {
    if quota == 0 || builder.n_rows >= builder.max_rows {
        return;
    }
    let view = reader.index_view();
    let Some(meta) = view.cluster_meta(cluster_id) else {
        return;
    };
    let Ok(profile) = reader.unpack_centroid_profile(cluster_id) else {
        return;
    };
    let c_len = profile.residues.len();
    if c_len == 0 {
        return;
    }

    let c_to_q = build_centroid_to_anchor_map(anchor, &profile.residues);
    let soa = view.soa_biophys();
    let sampled = select_intact_prioritized_members(&meta, skip_seq_id, soa.as_ref(), quota);
    if sampled.is_empty() {
        return;
    }

    let block_bytes = if meta.member_count > 1 {
        let Some(extent) = meta.delta_extent() else {
            return;
        };
        let Ok(bytes) = reader.storage().fetch_extent(extent) else {
            return;
        };
        bytes
    } else {
        bytes::Bytes::new()
    };

    let centroid_u8 = pvault_core::simd::residue_slice_as_u8(&profile.residues);
    let mut col_buf = vec![CENTROID_GAP_BYTE; c_len];
    let mut proj_buf = vec![FLAT_MSA_GAP_BYTE; anchor.len()];

    for (raw_id, intact_n) in sampled {
        if builder.n_rows >= builder.max_rows {
            break;
        }
        let Some(seq_id) = SeqId::new(raw_id) else {
            continue;
        };
        let Some((entry, role)) = view.resolve_cluster_member(cluster_id, &meta, seq_id) else {
            continue;
        };
        let decoded_ok = match role {
            ClusterMemberRole::Centroid => {
                col_buf.copy_from_slice(centroid_u8);
                true
            }
            ClusterMemberRole::DeltaRecord { .. } => {
                if let Some(rec) = role.slice_from_block(&block_bytes) {
                    let ctx = DeltaDecodeContext {
                        tables: &view.header().global_rans_cdfs,
                        luts: reader.decode_luts(),
                        centroid: &profile.residues,
                        col_entropy_bins: &profile.entropy_bins,
                        pct_id_to_centroid: entry.pct_id_to_centroid,
                    };
                    decode_record_to_centroid_columns_with_lut_into(&ctx, rec, &mut col_buf).is_ok()
                } else {
                    false
                }
            }
        };
        if !decoded_ok {
            continue;
        }
        proj_buf.fill(FLAT_MSA_GAP_BYTE);
        for (c_col, &aa) in col_buf.iter().enumerate() {
            let q_col = c_to_q[c_col];
            if q_col != u16::MAX && aa < 20 {
                proj_buf[usize::from(q_col)] = aa;
            }
        }
        // Apply identical exact/1-point-mutant self-copy exclusion as production serving
        // (`INV-W1C-TOPO-MSA-PARITY-2`).
        if is_projected_msa_self_copy(anchor, &proj_buf) {
            continue;
        }
        let _ = builder.push_projected_row(&proj_buf, intact_n);
    }
}

/// Projects centroid columns `0..c_len` onto anchor columns `0..anchor.len()` using canonical
/// [`FrameProjection`]. Returns `u16::MAX` for unaligned centroid columns.
fn build_centroid_to_anchor_map(anchor: &[Residue], centroid: &[Residue]) -> Vec<u16> {
    let mut c_to_q = vec![u16::MAX; centroid.len()];
    if anchor == centroid {
        for (idx, slot) in c_to_q.iter_mut().enumerate() {
            if let Ok(q) = u16::try_from(idx) {
                *slot = q;
            }
        }
        return c_to_q;
    }
    let proj = FrameProjection::<Construct, CentroidCol>::build(anchor, centroid);
    for q_idx in 0..anchor.len() {
        if let Some(q0) = ConstructPos0::try_from_usize(q_idx)
            && let Some(c0) = proj.project_0based(q0)
            && let Ok(q_u16) = u16::try_from(q_idx)
            && let Some(slot) = c_to_q.get_mut(usize::from(c0.get()))
        {
            *slot = q_u16;
        }
    }
    c_to_q
}

/// Stride-samples up to `quota` cluster members, prioritizing members with
/// `SoaBiophysView::has_intact_n_term == true` before topping up with non-intact members.
fn select_intact_prioritized_members(
    meta: &RawClusterMeta,
    skip_seq_id: Option<SeqId>,
    soa: Option<&pvault_core::biophysics::SoaBiophysView<'_>>,
    quota: usize,
) -> Vec<(u32, bool)> {
    let total = meta.member_count as usize;
    if total == 0 || quota == 0 {
        return Vec::new();
    }
    let skip_raw = skip_seq_id.map(SeqId::get);
    let start_id = meta.first_seq_id;
    let mut intact_ids = Vec::new();
    let mut trunc_ids = Vec::new();

    // Scan strided if cluster is huge (`> 4096`) to stay O(1) bounded while sampling across diversity.
    let scan_cap = total.min(4_096);
    for slot in 0..scan_cap {
        let rel = if total <= scan_cap {
            slot
        } else {
            (slot * total) / scan_cap
        };
        let Ok(rel_u32) = u32::try_from(rel) else {
            continue;
        };
        let raw_id = start_id.saturating_add(rel_u32);
        if Some(raw_id) == skip_raw {
            continue;
        }
        let is_intact = soa.is_none_or(|s| s.has_intact_n_term(raw_id as usize));
        if is_intact {
            intact_ids.push(raw_id);
        } else {
            trunc_ids.push(raw_id);
        }
    }

    let mut out = Vec::with_capacity(quota.min(intact_ids.len() + trunc_ids.len()));
    stride_append(&intact_ids, true, quota, &mut out);
    let rem = quota.saturating_sub(out.len());
    if rem > 0 {
        stride_append(&trunc_ids, false, rem, &mut out);
    }
    out
}

fn stride_append(ids: &[u32], intact: bool, limit: usize, out: &mut Vec<(u32, bool)>) {
    if ids.is_empty() || limit == 0 {
        return;
    }
    let take = ids.len().min(limit);
    for slot in 0..take {
        let idx = if ids.len() <= take {
            slot
        } else {
            (slot * ids.len()) / take
        };
        out.push((ids[idx], intact));
    }
}

/// Summarizes a validated flat `n_rows × l_cols` MSA matrix into the 22-channel profile tensor
/// strictly obeying `INV-TOPO-MSA-PARITY-1` and `INV-W1C-TOPO-MSA-PARITY-2` by delegating directly
/// to the canonical production summarizer [`summarize_pvtopo_flat_msa`].
#[must_use]
pub fn summarize_flat_msa(
    flat_msa: &[u8],
    row_intact_n_term: &[bool],
    n_rows: usize,
    l_cols: usize,
) -> ExtractedMsaProfile {
    let msa = summarize_pvtopo_flat_msa(flat_msa, row_intact_n_term, n_rows, l_cols);
    ExtractedMsaProfile {
        profile_f32: msa.profile_f32,
        has_msa_col: msa.has_msa_col,
        msa_depth: msa.msa_depth,
        n_eff: msa.n_eff,
    }
}
