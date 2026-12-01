//! Production-Parity MSA Profile Extraction with Ekeberg (2013) Sequence Reweighting,
//! Zero-Weight All-Gap Row Exclusion, Strict `has_msa_col` Zeroing, and N-Terminal
//! `SoaBiophysView::has_intact_n_term` Filtering (`INV-TOPO-MSA-PARITY-1`).

use crate::types::{MSA_PROFILE_CHANNELS, MsaExtractMode, N_TERM_INTACT_WINDOW_AA};
use pvault_codec::delta_codec::{
    CENTROID_GAP_BYTE, DeltaDecodeContext, decode_record_to_centroid_columns_with_lut_into,
};
use pvault_core::epistasis::FLAT_MSA_GAP_BYTE;
use pvault_core::search::{EValueThreshold, HomologSearchPassMode};
use pvault_core::types::{
    CentroidCol, ClusterId, ClusterMemberRole, Construct, ConstructPos0, FrameProjection,
    RawClusterMeta, Residue, SeqId,
};
use pvault_query::reader::conservation::compute_ekeberg_weights_and_neff;
use pvault_query::reader::epistasis_pool::POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD;
use pvault_query::reader::search::{CentroidLengthPolicy, HomologSearchParams, VaultSearchExt};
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
/// strictly obeying `INV-TOPO-MSA-PARITY-1` (Ekeberg 2013 sequence weights, positive-weight
/// eligible set `E(c)`, `has_msa_col[c] = (|E(c)| >= 2)`, exact `0.0` zeroing when `!has_msa_col`,
/// and Ekeberg-weighted `gap_frac`).
#[must_use]
pub fn summarize_flat_msa(
    flat_msa: &[u8],
    row_intact_n_term: &[bool],
    n_rows: usize,
    l_cols: usize,
) -> ExtractedMsaProfile {
    let mut profile_f32 = vec![0.0f32; l_cols * MSA_PROFILE_CHANNELS];
    let mut has_msa_col = vec![false; l_cols];

    if n_rows == 0 || l_cols == 0 {
        return ExtractedMsaProfile {
            profile_f32,
            has_msa_col,
            msa_depth: 1,
            n_eff: 1.0,
        };
    }

    // Filter out any zero-canonical-AA rows defensively (preserving Row 0 anchor).
    let mut filtered_msa = Vec::with_capacity(flat_msa.len());
    let mut filtered_intact = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        let row = &flat_msa[r * l_cols..(r + 1) * l_cols];
        if r == 0 || row.iter().any(|&b| b < FLAT_MSA_GAP_BYTE) {
            filtered_msa.extend_from_slice(row);
            filtered_intact.push(row_intact_n_term.get(r).copied().unwrap_or(true));
        }
    }
    let eff_rows = filtered_intact.len();
    let ekeberg = compute_ekeberg_weights_and_neff(&filtered_msa, eff_rows, l_cols);
    let n_eff = if ekeberg.neff.is_finite() && ekeberg.neff >= 1.0 {
        ekeberg.neff
    } else {
        1.0
    };
    let msa_depth = u32::try_from(eff_rows).unwrap_or(u32::MAX).max(1);
    let inv_log2_20 = 1.0f64 / 20.0f64.log2();

    for c in 0..l_cols {
        let require_intact = c < N_TERM_INTACT_WINDOW_AA;
        let mut eligible_count = 0usize;
        let mut eligible_w = 0.0f64;
        let mut non_gap_w = 0.0f64;
        let mut aa_w = [0.0f64; 20];

        for r in 0..eff_rows {
            if require_intact && !filtered_intact[r] {
                continue;
            }
            let w = f64::from(ekeberg.weights.get(r).copied().unwrap_or(0.0));
            if !(w.is_finite() && w > 0.0) {
                continue;
            }
            eligible_count += 1;
            eligible_w += w;
            let b = filtered_msa[r * l_cols + c];
            if b < FLAT_MSA_GAP_BYTE {
                aa_w[usize::from(b)] += w;
                non_gap_w += w;
            }
        }

        // Strict `has_msa_col` zeroing: requires `>= 2` positively weighted rows in `E(c)`.
        if eligible_count < 2 || !eligible_w.is_finite() || eligible_w <= 0.0 {
            continue;
        }
        has_msa_col[c] = true;
        let base = c * MSA_PROFILE_CHANNELS;
        let gap_frac = (1.0 - (non_gap_w / eligible_w)).clamp(0.0, 1.0);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "gap_frac is strictly clamped to [0.0, 1.0] before f32 storage"
        )]
        {
            profile_f32[base + 20] = gap_frac as f32;
        }
        if non_gap_w > 0.0 {
            let inv_ng = 1.0 / non_gap_w;
            let mut entropy_bits = 0.0f64;
            for (a, &w_a) in aa_w.iter().enumerate() {
                if w_a > 0.0 {
                    let p = (w_a * inv_ng).clamp(0.0, 1.0);
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "AA probability p is strictly in [0.0, 1.0] before f32 storage"
                    )]
                    {
                        profile_f32[base + a] = p as f32;
                    }
                    entropy_bits -= p * p.log2();
                }
            }
            let norm_h = (entropy_bits * inv_log2_20).clamp(0.0, 1.0);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "normalized Shannon entropy is strictly clamped to [0.0, 1.0] before f32 storage"
            )]
            {
                profile_f32[base + 21] = norm_h as f32;
            }
        } else {
            // All eligible rows gapped/non-canonical at column `c`: AA freqs = 0, gap = 1, entropy = 1.
            profile_f32[base + 20] = 1.0;
            profile_f32[base + 21] = 1.0;
        }
    }

    ExtractedMsaProfile {
        profile_f32,
        has_msa_col,
        msa_depth,
        n_eff,
    }
}
