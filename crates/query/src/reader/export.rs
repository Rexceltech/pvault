//! Filtered, Column-Sliced, and Query-Projected `.a3m` MSA Export (`pvault_query::reader::export`).

use crate::prosite::PrositePattern;
use crate::reader::lookup::{ColumnConstraint, VaultLookupExt};
use crate::reader::search::VaultSearchExt;
use crate::reader::{CentroidProfile, ClusterFacetFilter, TransitiveQueryContext, VaultReader};
use pvault_codec::delta_codec::{
    DeltaDecodeContext, decode_record_to_a3m_sliced_with_lut_into,
    decode_record_to_a3m_with_lut_into,
};
use pvault_core::search::align_query_to_centroid;
use pvault_core::types::{
    ClusterId, ClusterMemberRole, ColumnWindow, Percentage, RawClusterMeta, Residue, SeqId,
};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use std::num::{NonZeroU8, NonZeroU16, NonZeroU32};

pub use pvault_storage::reader::ClusterSelector;

/// Selects between direct centroid-anchored MSA decoding and transitive query-anchored projection.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum MsaProjectionMode<'a> {
    #[default]
    CentroidAnchored,
    QueryProjected(&'a [Residue]),
}

/// Controls how sequence headers (`>`) are formatted when exporting `.a3m` alignments.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum MsaHeaderFormat {
    #[default]
    OrdinalSeqId,
    /// `>seq_{id}/1-{centroid_len}` (used by MCP `pvault_materialize_msa` when `header_format == "seq_id"`).
    OrdinalSeqIdWithSpan { centroid_len: u16 },
    /// Full `>{accession} {description}` (used by CLI `pvault msa --headers accession`).
    Accession,
    /// Token-only `>{accession}` without description whitespace (used by Web REST `/export-a3m`).
    AccessionOnly,
}

/// Diversity-maximizing (`hhfilter`) and AF-Cluster sub-clade MSA subsampling modes.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MsaSubsamplingMode {
    /// Standard top-$K$ member order.
    #[default]
    TopIdentity,
    /// Greedy `hhfilter`-style maximum-diversity subsampling retaining up to `target_depth`
    /// sequences with pairwise match-column identity `<= max_seq_identity`.
    MaxDiversityHhfilter {
        max_seq_identity: Percentage,
        target_depth: NonZeroU16,
    },
    /// AF-Cluster style phylogenetic sub-clade slicing (`target_clade_idx in 0..num_subclades`)
    /// to expose alternative conformational states across evolutionary lineages.
    SubCladeAfCluster {
        num_subclades: NonZeroU8,
        target_clade_idx: u8,
    },
}

impl MsaSubsamplingMode {
    /// Parses a CLI/API subsampling specification (`"top"`, `"hhfilter"`, `"hhfilter:90:128"`,
    /// `"afcluster:4:0"`, etc.).
    pub fn parse_spec(spec: &str, default_depth: u16) -> anyhow::Result<Self> {
        let trimmed = spec.trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower.is_empty() || lower == "top" || lower == "top_identity" || lower == "none" {
            return Ok(Self::TopIdentity);
        }
        let parts: Vec<&str> = lower.split(':').collect();
        match parts[0] {
            "hhfilter" | "max_diversity" | "diversity" => {
                let max_id = parts
                    .get(1)
                    .and_then(|s| s.parse::<u8>().ok())
                    .unwrap_or(90)
                    .clamp(10, 100);
                let depth = parts
                    .get(2)
                    .and_then(|s| s.parse::<u16>().ok())
                    .unwrap_or(default_depth.max(1))
                    .max(1);
                Ok(Self::MaxDiversityHhfilter {
                    max_seq_identity: Percentage::new(max_id).unwrap_or(Percentage::FULL),
                    target_depth: NonZeroU16::new(depth).unwrap_or(NonZeroU16::MIN),
                })
            }
            "afcluster" | "subclade" => {
                let k = parts
                    .get(1)
                    .and_then(|s| s.parse::<u8>().ok())
                    .unwrap_or(4)
                    .clamp(1, 32);
                let idx = parts.get(2).and_then(|s| s.parse::<u8>().ok()).unwrap_or(0);
                Ok(Self::SubCladeAfCluster {
                    num_subclades: NonZeroU8::new(k).unwrap_or(NonZeroU8::MIN),
                    target_clade_idx: idx % k,
                })
            }
            other => anyhow::bail!(
                "Unknown MSA subsampling mode '{other}' (expected 'top', 'hhfilter[:max_id[:depth]]', or 'afcluster[:k[:clade_idx]]')"
            ),
        }
    }
}

/// Declarative specification for filtered, column-sliced, and optionally query-projected `.a3m` export.
#[derive(Clone, Debug)]
pub struct MsaExportQuery<'a> {
    pub cluster_id: ClusterId,
    pub mode: MsaProjectionMode<'a>,
    pub filter: ClusterFacetFilter<'a>,
    pub prosite_pattern: Option<&'a PrositePattern>,
    pub sdp_constraints: &'a [ColumnConstraint],
    pub cols: Option<ColumnWindow>,
    pub max_rows: Option<NonZeroU32>,
    pub header_format: MsaHeaderFormat,
}

impl Default for MsaExportQuery<'_> {
    fn default() -> Self {
        Self {
            cluster_id: ClusterId::ZERO,
            mode: MsaProjectionMode::CentroidAnchored,
            filter: ClusterFacetFilter::default(),
            prosite_pattern: None,
            sdp_constraints: &[],
            cols: None,
            max_rows: None,
            header_format: MsaHeaderFormat::OrdinalSeqId,
        }
    }
}

/// Single exported `.a3m` row produced by [`VaultReader::export_cluster_a3m`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportedA3mRow {
    pub seq_id: Option<SeqId>,
    pub header: String,
    pub a3m_ascii: Vec<u8>,
}

impl ExportedA3mRow {
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.a3m_ascii).unwrap_or("")
    }
}

/// Bundled cluster block context eliminating `#[allow(clippy::too_many_arguments)]` in `.a3m` export.
pub struct ClusterBlockContext<'a> {
    pub meta: &'a RawClusterMeta,
    pub profile: &'a CentroidProfile,
    pub block_bytes: &'a [u8],
    pub candidate_raw_ids: &'a [u32],
}

pub trait VaultExportExt<S: VaultStorage> {
    fn export_cluster_a3m(&self, query: &MsaExportQuery<'_>)
    -> anyhow::Result<Vec<ExportedA3mRow>>;

    fn export_cluster_a3m_subsampled(
        &self,
        query: &MsaExportQuery<'_>,
        subsampling: MsaSubsamplingMode,
    ) -> anyhow::Result<Vec<ExportedA3mRow>>;

    fn format_member_a3m_header(&self, seq_id: SeqId, header_format: MsaHeaderFormat) -> String;
}

impl<S: VaultStorage> VaultExportExt<S> for VaultReader<S> {
    fn export_cluster_a3m(
        &self,
        query: &MsaExportQuery<'_>,
    ) -> anyhow::Result<Vec<ExportedA3mRow>> {
        self.export_cluster_a3m_subsampled(query, MsaSubsamplingMode::TopIdentity)
    }

    fn export_cluster_a3m_subsampled(
        &self,
        query: &MsaExportQuery<'_>,
        subsampling: MsaSubsamplingMode,
    ) -> anyhow::Result<Vec<ExportedA3mRow>> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(query.cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", query.cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(query.cluster_id)?;

        let mut candidate_raw_ids =
            select_filtered_member_ids(self, query.cluster_id, &meta, query, subsampling)?;
        if let MsaSubsamplingMode::SubCladeAfCluster {
            num_subclades,
            target_clade_idx,
        } = subsampling
            && candidate_raw_ids.len() > 1
        {
            let k = usize::from(num_subclades.get()).max(1);
            let idx = (usize::from(target_clade_idx)) % k;
            let meta_idx = self.metadata();
            let mut tax_cache = pvault_storage::metadata::SeqTaxRankCache::default();
            let seq_dir = view.seq_dir();
            let mut had_centroid = false;

            let mut keyed: Vec<(u64, u32)> = candidate_raw_ids
                .iter()
                .map(|&raw_id| {
                    let pct = if raw_id == meta.first_seq_id {
                        had_centroid = true;
                        100
                    } else {
                        SeqId::new(raw_id)
                            .and_then(|sid| {
                                seq_dir.member_delta_attrs(sid, query.cluster_id, meta.first_seq_id)
                            })
                            .map_or(100, |(_, pct_id, _)| pct_id)
                    };
                    let tax = SeqId::new(raw_id)
                        .and_then(|sid| meta_idx.seq_tax_id_cached(sid, &mut tax_cache))
                        .map_or(0, pvault_core::types::TaxId::get);
                    let key_hi = (u64::from(!pct) << 32) | u64::from(tax);
                    (key_hi, raw_id)
                })
                .collect();

            let total = keyed.len();
            let chunk_size = total.div_ceil(k).max(1);
            let start = (idx * chunk_size).min(total.saturating_sub(1));
            let end = ((idx + 1) * chunk_size).min(total);
            if end < total {
                keyed.select_nth_unstable(end);
            }
            let window = &mut keyed[..end];
            if start > 0 && start < window.len() {
                window.select_nth_unstable(start);
            }
            let clade_slice = &mut window[start..];
            clade_slice.sort_unstable();

            let mut slice: Vec<u32> = clade_slice.iter().map(|&(_, raw_id)| raw_id).collect();
            if had_centroid && !slice.contains(&meta.first_seq_id) {
                slice.insert(0, meta.first_seq_id);
            }
            if let Some(max_r) = query.max_rows {
                slice.truncate(max_r.get() as usize);
            }
            candidate_raw_ids = slice;
        }

        if candidate_raw_ids.is_empty() && matches!(query.mode, MsaProjectionMode::CentroidAnchored)
        {
            return Ok(Vec::new());
        }

        let block_bytes = if candidate_raw_ids.is_empty()
            || (candidate_raw_ids.len() == 1 && candidate_raw_ids[0] == meta.first_seq_id)
        {
            bytes::Bytes::new()
        } else {
            let extent = meta
                .delta_extent()
                .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
            self.storage().fetch_extent(extent)?
        };

        let ctx = ClusterBlockContext {
            meta: &meta,
            profile: &profile,
            block_bytes: &block_bytes,
            candidate_raw_ids: &candidate_raw_ids,
        };

        let rows = match query.mode {
            MsaProjectionMode::CentroidAnchored => {
                export_centroid_anchored_rows(self, &ctx, query.cols, query.header_format)?
            }
            MsaProjectionMode::QueryProjected(q_res) => {
                export_query_projected_rows(self, &ctx, q_res, query.cols, query.header_format)?
            }
        };

        Ok(subsample_exported_a3m_rows(rows, subsampling))
    }

    fn format_member_a3m_header(&self, seq_id: SeqId, header_format: MsaHeaderFormat) -> String {
        match header_format {
            MsaHeaderFormat::OrdinalSeqId => format!("seq_{}", seq_id.get()),
            MsaHeaderFormat::OrdinalSeqIdWithSpan { centroid_len } => {
                format!("seq_{}/1-{centroid_len}", seq_id.get())
            }
            MsaHeaderFormat::Accession => match self.metadata().get_header(seq_id) {
                Ok((acc, desc)) if !desc.is_empty() => format!("{acc} {desc}"),
                Ok((acc, _)) => acc,
                Err(_) => format!("seq_{}", seq_id.get()),
            },
            MsaHeaderFormat::AccessionOnly => self
                .metadata()
                .get_accession(seq_id)
                .unwrap_or_else(|_| format!("seq_{}", seq_id.get())),
        }
    }
}

fn select_filtered_member_ids<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    meta: &RawClusterMeta,
    query: &MsaExportQuery<'_>,
    subsampling: MsaSubsamplingMode,
) -> anyhow::Result<Vec<u32>> {
    let has_content_filters = query.prosite_pattern.is_some() || !query.sdp_constraints.is_empty();
    let is_unconstrained = query.filter.is_unconstrained() && !has_content_filters;

    let base_cap = query.max_rows.map_or(usize::MAX, |n| n.get() as usize);
    let cap = match subsampling {
        MsaSubsamplingMode::TopIdentity => base_cap,
        MsaSubsamplingMode::MaxDiversityHhfilter { target_depth, .. } => {
            (usize::from(target_depth.get()) * 8).clamp(base_cap.min(512), 2048)
        }
        MsaSubsamplingMode::SubCladeAfCluster { num_subclades, .. } => base_cap
            .saturating_mul(usize::from(num_subclades.get()))
            .min(4096),
    };

    if is_unconstrained {
        if matches!(subsampling, MsaSubsamplingMode::MaxDiversityHhfilter { .. })
            && (meta.member_count as usize) > cap
        {
            let empty_bm = roaring::RoaringBitmap::new();
            return Ok(crate::colabfold::select_coverage_aware_range_ids(
                reader, cluster_id, meta, 100, cap, &empty_bm,
            ));
        }
        let count = u32::try_from((meta.member_count as usize).min(cap)).unwrap_or(u32::MAX);
        Ok((meta.first_seq_id..meta.first_seq_id.saturating_add(count)).collect())
    } else {
        let mut bm = reader.filter_cluster_members(cluster_id, &query.filter)?;
        if let Some(pat) = query.prosite_pattern {
            let hits = reader.scan_cluster_members_prosite(cluster_id, pat, Some(&bm))?;
            let motif_bm =
                roaring::RoaringBitmap::from_sorted_iter(hits.into_iter().map(|h| h.seq_id.get()))
                    .unwrap_or_default();
            bm &= motif_bm;
        }
        if !query.sdp_constraints.is_empty() {
            bm = reader.filter_cluster_by_column_constraints(
                cluster_id,
                &bm,
                query.sdp_constraints,
            )?;
        }
        let bm_len = usize::try_from(bm.len()).unwrap_or(usize::MAX);
        if matches!(subsampling, MsaSubsamplingMode::MaxDiversityHhfilter { .. }) && bm_len > cap {
            let all_filtered: Vec<u32> = bm.iter().collect();
            return Ok(crate::colabfold::select_strided_slice_ids(
                &all_filtered,
                cap,
            ));
        }
        Ok(bm.iter().take(cap).collect())
    }
}

fn export_centroid_anchored_rows<S: VaultStorage>(
    reader: &VaultReader<S>,
    ctx: &ClusterBlockContext<'_>,
    cols: Option<ColumnWindow>,
    header_format: MsaHeaderFormat,
) -> anyhow::Result<Vec<ExportedA3mRow>> {
    let view = reader.index_view();
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();
    let min_grain = pvault_storage::config::PvaultResourceConfig::global()
        .query
        .rayon_grain_for_centroid_len(ctx.profile.residues.len());

    ctx.candidate_raw_ids
        .par_iter()
        .with_min_len(min_grain)
        .map(|&raw_id| {
            let seq_id =
                SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
            let (entry, role) = view
                .resolve_cluster_member(ctx.meta, seq_id)
                .ok_or_else(|| anyhow::anyhow!("SeqId {raw_id} out of bounds"))?;

            let mut a3m_ascii = Vec::with_capacity(ctx.profile.residues.len() + 8);
            match (role, cols) {
                (ClusterMemberRole::Centroid, Some(win)) => {
                    let rng = win.clamp_to_centroid(ctx.profile.residues.len());
                    pvault_core::simd::extend_residues_ascii_upper(
                        &mut a3m_ascii,
                        &ctx.profile.residues[rng],
                    );
                }
                (ClusterMemberRole::Centroid, None) => {
                    pvault_core::simd::extend_residues_ascii_upper(
                        &mut a3m_ascii,
                        &ctx.profile.residues,
                    );
                }
                (ClusterMemberRole::DeltaRecord { .. }, Some(win)) => {
                    let rec = role
                        .slice_from_block(ctx.block_bytes)
                        .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
                    let dctx = DeltaDecodeContext {
                        tables,
                        luts,
                        centroid: &ctx.profile.residues,
                        col_entropy_bins: &ctx.profile.entropy_bins,
                        pct_id_to_centroid: entry.pct_id_to_centroid,
                    };
                    decode_record_to_a3m_sliced_with_lut_into(&dctx, rec, win, &mut a3m_ascii)?;
                }
                (ClusterMemberRole::DeltaRecord { .. }, None) => {
                    let rec = role
                        .slice_from_block(ctx.block_bytes)
                        .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
                    let dctx = DeltaDecodeContext {
                        tables,
                        luts,
                        centroid: &ctx.profile.residues,
                        col_entropy_bins: &ctx.profile.entropy_bins,
                        pct_id_to_centroid: entry.pct_id_to_centroid,
                    };
                    decode_record_to_a3m_with_lut_into(&dctx, rec, &mut a3m_ascii)?;
                }
            }

            let header = reader.format_member_a3m_header(seq_id, header_format);
            Ok(ExportedA3mRow {
                seq_id: Some(seq_id),
                header,
                a3m_ascii,
            })
        })
        .collect()
}

fn export_query_projected_rows<S: VaultStorage>(
    reader: &VaultReader<S>,
    ctx: &ClusterBlockContext<'_>,
    query: &[Residue],
    cols: Option<ColumnWindow>,
    header_format: MsaHeaderFormat,
) -> anyhow::Result<Vec<ExportedA3mRow>> {
    let aln = align_query_to_centroid(query, &ctx.profile.residues);
    let q_to_c = &aln.query_to_centroid;

    let mut query_row_ascii: Vec<u8> = query.iter().map(|r| r.to_ascii_upper()).collect();
    if let Some(win) = cols {
        query_row_ascii = slice_a3m_by_ref_window(&query_row_ascii, win);
    }

    let min_grain = pvault_storage::config::PvaultResourceConfig::global()
        .query
        .rayon_grain_for_centroid_len(ctx.profile.residues.len());
    let tctx = TransitiveQueryContext {
        meta: ctx.meta,
        profile: ctx.profile,
        query,
        q_to_c,
        block_bytes: ctx.block_bytes,
    };
    let cap_hint = cols.map_or(query.len(), |w| usize::from(w.count.get())) + 8;

    let member_rows: anyhow::Result<Vec<ExportedA3mRow>> = ctx
        .candidate_raw_ids
        .par_iter()
        .with_min_len(min_grain)
        .map(|&raw_id| {
            let seq_id =
                SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
            let mut a3m_ascii = Vec::with_capacity(cap_hint);
            reader.project_member_to_query_a3m_into(&tctx, seq_id, cols, &mut a3m_ascii)?;
            let header = reader.format_member_a3m_header(seq_id, header_format);
            Ok(ExportedA3mRow {
                seq_id: Some(seq_id),
                header,
                a3m_ascii,
            })
        })
        .collect();

    let mut out = Vec::with_capacity(1 + ctx.candidate_raw_ids.len());
    out.push(ExportedA3mRow {
        seq_id: None,
        header: "query".to_string(),
        a3m_ascii: query_row_ascii,
    });
    out.extend(member_rows?);
    Ok(out)
}

/// Slices an `.a3m` ASCII alignment row to the reference match/gap coordinate window `cols` (`[start..end)`),
/// preserving internal lowercase insertion characters inside the window.
#[must_use]
fn slice_a3m_by_ref_window(a3m_ascii: &[u8], cols: ColumnWindow) -> Vec<u8> {
    let start = cols.start.0 as usize;
    let end = usize::from(cols.end_exclusive());
    let mut out = Vec::with_capacity(end.saturating_sub(start) + 8);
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
    out
}

/// Applies deterministic `hhfilter`-style maximum-diversity subsampling (`MaxDiversityHhfilter`)
/// over exported `.a3m` rows.
#[must_use]
pub fn subsample_exported_a3m_rows(
    rows: Vec<ExportedA3mRow>,
    subsampling: MsaSubsamplingMode,
) -> Vec<ExportedA3mRow> {
    let MsaSubsamplingMode::MaxDiversityHhfilter {
        max_seq_identity,
        target_depth,
    } = subsampling
    else {
        return rows;
    };
    let max_depth = usize::from(target_depth.get()).max(1);
    if rows.len() <= 1 || rows.len() <= max_depth && max_seq_identity.get() >= 100 {
        let mut r = rows;
        r.truncate(max_depth);
        return r;
    }

    let max_id = max_seq_identity.get();
    // Extract uppercase/gap reference columns into a flat 1D slab (`rows.len() * ref_cols_len`)
    // for zero-jagged-allocation O(L) pairwise identity checks.
    let ref_cols_len = rows[0]
        .a3m_ascii
        .iter()
        .filter(|b| !b.is_ascii_lowercase())
        .count();
    let mut match_cols_flat: Vec<u8> = Vec::with_capacity(rows.len().saturating_mul(ref_cols_len));
    for r in &rows {
        let start_len = match_cols_flat.len();
        match_cols_flat.extend(
            r.a3m_ascii
                .iter()
                .copied()
                .filter(|b| !b.is_ascii_lowercase())
                .take(ref_cols_len),
        );
        let written = match_cols_flat.len().saturating_sub(start_len);
        if written < ref_cols_len {
            match_cols_flat.resize(start_len + ref_cols_len, b'-');
        }
    }

    let mut accepted_indices: Vec<usize> = Vec::with_capacity(max_depth);
    let mut rejected_indices: Vec<(u8, usize)> = Vec::new();
    accepted_indices.push(0);

    for idx in 1..rows.len() {
        if accepted_indices.len() >= max_depth {
            break;
        }
        let cand_cols = &match_cols_flat[idx * ref_cols_len..(idx + 1) * ref_cols_len];
        let mut max_sim = 0u8;
        let mut too_similar = false;
        for &acc_idx in &accepted_indices {
            let acc_cols = &match_cols_flat[acc_idx * ref_cols_len..(acc_idx + 1) * ref_cols_len];
            let sim = a3m_match_identity_pct(cand_cols, acc_cols);
            if sim > max_sim {
                max_sim = sim;
            }
            if sim > max_id {
                too_similar = true;
                break;
            }
        }
        if too_similar {
            rejected_indices.push((max_sim, idx));
        } else {
            accepted_indices.push(idx);
        }
    }

    if accepted_indices.len() < max_depth && !rejected_indices.is_empty() {
        rejected_indices.sort_unstable_by_key(|&(sim, idx)| (sim, idx));
        for (_, idx) in rejected_indices {
            if accepted_indices.len() >= max_depth {
                break;
            }
            accepted_indices.push(idx);
        }
    }

    let mut selected = Vec::with_capacity(accepted_indices.len());
    let mut opt_rows: Vec<Option<ExportedA3mRow>> = rows.into_iter().map(Some).collect();
    for idx in accepted_indices {
        if let Some(r) = opt_rows.get_mut(idx).and_then(Option::take) {
            selected.push(r);
        }
    }
    selected
}

#[inline]
#[must_use]
fn a3m_match_identity_pct(a: &[u8], b: &[u8]) -> u8 {
    let mut matches = 0usize;
    let mut aligned = 0usize;
    for (&ca, &cb) in a.iter().zip(b.iter()) {
        if ca != b'-' && cb != b'-' {
            aligned += 1;
            if ca == cb {
                matches += 1;
            }
        }
    }
    (matches * 100)
        .checked_div(aligned)
        .map_or(0, |pct| u8::try_from(pct.min(100)).unwrap_or(100))
}

/// Serializes exported `.a3m` rows into a contiguous byte buffer with an optional provenance header comment line.
#[must_use]
pub fn format_exported_a3m_bytes(
    rows: &[ExportedA3mRow],
    provenance_comment: Option<&str>,
) -> Vec<u8> {
    let est_row_bytes = rows.first().map_or(160, |r| r.a3m_ascii.len() + 32);
    let mut out = Vec::with_capacity(
        rows.len().min(1024).saturating_mul(est_row_bytes)
            + provenance_comment.map_or(0, str::len)
            + 64,
    );
    if let Some(comment) = provenance_comment {
        out.extend_from_slice(comment.as_bytes());
        if !comment.ends_with('\n') {
            out.push(b'\n');
        }
    }
    for row in rows {
        out.push(b'>');
        out.extend_from_slice(row.header.as_bytes());
        out.push(b'\n');
        out.extend_from_slice(&row.a3m_ascii);
        out.push(b'\n');
    }
    out
}
