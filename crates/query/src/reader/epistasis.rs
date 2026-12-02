//! Zero-Shot Epistatic DMS & APC-Corrected Mutual Information Engine
//! (`pvault_query::reader::epistasis`).
//!
//! Re-exports the pure-Rust core epistasis engine and `PVEP` binary wire codec from
//! [`pvault_core::epistasis`] and provides [`VaultEpistasisExt`] storage/reader integration.

use crate::reader::VaultReader;
use crate::reader::conservation::{
    CladeConservationProfile, ColumnConservationStats, finalize_column_stats_from_counts,
};
use core::ops::ControlFlow;
use pvault_codec::delta_codec::{
    CENTROID_GAP_BYTE, DeltaDecodeContext, DeltaOpVisitor, MemberFrameView,
    accumulate_record_column_counts_with_lut, decode_record_to_centroid_columns_with_lut_into,
    drive_rans_delta_visitor,
};
use pvault_core::blosum::decode_sub_rank;
pub use pvault_core::epistasis::*;
use pvault_core::types::{CentroidCol0, ClusterId, ClusterMemberRole, Residue, SeqId, SubRank};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use roaring::RoaringBitmap;

/// Extension methods for [`HoistedClusterEpistasisTable`] requiring [`CladeConservationProfile`].
pub trait HoistedTableCladeExt {
    /// Recomputes `self.epistasis_report` directly from the hoisted bitmask table with zero `.pvpack` I/O.
    fn recompute_epistasis_report(
        &mut self,
        clade_profile: &CladeConservationProfile,
        max_active_cols: usize,
        top_k: usize,
    );
}

impl HoistedTableCladeExt for HoistedClusterEpistasisTable {
    fn recompute_epistasis_report(
        &mut self,
        clade_profile: &CladeConservationProfile,
        max_active_cols: usize,
        top_k: usize,
    ) {
        self.epistasis_report = compute_epistasis_report_from_bitmasks(
            self.cluster_id,
            clade_profile,
            self.column_residue_masks(),
            usize::from(self.sampled_rows),
            max_active_cols,
            top_k,
        );
        if self.potts_model().is_some() {
            self.upgrade_epistasis_report_with_potts(top_k);
        }
    }
}

/// Computes the symmetric $M \times M$ matrix of coverage-damped, gap-excluded non-gap Mutual Information
/// ($w_{ij} \cdot \text{MI}(i, j)$ in bits, where $w_{ij} = N_{ij} / (N_{ij} + 10.0)$) across `rows` sequences (`RM-51`).
#[must_use]
pub fn compute_non_gap_damped_mi_matrix(active_matrix: &[u8], rows: usize, m: usize) -> Vec<f64> {
    let mut mi_matrix = vec![0.0f64; m * m];
    if rows == 0 || m < 2 {
        return mi_matrix;
    }

    let mut joint = [[0u32; 20]; 20];
    let mut marg_a = [0u32; 20];
    let mut marg_b = [0u32; 20];

    for a in 0..m {
        for b in (a + 1)..m {
            for row_j in &mut joint {
                row_j.fill(0);
            }
            marg_a.fill(0);
            marg_b.fill(0);
            let mut n_ij = 0u32;

            for r in 0..rows {
                let row = &active_matrix[r * m..(r + 1) * m];
                let sa = row[a] as usize;
                let sb = row[b] as usize;
                if sa < 20 && sb < 20 {
                    joint[sa][sb] += 1;
                    marg_a[sa] += 1;
                    marg_b[sb] += 1;
                    n_ij += 1;
                }
            }

            if n_ij == 0 {
                continue;
            }

            let n_ij_f = f64::from(n_ij);
            let inv_n_ij = 1.0 / n_ij_f;
            let mut mi = 0.0f64;
            for s_a in 0..20 {
                let c_a = marg_a[s_a];
                if c_a == 0 {
                    continue;
                }
                let p_a = f64::from(c_a) * inv_n_ij;
                for s_b in 0..20 {
                    let c_ab = joint[s_a][s_b];
                    if c_ab == 0 {
                        continue;
                    }
                    let c_b = marg_b[s_b];
                    let p_b = f64::from(c_b) * inv_n_ij;
                    let p_ab = f64::from(c_ab) * inv_n_ij;
                    mi += p_ab * (p_ab / (p_a * p_b)).log2();
                }
            }

            let w_ij = n_ij_f / (n_ij_f + MI_COVERAGE_DAMPING_KAPPA);
            let damped_mi = mi.max(0.0) * w_ij;
            mi_matrix[a * m + b] = damped_mi;
            mi_matrix[b * m + a] = damped_mi;
        }
    }

    mi_matrix
}

pub trait VaultEpistasisExt<S: VaultStorage> {
    fn compute_column_epistasis(
        &self,
        cluster_id: ClusterId,
        filtered_seqs: Option<&RoaringBitmap>,
        max_active_cols: usize,
        top_k: usize,
    ) -> anyhow::Result<ColumnEpistasisReport>;

    fn evaluate_construct_fitness(
        &self,
        cluster_id: ClusterId,
        clade_profile: &CladeConservationProfile,
        construct_residues: &[Residue],
    ) -> anyhow::Result<ConstructFitnessSummary>;

    /// Builds a cache-resident [`HoistedClusterEpistasisTable`] (`L × 21` `SampledRowBitmask`s, `2,688 B/col`)
    /// in a single pass over up to `1,024` sampled MSA rows (`INV-EPISTASIS-1024-CONTACT-APC-1`).
    fn build_hoisted_epistasis_table(
        &self,
        cluster_id: ClusterId,
        clade_profile: &CladeConservationProfile,
        filtered_seqs: Option<&RoaringBitmap>,
        epistasis_report: Option<ColumnEpistasisReport>,
    ) -> anyhow::Result<HoistedClusterEpistasisTable>;

    /// Builds a cache-resident [`HoistedClusterEpistasisTable`] using custom `(max_active_cols, top_k)`
    /// APC coupling bounds in a single pass without redundant `(32, 16)` report computation.
    fn build_hoisted_epistasis_table_with_dims(
        &self,
        cluster_id: ClusterId,
        clade_profile: &CladeConservationProfile,
        filtered_seqs: Option<&RoaringBitmap>,
        max_active_cols: usize,
        top_k: usize,
    ) -> anyhow::Result<HoistedClusterEpistasisTable>;

    /// Builds a cache-resident [`HoistedClusterEpistasisTable`] using explicit [`HoistedTableBuildSpec`]
    /// (allowing `VaultService` to defer APC MI until 3D contact gating resolves under `INV-PERF-APC-1`).
    fn build_hoisted_epistasis_table_with_spec(
        &self,
        spec: HoistedTableBuildSpec<'_>,
    ) -> anyhow::Result<HoistedClusterEpistasisTable>;

    /// Builds a cache-resident [`HoistedClusterEpistasisTable`] with an explicit [`PottsColumnScope`]
    /// for domain-scoped `DualWoodbury` Potts inference (`INV-POTTS-OCC50-SCOPE-4`).
    fn build_hoisted_epistasis_table_with_potts_scope(
        &self,
        spec: HoistedTableBuildSpec<'_>,
        potts_scope: PottsColumnScope,
    ) -> anyhow::Result<HoistedClusterEpistasisTable>;

    /// Builds a cache-resident [`HoistedClusterEpistasisTable`] with an explicit [`PottsColumnScope`]
    /// and [`pvault_core::epistasis::PottsSolvePolicy`] (`INV-PLMDCA-LAZY-GATE-1`).
    fn build_hoisted_epistasis_table_with_potts_policy(
        &self,
        spec: HoistedTableBuildSpec<'_>,
        potts_scope: PottsColumnScope,
        potts_policy: pvault_core::epistasis::PottsSolvePolicy,
    ) -> anyhow::Result<HoistedClusterEpistasisTable>;
}

/// Cohesive build specification for [`VaultEpistasisExt::build_hoisted_epistasis_table_with_spec`].
pub struct HoistedTableBuildSpec<'a> {
    pub cluster_id: ClusterId,
    pub clade_profile: &'a CladeConservationProfile,
    pub filtered_seqs: Option<&'a RoaringBitmap>,
    pub pinned_seq_id: Option<SeqId>,
    pub epistasis_report: Option<ColumnEpistasisReport>,
    pub max_active_cols: usize,
    pub top_k: usize,
    pub apc_init: pvault_core::epistasis::ApcMiInitMode,
}

impl<S: VaultStorage> VaultEpistasisExt<S> for VaultReader<S> {
    /// Computes APC-corrected pairwise mutual information ($MI_{ij}^{\text{APC}}$, Dunn et al. 2008)
    /// across up to `max_active_cols` variable columns of `cluster_id` in a single cluster extent
    /// fetch and single rANS decode pass (`RM-51`).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Active column count m <= 256 and evaluated_seqs <= 1024 fit in u16/u32"
    )]
    fn compute_column_epistasis(
        &self,
        cluster_id: ClusterId,
        filtered_seqs: Option<&RoaringBitmap>,
        max_active_cols: usize,
        top_k: usize,
    ) -> anyhow::Result<ColumnEpistasisReport> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;
        let c_len = profile.residues.len();

        let seq_range = meta.seq_id_range();
        let matched_ids: Vec<u32> = match filtered_seqs {
            Some(bm) => bm.range(seq_range).collect(),
            None => seq_range.collect(),
        };
        let matched_seq_count = u32::try_from(matched_ids.len()).unwrap_or(u32::MAX);
        if c_len < 2 || matched_seq_count == 0 {
            return Ok(ColumnEpistasisReport {
                cluster_id,
                evaluated_seqs: matched_seq_count,
                active_columns: 0,
                coordinate_frame: pvault_core::epistasis::EpistasisCoordinateFrame::Centroid,
                top_couplings: Vec::new(),
            });
        }

        let block_bytes = if meta.member_count > 1 {
            let extent = meta
                .delta_extent()
                .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
            self.storage().fetch_extent(extent)?
        } else {
            bytes::Bytes::new()
        };

        let ctx = SinglePassEpistasisCtx {
            view: &view,
            cluster_id,
            meta: &meta,
            profile: &profile,
            matched_ids: &matched_ids,
            block_bytes: &block_bytes,
            tables: &view.header().global_rans_cdfs,
            luts: self.decode_luts(),
        };
        let SinglePassEpistasisFold {
            match_diff,
            mut col_counts,
            sampled_cols,
            sampled_valid,
        } = ctx.fold_counts_and_sampled_columns();

        let (columns, _) = finalize_column_stats_from_counts(
            &profile.residues,
            &match_diff,
            &mut col_counts,
            matched_seq_count,
        );
        let ranked_cols = select_ranked_epistasis_columns_from_stats(&columns, max_active_cols);
        let m = ranked_cols.len();
        let active_matrix =
            gather_active_epistasis_matrix(&sampled_cols, &sampled_valid, c_len, &ranked_cols);
        let rows = active_matrix.len() / m;
        let couplings = if rows == 0 {
            Vec::new()
        } else {
            select_top_apc_couplings(&active_matrix, rows, &ranked_cols, top_k)
        };

        Ok(ColumnEpistasisReport {
            cluster_id,
            evaluated_seqs: rows as u32,
            active_columns: m as u16,
            coordinate_frame: pvault_core::epistasis::EpistasisCoordinateFrame::Centroid,
            top_couplings: couplings,
        })
    }

    /// Evaluates the zero-shot epistatic mutational fitness ($\Delta E_{\text{indep}} + \Delta E_{\text{epistatic}}$)
    /// of `construct_residues` relative to `cluster_id` and its clade conservation profile.
    fn evaluate_construct_fitness(
        &self,
        cluster_id: ClusterId,
        clade_profile: &CladeConservationProfile,
        construct_residues: &[Residue],
    ) -> anyhow::Result<ConstructFitnessSummary> {
        let hoisted = self.build_hoisted_epistasis_table_with_potts_policy(
            HoistedTableBuildSpec {
                cluster_id,
                clade_profile,
                filtered_seqs: None,
                pinned_seq_id: None,
                epistasis_report: None,
                max_active_cols: 32,
                top_k: 16,
                apc_init: pvault_core::epistasis::ApcMiInitMode::ComputeIfDeep,
            },
            PottsColumnScope::FullOccupancyFiltered,
            pvault_core::epistasis::PottsSolvePolicy::Skip,
        )?;
        Ok(hoisted.evaluate_construct_residues(construct_residues))
    }

    fn build_hoisted_epistasis_table(
        &self,
        cluster_id: ClusterId,
        clade_profile: &CladeConservationProfile,
        filtered_seqs: Option<&RoaringBitmap>,
        epistasis_report: Option<ColumnEpistasisReport>,
    ) -> anyhow::Result<HoistedClusterEpistasisTable> {
        self.build_hoisted_epistasis_table_with_spec(HoistedTableBuildSpec {
            cluster_id,
            clade_profile,
            filtered_seqs,
            pinned_seq_id: None,
            epistasis_report,
            max_active_cols: 32,
            top_k: 16,
            apc_init: pvault_core::epistasis::ApcMiInitMode::ComputeIfDeep,
        })
    }

    fn build_hoisted_epistasis_table_with_dims(
        &self,
        cluster_id: ClusterId,
        clade_profile: &CladeConservationProfile,
        filtered_seqs: Option<&RoaringBitmap>,
        max_active_cols: usize,
        top_k: usize,
    ) -> anyhow::Result<HoistedClusterEpistasisTable> {
        self.build_hoisted_epistasis_table_with_spec(HoistedTableBuildSpec {
            cluster_id,
            clade_profile,
            filtered_seqs,
            pinned_seq_id: None,
            epistasis_report: None,
            max_active_cols,
            top_k,
            apc_init: pvault_core::epistasis::ApcMiInitMode::ComputeIfDeep,
        })
    }

    fn build_hoisted_epistasis_table_with_spec(
        &self,
        spec: HoistedTableBuildSpec<'_>,
    ) -> anyhow::Result<HoistedClusterEpistasisTable> {
        build_hoisted_epistasis_table_inner(
            self,
            spec,
            PottsColumnScope::FullOccupancyFiltered,
            pvault_core::epistasis::PottsSolvePolicy::ContactMfDcaOnly,
        )
    }

    fn build_hoisted_epistasis_table_with_potts_scope(
        &self,
        spec: HoistedTableBuildSpec<'_>,
        potts_scope: PottsColumnScope,
    ) -> anyhow::Result<HoistedClusterEpistasisTable> {
        build_hoisted_epistasis_table_inner(
            self,
            spec,
            potts_scope,
            pvault_core::epistasis::PottsSolvePolicy::ContactMfDcaOnly,
        )
    }

    fn build_hoisted_epistasis_table_with_potts_policy(
        &self,
        spec: HoistedTableBuildSpec<'_>,
        potts_scope: PottsColumnScope,
        potts_policy: pvault_core::epistasis::PottsSolvePolicy,
    ) -> anyhow::Result<HoistedClusterEpistasisTable> {
        build_hoisted_epistasis_table_inner(self, spec, potts_scope, potts_policy)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Sampled row count <= 1024 fits in u16"
)]
fn build_hoisted_epistasis_table_inner<S: VaultStorage>(
    reader: &VaultReader<S>,
    spec: HoistedTableBuildSpec<'_>,
    potts_scope: PottsColumnScope,
    potts_policy: pvault_core::epistasis::PottsSolvePolicy,
) -> anyhow::Result<HoistedClusterEpistasisTable> {
    let profile = reader.unpack_centroid_profile(spec.cluster_id)?;
    let c_len = profile.residues.len();
    let dms_delta_e: Vec<[f32; 20]> = spec
        .clade_profile
        .columns
        .iter()
        .map(|c| c.dms_delta_e)
        .collect();
    let ultraconserved_flags: Vec<bool> = spec
        .clade_profile
        .columns
        .iter()
        .map(super::conservation::ColumnConservationStats::is_ultraconserved)
        .collect();
    let dominant_residues: Vec<Residue> = spec
        .clade_profile
        .columns
        .iter()
        .map(|c| c.dominant_residue)
        .collect();

    let mut col_residue_masks = vec![[SampledRowBitmask::default(); 21]; c_len];
    let mut pop = populate_sampled_column_bitmasks(
        reader,
        &SampledClusterSliceSpec {
            cluster_id: spec.cluster_id,
            profile: &profile,
            filtered_seqs: spec.filtered_seqs,
            pinned_seq_id: spec.pinned_seq_id,
            effective_neff: spec.clade_profile.neff,
        },
        &mut col_residue_masks,
    );

    let resolved_report = spec.epistasis_report.unwrap_or_else(|| {
        compute_epistasis_report_from_bitmasks(
            spec.cluster_id,
            spec.clade_profile,
            &col_residue_masks,
            pop.sampled_rows,
            spec.max_active_cols,
            spec.top_k,
        )
    });

    let table = HoistedClusterEpistasisTable::from_input(
        pvault_core::epistasis::HoistedEpistasisBuildInput {
            centroid_residues: profile.residues.clone(),
            sampled_rows: pop.sampled_rows as u16,
            effective_neff: spec.clade_profile.neff,
            col_residue_masks,
            dms_delta_e,
            ultraconserved_flags,
            dominant_residues,
            epistasis_report: resolved_report,
            apc_init: spec.apc_init,
        },
    )
    .with_column_insertion_counts(core::mem::take(&mut pop.col_ins_counts));

    let table = attach_cluster_gemme(
        table,
        reader,
        &SampledClusterSliceSpec {
            cluster_id: spec.cluster_id,
            profile: &profile,
            filtered_seqs: spec.filtered_seqs,
            pinned_seq_id: spec.pinned_seq_id,
            effective_neff: spec.clade_profile.neff,
        },
        &pop,
    );
    let table = if pop.flat_msa.is_empty() || spec.clade_profile.neff < MIN_EPISTASIS_PAIRWISE_NEFF
    {
        table
    } else {
        match potts_policy {
            pvault_core::epistasis::PottsSolvePolicy::Skip => table,
            pvault_core::epistasis::PottsSolvePolicy::ContactMfDcaOnly => table
                .with_potts_from_flat_msa(
                    &pop.flat_msa,
                    pop.sampled_rows,
                    spec.top_k,
                    PottsSolverConfig {
                        column_scope: potts_scope,
                        ..PottsSolverConfig::default()
                    },
                ),
        }
    };
    Ok(table)
}

/// Cohesive cluster slice descriptor for single-pass bitmask population and streaming GEMME.
#[derive(Copy, Clone)]
struct SampledClusterSliceSpec<'a> {
    cluster_id: ClusterId,
    profile: &'a pvault_storage::reader::CentroidProfile,
    filtered_seqs: Option<&'a RoaringBitmap>,
    pinned_seq_id: Option<SeqId>,
    effective_neff: f32,
}

/// Cohesive output of single-pass bitmask + `T_JET` pool population in [`populate_sampled_column_bitmasks`].
#[derive(Default)]
struct SampledBitmaskPopulation {
    sampled_rows: usize,
    col_ins_counts: Vec<ColumnInsertionCounts>,
    flat_msa: Vec<u8>,
    total_eligible_members: usize,
    centroid_included: bool,
    block_bytes: bytes::Bytes,
}

/// Attaches canonical GEMME to a single-cluster table, streaming up to [`MAX_GEMME_STREAMING_ROWS`]
/// (`20,000`) diverse cluster members from zero-copy `mmap` `block_bytes` when eligible members
/// exceed [`MAX_EPISTASIS_SAMPLED_ROWS`] (`1,024`) while keeping `SampledRowBitmask <= 1,024`
/// (`INV-GEMME-STREAMING-20K-11`, `INV-W3B-MSA-PINNED-SEQID-5`).
fn attach_cluster_gemme<S: VaultStorage>(
    table: HoistedClusterEpistasisTable,
    reader: &VaultReader<S>,
    slice: &SampledClusterSliceSpec<'_>,
    pop: &SampledBitmaskPopulation,
) -> HoistedClusterEpistasisTable {
    if pop.flat_msa.is_empty() {
        return table;
    }
    let c_len = slice.profile.residues.len();
    if pop.total_eligible_members <= MAX_EPISTASIS_SAMPLED_ROWS {
        let self_policy = if pop.centroid_included {
            GemmeSelfCopyPolicy::SkipAtMostOneExactFullRow
        } else {
            GemmeSelfCopyPolicy::AlreadyExcludedByCaller
        };
        let Some(mut stats) = prepare_gemme_streaming_stats(
            &slice.profile.residues,
            &pop.flat_msa,
            pop.sampled_rows,
            table.effective_neff,
            GemmeDistanceScope::AlignedDomainColumns,
            self_policy,
        ) else {
            return table;
        };
        for r in 0..pop.sampled_rows {
            stats.push_row(&pop.flat_msa[r * c_len..(r + 1) * c_len]);
        }
        return match stats.finish() {
            Some(gemme) => table.with_gemme_result(gemme),
            None => table,
        };
    }

    let Some(mut stats) = prepare_gemme_streaming_stats(
        &slice.profile.residues,
        &pop.flat_msa,
        pop.sampled_rows,
        table.effective_neff,
        GemmeDistanceScope::AlignedDomainColumns,
        GemmeSelfCopyPolicy::AlreadyExcludedByCaller,
    ) else {
        return table;
    };
    stream_cluster_members_into_gemme_stats(
        reader,
        slice,
        &pop.block_bytes,
        pop.total_eligible_members,
        &mut stats,
    );
    match stats.finish() {
        Some(gemme) => table.with_gemme_result(gemme),
        None => table,
    }
}

/// Exact overflow-free `u64` Bresenham striding predicate selecting `cap` evenly spaced indices
/// (always including `idx == 0`) from `total` items in $O(1)$ memory (`INV-GEMME-STREAMING-20K-11`).
#[inline]
const fn bresenham_selects(idx: usize, total: usize, cap: usize) -> bool {
    if total <= cap {
        return true;
    }
    if idx == 0 {
        return true;
    }
    let cur = ((idx as u64).saturating_mul(cap as u64)) / (total as u64);
    let prev = (((idx - 1) as u64).saturating_mul(cap as u64)) / (total as u64);
    cur > prev
}

/// Returns `Some(raw_id)` iff `pinned_seq_id` lies within `seq_range` and passes `filtered_seqs`
/// tenant/`WHERE` isolation (`INV-W3B-MSA-PINNED-SEQID-5`).
#[inline]
pub(crate) fn eligible_pinned_seq_id(
    seq_range: &core::ops::Range<u32>,
    filtered_seqs: Option<&RoaringBitmap>,
    pinned_seq_id: Option<SeqId>,
) -> Option<u32> {
    let raw = pinned_seq_id?.get();
    (seq_range.contains(&raw) && filtered_seqs.is_none_or(|bm| bm.contains(raw))).then_some(raw)
}

/// Streams up to [`MAX_GEMME_STREAMING_ROWS`] (`20,000`) strided non-centroid members of
/// `slice.cluster_id` directly from `block_bytes` into `stats` using a single `c_len`-byte buffer,
/// preserving an eligible `pinned_seq_id` even when `total_eligible > MAX_GEMME_STREAMING_ROWS`
/// (`INV-W3B-MSA-PINNED-SEQID-5`).
fn stream_cluster_members_into_gemme_stats<S: VaultStorage>(
    reader: &VaultReader<S>,
    slice: &SampledClusterSliceSpec<'_>,
    block_bytes: &[u8],
    total_eligible: usize,
    stats: &mut GemmeStreamingStats,
) {
    let view = reader.index_view();
    let Some(meta) = view.cluster_meta(slice.cluster_id) else {
        return;
    };
    let seq_range = meta.seq_id_range();
    let eligible_pin = eligible_pinned_seq_id(&seq_range, slice.filtered_seqs, slice.pinned_seq_id);
    let mut pinned_pushed = false;
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();
    let mut col_bytes_buf = vec![CENTROID_GAP_BYTE; slice.profile.residues.len()];

    let mut decode_and_push = |raw_id: u32| {
        let Some((entry, role)) = SeqId::new(raw_id)
            .and_then(|sid| view.resolve_cluster_member(slice.cluster_id, &meta, sid))
        else {
            return;
        };
        if let ClusterMemberRole::DeltaRecord { .. } = role {
            let ctx = DeltaDecodeContext {
                tables,
                luts,
                centroid: &slice.profile.residues,
                col_entropy_bins: &slice.profile.entropy_bins,
                pct_id_to_centroid: entry.pct_id_to_centroid,
            };
            if let Some(rec) = role.slice_from_block(block_bytes)
                && decode_record_to_centroid_columns_with_lut_into(&ctx, rec, &mut col_bytes_buf)
                    .is_ok()
            {
                stats.push_row(&col_bytes_buf);
            }
        }
    };

    if let Some(bm) = slice.filtered_seqs {
        for (idx, raw_id) in bm.range(seq_range).enumerate() {
            if bresenham_selects(idx, total_eligible, MAX_GEMME_STREAMING_ROWS) {
                if eligible_pin == Some(raw_id) {
                    pinned_pushed = true;
                }
                decode_and_push(raw_id);
            }
        }
    } else {
        let member_count = seq_range.len();
        let stream_n = member_count.min(MAX_GEMME_STREAMING_ROWS);
        for s in 0..stream_n {
            let off_u64 = ((s as u64).saturating_mul(member_count as u64)) / (stream_n as u64);
            let off = u32::try_from(off_u64).unwrap_or(0);
            let raw_id = seq_range.start.saturating_add(off);
            if eligible_pin == Some(raw_id) {
                pinned_pushed = true;
            }
            decode_and_push(raw_id);
        }
    }
    if let Some(pin_raw) = eligible_pin
        && !pinned_pushed
    {
        decode_and_push(pin_raw);
    }
}

/// Inserts an eligible `pinned_seq_id` into strictly sorted `sampled_ids` (`len >= 2`) by
/// replacing the nearest non-centroid slot (`1..sampled_ids.len()`) in $O(\log N)$ comparisons,
/// preserving centroid slot `0`, strict ascending order, zero duplicates, and exact length
/// (`INV-W3B-MSA-PINNED-SEQID-5`).
#[inline]
fn pin_seq_id_into_sorted_strided_sample(sampled_ids: &mut [u32], pin_raw: u32) {
    let n = sampled_ids.len();
    if n <= 1 {
        return;
    }
    let Err(insert_pos) = sampled_ids.binary_search(&pin_raw) else {
        return;
    };
    let replace_idx = if insert_pos <= 1 {
        1
    } else if insert_pos >= n {
        n - 1
    } else {
        let dist_left = pin_raw.saturating_sub(sampled_ids[insert_pos - 1]);
        let dist_right = sampled_ids[insert_pos].saturating_sub(pin_raw);
        if dist_left <= dist_right {
            insert_pos - 1
        } else {
            insert_pos
        }
    };
    sampled_ids[replace_idx] = pin_raw;
}

/// Samples up to [`MAX_EPISTASIS_SAMPLED_ROWS`] (`1,024`) sequence IDs across `seq_range`
/// using deterministic even striding with optional tenant-isolated `pinned_seq_id` preservation,
/// returning `(sampled_ids, total_eligible_members)` (`INV-W3B-MSA-PINNED-SEQID-5`).
fn sample_strided_cluster_seq_ids(
    seq_range: core::ops::Range<u32>,
    filtered_seqs: Option<&RoaringBitmap>,
    pinned_seq_id: Option<SeqId>,
) -> (Vec<u32>, usize) {
    let eligible_pin = eligible_pinned_seq_id(&seq_range, filtered_seqs, pinned_seq_id);
    if let Some(bm) = filtered_seqs {
        let all: Vec<u32> = bm.range(seq_range).collect();
        let member_count = all.len();
        if member_count <= MAX_EPISTASIS_SAMPLED_ROWS {
            return (all, member_count);
        }
        let sample_n = MAX_EPISTASIS_SAMPLED_ROWS;
        let mut ids: Vec<u32> = (0..sample_n)
            .map(|s| all[(s * member_count) / sample_n])
            .collect();
        if let Some(pin_raw) = eligible_pin {
            pin_seq_id_into_sorted_strided_sample(&mut ids, pin_raw);
        }
        (ids, member_count)
    } else {
        let member_count = seq_range.len();
        if member_count <= MAX_EPISTASIS_SAMPLED_ROWS {
            return (seq_range.collect(), member_count);
        }
        let sample_n = MAX_EPISTASIS_SAMPLED_ROWS;
        let mut ids: Vec<u32> = (0..sample_n)
            .map(|s| {
                let offset = u32::try_from((s * member_count) / sample_n).unwrap_or(0);
                seq_range.start + offset
            })
            .collect();
        if let Some(pin_raw) = eligible_pin {
            pin_seq_id_into_sorted_strided_sample(&mut ids, pin_raw);
        }
        (ids, member_count)
    }
}

/// Single-pass [`DeltaOpVisitor`] that projects centroid-column residues into `out_cols`
/// while extracting strictly internal MSA insertion events (excluding leading `I_0` / N-terminal
/// overhangs under `INV-DELTA-I0-DISAMBIGUATION` and trailing C-terminal overhangs, `INV-S3A-4`).
struct CentroidColAndInsertionVisitor<'a> {
    out_cols: &'a mut [u8],
    c_len: usize,
    last_aligned_col: Option<usize>,
    pending_ins: &'a mut Vec<(usize, u32)>,
    committed_ins: &'a mut Vec<(usize, u32)>,
}

impl CentroidColAndInsertionVisitor<'_> {
    #[inline]
    fn flush_pending_insertions(&mut self) {
        if !self.pending_ins.is_empty() {
            self.committed_ins.extend_from_slice(self.pending_ins);
            self.pending_ins.clear();
        }
    }
}

impl DeltaOpVisitor for CentroidColAndInsertionVisitor<'_> {
    #[inline]
    fn on_header(
        &mut self,
        start_pos: usize,
        op_count: usize,
        c_len: usize,
    ) -> anyhow::Result<ControlFlow<()>> {
        if start_pos > c_len {
            anyhow::bail!("start_pos {start_pos} exceeds centroid len {c_len}");
        }
        let gap_end = start_pos.min(self.c_len);
        self.out_cols[..gap_end].fill(CENTROID_GAP_BYTE);
        if op_count == 0 || start_pos >= self.c_len {
            Ok(ControlFlow::Break(()))
        } else {
            Ok(ControlFlow::Continue(()))
        }
    }

    #[inline]
    fn should_continue(&mut self, c_pos: usize) -> ControlFlow<()> {
        if c_pos >= self.c_len {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }

    #[inline]
    fn on_match(
        &mut self,
        c_pos: usize,
        run_len: usize,
        centroid: &[Residue],
    ) -> anyhow::Result<()> {
        let end = c_pos + run_len;
        let slice = centroid
            .get(c_pos..end)
            .ok_or_else(|| anyhow::anyhow!("Match out of bounds"))?;
        let copy_end = end.min(self.c_len);
        if c_pos < copy_end {
            self.flush_pending_insertions();
            let copy_len = copy_end - c_pos;
            self.out_cols[c_pos..copy_end]
                .copy_from_slice(pvault_core::simd::residue_slice_as_u8(&slice[..copy_len]));
            self.last_aligned_col = Some(copy_end - 1);
        }
        Ok(())
    }

    #[inline]
    fn on_sub_start(&mut self, c_pos: usize, run_len: usize) -> anyhow::Result<()> {
        if run_len > 0 && c_pos < self.c_len {
            self.flush_pending_insertions();
        }
        Ok(())
    }

    #[inline]
    fn on_sub_step(&mut self, col: usize, ref_aa: Residue, rank: SubRank) -> anyhow::Result<()> {
        if col < self.c_len {
            self.out_cols[col] = decode_sub_rank(ref_aa, rank).as_u8();
            self.last_aligned_col = Some(col);
        }
        Ok(())
    }

    #[inline]
    fn on_ins_start(&mut self, c_pos: usize, run_len: usize) -> anyhow::Result<()> {
        if run_len == 0 || c_pos == 0 || c_pos >= self.c_len {
            return Ok(());
        }
        if let Some(left_col) = self.last_aligned_col
            && left_col + 1 < self.c_len
        {
            let run_u32 = u32::try_from(run_len).unwrap_or(u32::MAX);
            if let Some(last) = self.pending_ins.last_mut()
                && last.0 == left_col
            {
                last.1 = last.1.saturating_add(run_u32);
            } else {
                self.pending_ins.push((left_col, run_u32));
            }
        }
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, _ins_aa: Residue) -> anyhow::Result<()> {
        Ok(())
    }

    #[inline]
    fn on_del(&mut self, c_pos: usize, run_len: usize, c_len: usize) -> anyhow::Result<()> {
        let end = c_pos + run_len;
        if end > c_len {
            anyhow::bail!("Delete out of bounds");
        }
        let fill_end = end.min(self.c_len);
        if c_pos < fill_end {
            self.out_cols[c_pos..fill_end].fill(CENTROID_GAP_BYTE);
        }
        Ok(())
    }

    #[inline]
    fn on_finish(&mut self, final_c_pos: usize, _c_len: usize) -> anyhow::Result<()> {
        if final_c_pos < self.c_len {
            self.out_cols[final_c_pos..self.c_len].fill(CENTROID_GAP_BYTE);
        }
        self.pending_ins.clear();
        Ok(())
    }
}

pub(super) fn decode_record_cols_and_insertions(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    out_cols: &mut [u8],
    pending_ins: &mut Vec<(usize, u32)>,
    committed_ins: &mut Vec<(usize, u32)>,
) -> anyhow::Result<()> {
    let frame = MemberFrameView::parse_unbounded(record)?;
    pending_ins.clear();
    committed_ins.clear();
    let mut visitor = CentroidColAndInsertionVisitor {
        c_len: ctx.centroid.len(),
        out_cols,
        last_aligned_col: None,
        pending_ins,
        committed_ins,
    };
    drive_rans_delta_visitor(ctx, frame.core_delta, &mut visitor)
}

#[inline]
fn record_sampled_row_bytes(
    row_bytes: &[u8],
    sampled_row_idx: usize,
    col_residue_masks: &mut [[SampledRowBitmask; 21]],
    flat_msa: Option<&mut Vec<u8>>,
) {
    let word = sampled_row_idx >> 6;
    let bit_mask = 1u64 << (sampled_row_idx & 63);
    if let Some(flat) = flat_msa {
        for (col_masks, &byte) in col_residue_masks.iter_mut().zip(row_bytes.iter()) {
            let b = usize::from(byte);
            if b < 20 {
                col_masks[b].0[word] |= bit_mask;
                col_masks[NON_GAP_BITMASK_SLOT].0[word] |= bit_mask;
                flat.push(byte);
            } else {
                flat.push(FLAT_MSA_GAP_BYTE);
            }
        }
    } else {
        for (col_masks, &byte) in col_residue_masks.iter_mut().zip(row_bytes.iter()) {
            let b = usize::from(byte);
            if b < 20 {
                col_masks[b].0[word] |= bit_mask;
                col_masks[NON_GAP_BITMASK_SLOT].0[word] |= bit_mask;
            }
        }
    }
}

#[inline]
fn should_capture_sampled_flat_msa(c_len: usize, effective_neff: f32, sampled_len: usize) -> bool {
    c_len >= 2
        && effective_neff.is_finite()
        && (effective_neff >= MIN_GEMME_EFFECTIVE_NEFF
            || sampled_len >= MIN_GEMME_UNIQUE_HOMOLOGS_OVERRIDE)
        && sampled_len >= MIN_GEMME_SAMPLED_ROWS
}

fn populate_sampled_column_bitmasks<S: VaultStorage>(
    reader: &VaultReader<S>,
    slice: &SampledClusterSliceSpec<'_>,
    col_residue_masks: &mut [[SampledRowBitmask; 21]],
) -> SampledBitmaskPopulation {
    let (cluster_id, profile) = (slice.cluster_id, slice.profile);
    let c_len = profile.residues.len();
    let Some(meta) = (c_len > 0)
        .then(|| reader.cluster_meta(cluster_id))
        .flatten()
        .filter(|m| m.member_count > 1)
    else {
        return SampledBitmaskPopulation::default();
    };
    let Some(block_bytes) = meta
        .delta_extent()
        .and_then(|extent| reader.storage().fetch_extent(extent).ok())
    else {
        return SampledBitmaskPopulation::default();
    };

    let view = reader.index_view();
    let (tables, luts) = (&view.header().global_rans_cdfs, reader.decode_luts());
    let mut col_bytes_buf = vec![CENTROID_GAP_BYTE; c_len];
    let mut col_ins_counts = vec![ColumnInsertionCounts::default(); c_len];
    let (mut pending_ins, mut committed_ins) = (Vec::new(), Vec::new());
    let (sampled_ids, total_eligible_members) = sample_strided_cluster_seq_ids(
        meta.seq_id_range(),
        slice.filtered_seqs,
        slice.pinned_seq_id,
    );
    let capture_flat_msa =
        should_capture_sampled_flat_msa(c_len, slice.effective_neff, sampled_ids.len());
    let mut flat_msa = Vec::with_capacity(if capture_flat_msa {
        sampled_ids.len().min(MAX_EPISTASIS_SAMPLED_ROWS) * c_len
    } else {
        0
    });
    let centroid_bytes = pvault_core::simd::residue_slice_as_u8(&profile.residues);
    let (mut sampled_rows, mut centroid_included) = (0usize, false);

    for raw_id in sampled_ids.into_iter().take(MAX_EPISTASIS_SAMPLED_ROWS) {
        let Some((entry, role)) =
            SeqId::new(raw_id).and_then(|sid| view.resolve_cluster_member(cluster_id, &meta, sid))
        else {
            continue;
        };
        let flat_opt = capture_flat_msa.then_some(&mut flat_msa);
        match role {
            ClusterMemberRole::Centroid => {
                record_sampled_row_bytes(centroid_bytes, sampled_rows, col_residue_masks, flat_opt);
                centroid_included = true;
                sampled_rows += 1;
            }
            ClusterMemberRole::DeltaRecord { .. } => {
                let ctx = DeltaDecodeContext {
                    tables,
                    luts,
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                if let Some(rec) = role.slice_from_block(&block_bytes)
                    && decode_record_cols_and_insertions(
                        &ctx,
                        rec,
                        &mut col_bytes_buf,
                        &mut pending_ins,
                        &mut committed_ins,
                    )
                    .is_ok()
                {
                    record_sampled_row_bytes(
                        &col_bytes_buf,
                        sampled_rows,
                        col_residue_masks,
                        flat_opt,
                    );
                    for &(left_col, ins_len) in &committed_ins {
                        if let Some(slot) = col_ins_counts.get_mut(left_col) {
                            slot.record_event(ins_len);
                        }
                    }
                    sampled_rows += 1;
                }
            }
        }
    }
    SampledBitmaskPopulation {
        sampled_rows,
        col_ins_counts,
        flat_msa,
        total_eligible_members,
        centroid_included,
        block_bytes,
    }
}

struct SinglePassEpistasisCtx<'a> {
    view: &'a pvault_storage::format::PinnedIndexView<'a>,
    cluster_id: ClusterId,
    meta: &'a pvault_core::types::RawClusterMeta,
    profile: &'a pvault_storage::reader::CentroidProfile,
    matched_ids: &'a [u32],
    block_bytes: &'a [u8],
    tables: &'a pvault_codec::tables::FrozenStaticCdfTables,
    luts: &'a pvault_codec::tables::StaticDecodeLutTables,
}

struct SinglePassEpistasisFold {
    match_diff: Vec<i32>,
    col_counts: Vec<[u32; Residue::COUNT]>,
    sampled_cols: Vec<u8>,
    sampled_valid: Vec<u8>,
}

impl SinglePassEpistasisCtx<'_> {
    fn fold_counts_and_sampled_columns(&self) -> SinglePassEpistasisFold {
        let c_len = self.profile.residues.len();
        let total = self.matched_ids.len();
        let n_sampled = total.min(MAX_EPISTASIS_SAMPLED_ROWS);
        let mut sampled_cols = vec![CENTROID_GAP_BYTE; n_sampled * c_len];
        let mut sampled_valid = vec![0u8; n_sampled];
        let min_grain = pvault_storage::config::PvaultResourceConfig::global()
            .query
            .rayon_grain_for_centroid_len(c_len);
        let chunk_stride = (total / n_sampled.max(1)).max(1);
        let slot_grain = (min_grain / chunk_stride).max(1);

        let (match_diff, col_counts) = (0..n_sampled)
            .into_par_iter()
            .zip(sampled_cols.par_chunks_mut(c_len))
            .zip(sampled_valid.par_iter_mut())
            .with_min_len(slot_grain)
            .fold(
                || (vec![0i32; c_len + 1], vec![[0u32; Residue::COUNT]; c_len]),
                |(mut diff, mut counts), ((slot_idx, row_cols), valid_slot)| {
                    let start_idx = strided_sample_index(slot_idx, total, n_sampled);
                    let end_idx = if slot_idx + 1 < n_sampled {
                        strided_sample_index(slot_idx + 1, total, n_sampled)
                    } else {
                        total
                    };
                    *valid_slot = u8::from(self.decode_sampled_member(
                        self.matched_ids[start_idx],
                        row_cols,
                        &mut counts,
                    ));
                    for &raw_id in &self.matched_ids[start_idx + 1..end_idx] {
                        self.accumulate_unsampled_member(raw_id, &mut diff, &mut counts);
                    }
                    (diff, counts)
                },
            )
            .reduce(
                || (vec![0i32; c_len + 1], vec![[0u32; Residue::COUNT]; c_len]),
                |(mut diff_a, mut counts_a), (diff_b, counts_b)| {
                    diff_a.iter_mut().zip(&diff_b).for_each(|(a, b)| *a += *b);
                    for (ca, cb) in counts_a.iter_mut().zip(&counts_b) {
                        ca.iter_mut().zip(cb).for_each(|(x, y)| *x += *y);
                    }
                    (diff_a, counts_a)
                },
            );

        SinglePassEpistasisFold {
            match_diff,
            col_counts,
            sampled_cols,
            sampled_valid,
        }
    }

    fn decode_sampled_member(
        &self,
        raw_id: u32,
        row_cols: &mut [u8],
        counts: &mut [[u32; Residue::COUNT]],
    ) -> bool {
        let Some((entry, role)) = SeqId::new(raw_id).and_then(|seq_id| {
            self.view
                .resolve_cluster_member(self.cluster_id, self.meta, seq_id)
        }) else {
            return false;
        };
        match role {
            ClusterMemberRole::Centroid => {
                row_cols.copy_from_slice(pvault_core::simd::residue_slice_as_u8(
                    &self.profile.residues,
                ));
                for (col_cnt, &res) in counts.iter_mut().zip(self.profile.residues.iter()) {
                    col_cnt[res.as_usize()] += 1;
                }
                true
            }
            ClusterMemberRole::DeltaRecord { .. } => {
                let Some(rec) = role.slice_from_block(self.block_bytes) else {
                    return false;
                };
                let ctx = DeltaDecodeContext {
                    tables: self.tables,
                    luts: self.luts,
                    centroid: &self.profile.residues,
                    col_entropy_bins: &self.profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                if decode_record_to_centroid_columns_with_lut_into(&ctx, rec, row_cols).is_err() {
                    return false;
                }
                for (col_cnt, &byte) in counts.iter_mut().zip(row_cols.iter()) {
                    let aa_idx = usize::from(byte);
                    if aa_idx < Residue::COUNT {
                        col_cnt[aa_idx] += 1;
                    }
                }
                true
            }
        }
    }

    fn accumulate_unsampled_member(
        &self,
        raw_id: u32,
        diff: &mut [i32],
        counts: &mut [[u32; Residue::COUNT]],
    ) {
        let Some((entry, role)) = SeqId::new(raw_id).and_then(|seq_id| {
            self.view
                .resolve_cluster_member(self.cluster_id, self.meta, seq_id)
        }) else {
            return;
        };
        match role {
            ClusterMemberRole::Centroid => {
                diff[0] += 1;
                diff[self.profile.residues.len()] -= 1;
            }
            ClusterMemberRole::DeltaRecord { .. } => {
                if let Some(rec) = role.slice_from_block(self.block_bytes) {
                    let ctx = DeltaDecodeContext {
                        tables: self.tables,
                        luts: self.luts,
                        centroid: &self.profile.residues,
                        col_entropy_bins: &self.profile.entropy_bins,
                        pct_id_to_centroid: entry.pct_id_to_centroid,
                    };
                    let _ = accumulate_record_column_counts_with_lut(&ctx, rec, diff, counts);
                }
            }
        }
    }
}

#[inline]
const fn strided_sample_index(slot_idx: usize, total: usize, n_sampled: usize) -> usize {
    if total <= MAX_EPISTASIS_SAMPLED_ROWS {
        slot_idx
    } else {
        (slot_idx * total) / n_sampled
    }
}

fn gather_active_epistasis_matrix(
    sampled_cols: &[u8],
    sampled_valid: &[u8],
    c_len: usize,
    ranked_cols: &[usize],
) -> Vec<u8> {
    let valid_rows = sampled_valid.iter().filter(|&&v| v != 0).count();
    let mut active_matrix = Vec::with_capacity(valid_rows * ranked_cols.len());
    for (row_cols, &is_valid) in sampled_cols.chunks_exact(c_len).zip(sampled_valid) {
        if is_valid == 0 {
            continue;
        }
        for &c in ranked_cols {
            let byte = row_cols[c];
            active_matrix.push(if byte == CENTROID_GAP_BYTE {
                20u8
            } else {
                byte.min(20)
            });
        }
    }
    active_matrix
}

fn select_ranked_epistasis_columns(
    clade: &CladeConservationProfile,
    max_active_cols: usize,
) -> Vec<usize> {
    select_ranked_epistasis_columns_from_stats(&clade.columns, max_active_cols)
}

fn select_ranked_epistasis_columns_from_stats(
    columns: &[ColumnConservationStats],
    max_active_cols: usize,
) -> Vec<usize> {
    let c_len = columns.len();
    let cap_cols = max_active_cols.clamp(2, 256).min(c_len);
    if c_len <= cap_cols {
        (0..c_len).collect()
    } else {
        let mut col_sel = pvault_core::sort::TopKU64Selector::with_capacity(cap_cols);
        for (col_idx, col) in columns.iter().enumerate() {
            let s = (col.occupancy * col.shannon_entropy_bits.min(2.5)).max(0.0);
            let s_bits = if s.is_finite() { s.to_bits() } else { 0 };
            let idx_u32 = u32::try_from(col_idx).unwrap_or(u32::MAX);
            col_sel.push(!s_bits, idx_u32);
        }
        col_sel.into_id_sorted_usize_vec()
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Active column count m <= 128 and sampled_rows <= 1024 fit in u16/u32"
)]
pub(super) fn compute_epistasis_report_from_bitmasks(
    cluster_id: ClusterId,
    clade_profile: &CladeConservationProfile,
    col_residue_masks: &[[SampledRowBitmask; 21]],
    sampled_rows: usize,
    max_active_cols: usize,
    top_k: usize,
) -> ColumnEpistasisReport {
    let c_len = clade_profile.columns.len().min(col_residue_masks.len());
    if c_len < 2 || sampled_rows == 0 {
        return ColumnEpistasisReport {
            cluster_id,
            evaluated_seqs: sampled_rows as u32,
            active_columns: 0,
            coordinate_frame: pvault_core::epistasis::EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        };
    }

    let ranked_cols = select_ranked_epistasis_columns(clade_profile, max_active_cols);
    let m = ranked_cols.len();
    if m < 2 {
        return ColumnEpistasisReport {
            cluster_id,
            evaluated_seqs: sampled_rows as u32,
            active_columns: m as u16,
            coordinate_frame: pvault_core::epistasis::EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        };
    }

    let mi_matrix = compute_damped_mi_matrix_from_bitmasks(col_residue_masks, &ranked_cols);
    let top_couplings = select_top_apc_couplings_from_mi_matrix(&mi_matrix, &ranked_cols, top_k);
    ColumnEpistasisReport {
        cluster_id,
        evaluated_seqs: sampled_rows as u32,
        active_columns: m as u16,
        coordinate_frame: pvault_core::epistasis::EpistasisCoordinateFrame::Centroid,
        top_couplings,
    }
}

fn select_top_apc_couplings(
    active_matrix: &[u8],
    rows: usize,
    ranked_cols: &[usize],
    top_k: usize,
) -> Vec<ColumnEpistasisCoupling> {
    let m = ranked_cols.len();
    let mi_matrix = compute_non_gap_damped_mi_matrix(active_matrix, rows, m);
    select_top_apc_couplings_from_mi_matrix(&mi_matrix, ranked_cols, top_k)
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Mutual information and APC contingency table probabilities fit in f32/f64 and column indices <= 128 fit in u16/u32"
)]
fn select_top_apc_couplings_from_mi_matrix(
    mi_matrix: &[f64],
    ranked_cols: &[usize],
    top_k: usize,
) -> Vec<ColumnEpistasisCoupling> {
    let m = ranked_cols.len();

    let mut mean_col = vec![0.0f64; m];
    let mut total_mi = 0.0f64;
    let denom_col = (m.saturating_sub(1)).max(1) as f64;
    for a in 0..m {
        let sum_a: f64 = (0..m)
            .filter(|&b| b != a)
            .map(|b| mi_matrix[a * m + b])
            .sum();
        mean_col[a] = sum_a / denom_col;
        total_mi += sum_a;
    }
    let mean_all = total_mi / ((m * m.saturating_sub(1)).max(1) as f64);

    let total_pairs = (m * m.saturating_sub(1)) / 2;
    let effective_k = if top_k == 0 {
        total_pairs
    } else {
        top_k.min(total_pairs)
    };
    if effective_k == 0 {
        return Vec::new();
    }

    let buf_cap = effective_k
        .saturating_mul(2)
        .max(128)
        .min(total_pairs.max(1));
    let mut pair_buf: Vec<(u64, u32)> = Vec::with_capacity(buf_cap);
    let mut threshold: (u64, u32) = (u64::MAX, u32::MAX);

    for a in 0..m {
        for b in (a + 1)..m {
            let raw_mi = mi_matrix[a * m + b].max(0.0);
            let apc = if mean_all > 1e-12 {
                (mean_col[a] * mean_col[b]) / mean_all
            } else {
                0.0
            };
            let mi_apc_bits = ((raw_mi - apc).max(0.0)) as f32;
            let raw_mi_bits = raw_mi as f32;
            if !(mi_apc_bits.is_finite()
                && raw_mi_bits.is_finite()
                && mi_apc_bits > 0.0
                && raw_mi_bits > 0.0)
            {
                continue;
            }
            let score_rank =
                (u64::from(!mi_apc_bits.to_bits()) << 32) | u64::from(!raw_mi_bits.to_bits());
            let ab_packed = ((a as u32) << 16) | (b as u32);
            let key = (score_rank, ab_packed);
            if key >= threshold {
                continue;
            }
            pair_buf.push(key);
            if pair_buf.len() >= buf_cap && effective_k < total_pairs {
                pair_buf.select_nth_unstable(effective_k - 1);
                threshold = pair_buf[effective_k - 1];
                pair_buf.truncate(effective_k);
            }
        }
    }

    if pair_buf.len() > effective_k {
        pair_buf.select_nth_unstable(effective_k - 1);
        pair_buf.truncate(effective_k);
    }
    pair_buf.sort_unstable();

    pair_buf
        .into_iter()
        .filter_map(|(score_rank, ab_packed)| {
            let a = (ab_packed >> 16) as usize;
            let b = (ab_packed & 0xFFFF) as usize;
            let col_i = pvault_core::epistasis::EpistasisColIndex::from_centroid_col0(
                CentroidCol0::try_from_usize(ranked_cols[a])?,
            );
            let col_j = pvault_core::epistasis::EpistasisColIndex::from_centroid_col0(
                CentroidCol0::try_from_usize(ranked_cols[b])?,
            );
            let mi_apc_bits = f32::from_bits(!((score_rank >> 32) as u32));
            let raw_mi_bits = f32::from_bits(!((score_rank & 0xFFFF_FFFF) as u32));
            if raw_mi_bits < 1e-4 && mi_apc_bits == 0.0 {
                return None;
            }
            Some(ColumnEpistasisCoupling {
                col_i,
                col_j,
                raw_mi_bits,
                mi_apc_bits,
                potts_frob_apc: None,
                distance_angstroms: None,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::conservation::VaultConservationExt;
    use pvault_codec::delta_codec::decode_record_to_centroid_columns_prefix_with_lut_into;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;

    #[test]
    fn test_rm51_gap_excluded_non_gap_pair_normalization_invariant_truncated_columns()
    -> anyhow::Result<()> {
        let rows = 40usize;
        let m = 2usize;
        let mut active_matrix = Vec::with_capacity(rows * m);
        for r in 0..rows {
            if r < rows / 2 {
                active_matrix.push(Residue::A.as_u8());
                active_matrix.push(Residue::A.as_u8());
            } else {
                active_matrix.push(20u8);
                active_matrix.push(20u8);
            }
        }
        let mi_mat = compute_non_gap_damped_mi_matrix(&active_matrix, rows, m);
        assert!(mi_mat[0].abs() < f64::EPSILON);
        assert!(mi_mat[1].abs() < f64::EPSILON);
        assert!(mi_mat[2].abs() < f64::EPSILON);
        assert!(mi_mat[3].abs() < f64::EPSILON);

        let mut sto = String::from(
            "# STOCKHOLM 1.0\n#=GF ID TruncatedInvariant\n#=GF AC PF90011.1\nS00 AAAAAAAAAA\n",
        );
        for i in 1..10 {
            let _ = writeln!(sto, "S{i:02} AAAAAAAAAA");
        }
        for i in 10..20 {
            let _ = writeln!(sto, "S{i:02} -----AAAAA");
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("rm51.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let cid0 = ClusterId::new(0).ok_or_else(|| anyhow::anyhow!("cid0"))?;
        let report = reader.compute_column_epistasis(cid0, None, 10, 50)?;
        assert_eq!(report.evaluated_seqs, 20);
        assert!(
            report.top_couplings.is_empty(),
            "Zero-MI truncated invariant columns must emit empty top_couplings, got {:?}",
            report.top_couplings
        );
        Ok(())
    }

    #[test]
    fn wave1c_epistasis_top_couplings_filter_excludes_zero_signal_and_keeps_positive_pairs() {
        // 1. Uniform 2-sequence cluster yields zero MI / zero APC -> empty top_couplings.
        let rows_zero = 2usize;
        let m = 4usize;
        let zero_mat = vec![Residue::A.as_u8(); rows_zero * m];
        let ranked_cols = [0usize, 1, 2, 3];
        let zero_couplings = select_top_apc_couplings(&zero_mat, rows_zero, &ranked_cols, 8);
        assert!(
            zero_couplings.is_empty(),
            "2-sequence zero-MI cluster must emit 0 top_couplings, got {zero_couplings:?}"
        );

        // 2. Genuinely coupled synthetic alignment (cols 0&1 co-vary strictly, cols 2&3 independent):
        //    emits only strictly positive finite mi_apc_bits > 0.0 && raw_mi_bits > 0.0.
        let mut coupled_mat = Vec::new();
        for r in 0..40usize {
            let pair_aa = if r < 20 {
                Residue::A.as_u8()
            } else {
                Residue::C.as_u8()
            };
            let indep_a = if r % 2 == 0 {
                Residue::D.as_u8()
            } else {
                Residue::E.as_u8()
            };
            let indep_b = if (r / 2) % 2 == 0 {
                Residue::F.as_u8()
            } else {
                Residue::G.as_u8()
            };
            coupled_mat.extend_from_slice(&[pair_aa, pair_aa, indep_a, indep_b]);
        }
        let pos_couplings = select_top_apc_couplings(&coupled_mat, 40, &ranked_cols, 8);
        assert!(
            !pos_couplings.is_empty(),
            "Genuinely co-varying synthetic pair must still emit positive top_couplings"
        );
        assert_eq!(
            (pos_couplings[0].col_i.raw(), pos_couplings[0].col_j.raw()),
            (0, 1)
        );
        assert!(
            pos_couplings.iter().all(|c| c.mi_apc_bits.is_finite()
                && c.raw_mi_bits.is_finite()
                && c.mi_apc_bits > 0.0
                && c.raw_mi_bits > 0.0),
            "Every emitted coupling must satisfy mi_apc_bits > 0 && raw_mi_bits > 0: {pos_couplings:?}"
        );
    }

    #[test]
    fn test_rm51_coverage_damping_scales_sparse_co_occurring_pairs() {
        let mut mat_sparse = Vec::new();
        for r in 0..10 {
            let st = if r % 2 == 0 {
                Residue::A.as_u8()
            } else {
                Residue::C.as_u8()
            };
            mat_sparse.push(st);
            mat_sparse.push(st);
        }
        for _ in 10..100 {
            mat_sparse.push(20u8);
            mat_sparse.push(20u8);
        }
        let mi_sparse = compute_non_gap_damped_mi_matrix(&mat_sparse, 100, 2)[1];
        assert!((mi_sparse - 0.5).abs() < 1e-9, "got {mi_sparse}");

        let mut mat_deep = Vec::new();
        for r in 0..90 {
            let st = if r % 2 == 0 {
                Residue::A.as_u8()
            } else {
                Residue::C.as_u8()
            };
            mat_deep.push(st);
            mat_deep.push(st);
        }
        let mi_deep = compute_non_gap_damped_mi_matrix(&mat_deep, 90, 2)[1];
        assert!((mi_deep - 0.9).abs() < 1e-9, "got {mi_deep}");
        assert!(mi_deep > mi_sparse);
    }

    #[test]
    fn test_rm52_symmetric_dirichlet_prior_unobserved_double_mutant_zero_bits() -> anyhow::Result<()>
    {
        for n_ij in [1u32, 10, 50, 250] {
            let (_p_a, _p_b, p_ab) = dirichlet_epistatic_probs(0, 0, 0, n_ij);
            assert!(p_ab > 0.0);
            let l0 = pairwise_epistatic_log2_bits(0, 0, 0, n_ij);
            let l1 = pairwise_epistatic_log2_bits(0, 1, 0, n_ij);
            let l2 = pairwise_epistatic_log2_bits(0, 2, 0, n_ij);
            assert!(l0 < 0.0 && l1 < l0 && l2 < l1);
        }

        let (p_a_obs, p_b_obs, p_ab_zero) = dirichlet_epistatic_probs(0, 25, 25, 250);
        assert!(p_ab_zero < p_a_obs * p_b_obs);
        assert!(pairwise_epistatic_log2_bits(0, 25, 25, 250) < 0.0);

        let (p_a_enr, p_b_enr, p_ab_enr) = dirichlet_epistatic_probs(20, 25, 25, 250);
        let expected_p_a = (25.0 + 1.0 / 20.0) / (250.0 + 1.0);
        let expected_p_ab = (20.0 + 1.0 / 400.0) / (250.0 + 1.0);
        assert!((p_a_enr - expected_p_a).abs() < 1e-6);
        assert!((p_b_enr - expected_p_a).abs() < 1e-6);
        assert!((p_ab_enr - expected_p_ab).abs() < 1e-6);
        assert!(pairwise_epistatic_log2_bits(20, 25, 25, 250) > 0.0);

        let mut sto = String::from(
            "# STOCKHOLM 1.0\n#=GF ID EpistasisPriorTest\n#=GF AC PF90012.1\nM00 ACDEFGHIKLMNPQRSTVWY\n",
        );
        for i in 1..20 {
            let _ = writeln!(sto, "M{i:02} ACDEFGHIKLMNPQRSTVWY");
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("rm52.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let cid = ClusterId::new(0).ok_or_else(|| anyhow::anyhow!("cid0"))?;
        let clade = reader.compute_filtered_column_profile(cid, None)?;
        let mut construct = reader.unpack_centroid_profile(cid)?.residues;
        construct[0] = Residue::W;
        construct[1] = Residue::W;

        let fitness = reader.evaluate_construct_fitness(cid, &clade, &construct)?;
        assert_eq!(fitness.mutated_positions, 2);
        assert_eq!(fitness.delta_e_epistatic.to_bits(), 0.0f32.to_bits());
        assert_eq!(
            fitness.delta_e_total.to_bits(),
            fitness.delta_e_indep.to_bits()
        );
        assert_eq!(
            fitness.effect_class,
            Some(MutationalEffectClass::EvolutionarilyIntolerant)
        );
        Ok(())
    }

    #[test]
    fn test_rm43_hoisted_table_bit_identical_parity_and_2688b_per_col_layout() -> anyhow::Result<()>
    {
        let mut sto = String::from(
            "# STOCKHOLM 1.0\n#=GF ID HoistTest\n#=GF AC PF90043.1\nM00 ACDEFGHIKLMNPQRSTVWY\n",
        );
        for i in 1..24 {
            if i % 2 == 0 {
                let _ = writeln!(sto, "M{i:02} VCDEFGHIKLMNPQRSTVWY");
            } else {
                let _ = writeln!(sto, "M{i:02} ACDEFGHIKLMNPQRSTVWY");
            }
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("rm43_parity.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let cid = ClusterId::new(0).ok_or_else(|| anyhow::anyhow!("cid0"))?;
        let clade = reader.compute_filtered_column_profile(cid, None)?;
        let hoisted = reader.build_hoisted_epistasis_table(cid, &clade, None, None)?;

        assert_eq!(hoisted.bitmask_table_bytes(), 20 * 2688);
        assert_eq!(hoisted.sampled_rows, 24);

        let wt = reader.unpack_centroid_profile(cid)?.residues;
        for mut_count in [0usize, 1, 2, 4] {
            let mut cand = wt.clone();
            for pos in 0..mut_count {
                cand[pos * 3] = Residue::W;
            }
            let unhoisted = reader.evaluate_construct_fitness(cid, &clade, &cand)?;
            let from_hoisted = hoisted.evaluate_construct_residues(&cand);
            assert_eq!(from_hoisted.mutated_positions, unhoisted.mutated_positions);
            assert_eq!(
                from_hoisted.delta_e_indep.to_bits(),
                unhoisted.delta_e_indep.to_bits()
            );
            assert_eq!(
                from_hoisted.delta_e_epistatic.to_bits(),
                unhoisted.delta_e_epistatic.to_bits()
            );
            assert_eq!(
                from_hoisted.delta_e_total.to_bits(),
                unhoisted.delta_e_total.to_bits()
            );
            assert_eq!(from_hoisted.effect_class, unhoisted.effect_class);
        }
        Ok(())
    }

    #[test]
    fn test_rm43_hoisted_batch_construct_leaderboard_and_windowed_dms() -> anyhow::Result<()> {
        let mut sto = String::from(
            "# STOCKHOLM 1.0\n#=GF ID BatchDmsTest\n#=GF AC PF90044.1\nM00 ACDEFGHIKLMNPQRSTVWY\n",
        );
        // Columns 0 and 4 (`|4 - 0| = 4 >= MIN_EPISTASIS_SEQ_SEP`) strongly co-evolve (A+F vs V+L);
        // columns 8 and 14 vary independently so Dunn APC retains positive MI_APC(0, 4) >= 0.05.
        for i in 1..22usize {
            let mut row = *b"ACDEFGHIKLMNPQRSTVWY";
            if i >= 6 {
                row[0] = b'V';
                row[4] = b'L';
            }
            if i % 2 == 0 {
                row[8] = b'R';
            }
            if i % 3 == 0 {
                row[14] = b'D';
            }
            let seq = std::str::from_utf8(&row)?;
            let _ = writeln!(sto, "M{i:02} {seq}");
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("rm43_batch_dms.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let cid = ClusterId::new(0).ok_or_else(|| anyhow::anyhow!("cid0"))?;
        let clade = reader.compute_filtered_column_profile(cid, None)?;
        let hoisted_shallow = reader.build_hoisted_epistasis_table(cid, &clade, None, None)?;
        let hoisted = hoisted_shallow.clone().with_effective_neff(80.0);

        let batch_inputs = vec![
            "wt:ACDEFGHIKLMNPQRSTVWY".to_string(),
            "synergistic_double:VCDELGHIKLMNPQRSTVWY".to_string(),
            "clash_double:WCDEWGHIKLMNPQRSTVWY".to_string(),
            "indel_short:ACDEFGHIKLMNPQRSTVW".to_string(),
        ];
        let leaderboard = hoisted.evaluate_construct_batch(&batch_inputs)?.entries;
        assert_eq!(leaderboard.len(), 4);
        assert_eq!(leaderboard[0].rank, 1);
        assert_eq!(leaderboard[0].construct_label, "synergistic_double");
        assert!(
            leaderboard[0].composite_score.expect("s0")
                > leaderboard[1].composite_score.expect("s1")
        );
        assert_eq!(leaderboard[1].construct_label, "wt");
        assert_eq!(leaderboard[2].construct_label, "clash_double");
        assert!(leaderboard[2].composite_score.expect("s2") < -1.0);
        assert!(
            leaderboard[2]
                .top_defect
                .as_deref()
                .is_some_and(|s| s.contains('-'))
        );
        assert_eq!(leaderboard[3].construct_label, "indel_short");
        assert!(leaderboard[3].composite_score.expect("s3") < -1.0);
        assert!(
            leaderboard[3]
                .top_defect
                .as_deref()
                .is_some_and(|s| s.starts_with("DEL "))
        );

        let oversized: Vec<String> = (0..129)
            .map(|i| format!("c{i}:ACDEFGHIKLMNPQRSTVWY"))
            .collect();
        assert!(hoisted.evaluate_construct_batch(&oversized).is_err());

        let (_, wt_residues) = parse_labeled_construct_sequence("wt:ACDEFGHIKLMNPQRSTVWY", 0)?;
        // Shallow cluster (`effective_neff < 64.0`) must gate out noisy pairwise double mutants.
        let dms_shallow = hoisted_shallow.scan_windowed_dms(Some(&wt_residues), 1, 10, 8)?;
        assert!(dms_shallow.top_double_mutants.is_empty());

        let dms = hoisted.scan_windowed_dms(Some(&wt_residues), 1, 10, 8)?;
        let cspan = dms.centroid_span.expect("centroid_span");
        assert_eq!((cspan.start_1based(), cspan.end_1based()), (1, 10));
        assert_eq!(dms.window_cols, 10);
        assert_eq!(dms.mutable_columns_count, 3);
        assert_eq!(dms.locked_columns_count, 7);
        assert_eq!(
            dms.evaluated_single_mutants,
            u32::from(dms.mutable_columns_count) * 19
        );
        assert!(!dms.top_single_mutants.is_empty());
        assert!(
            dms.top_single_mutants[0].mutation_code == "A1V"
                || dms.top_single_mutants[0].mutation_code == "F5L"
        );
        assert!(dms.top_single_mutants[0].composite_score > 0.0);
        assert!(!dms.top_double_mutants.is_empty());
        assert_eq!(dms.top_double_mutants[0].mutation_code, "A1V+F5L");
        assert!(dms.top_double_mutants[0].epistatic_synergy > 0.0);

        let dms_centroid = hoisted.scan_windowed_dms(None, 1, 10, 8)?;
        assert!(!dms_centroid.top_double_mutants.is_empty());
        assert_eq!(dms_centroid.top_double_mutants[0].mutation_code, "V1A+L5F");

        assert!(hoisted.scan_windowed_dms(None, 0, 5, 8).is_err());
        assert!(hoisted.scan_windowed_dms(None, 1, 25, 8).is_err());
        Ok(())
    }

    #[test]
    fn test_dirichlet_epistatic_probs_monotonicity_strided_sampling_and_true_mutation_count()
    -> anyhow::Result<()> {
        for (c_a, c_b, n_ij) in [(5u32, 5u32, 50u32), (25, 25, 250), (2, 10, 100)] {
            let (_, _, p0) = dirichlet_epistatic_probs(0, c_a, c_b, n_ij);
            let (_, _, p1) = dirichlet_epistatic_probs(1, c_a, c_b, n_ij);
            let (_, _, p2) = dirichlet_epistatic_probs(2, c_a, c_b, n_ij);
            assert!(p0 < p1 && p1 < p2);

            let l0 = pairwise_epistatic_log2_bits(0, c_a, c_b, n_ij);
            let l1 = pairwise_epistatic_log2_bits(1, c_a, c_b, n_ij);
            let l2 = pairwise_epistatic_log2_bits(2, c_a, c_b, n_ij);
            assert!(l0 < l1 && l1 < l2);
        }

        let wt_str = "ACDEFGHIKLMNPQRSTVWY".repeat(6);
        let mut sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID StrideAndMutCountTest\n#=GF AC PF90099.1\nM0000 {wt_str}\n"
        );
        for i in 1..1024 {
            let _ = writeln!(sto, "M{i:04} {wt_str}");
        }
        let tail_mut_str = format!("VL{}", &wt_str[2..]);
        for i in 1024..1100 {
            let _ = writeln!(sto, "M{i:04} {tail_mut_str}");
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("stride_mut.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let cid = ClusterId::new(0).ok_or_else(|| anyhow::anyhow!("cid0"))?;
        let clade = reader.compute_filtered_column_profile(cid, None)?;
        let hoisted = reader.build_hoisted_epistasis_table(cid, &clade, None, None)?;
        assert_eq!(hoisted.sampled_rows, 1024);

        let v_slot = Residue::V.as_usize();
        let v_count = hoisted
            .column_bitmask(0, v_slot)
            .0
            .iter()
            .map(|w| w.count_ones())
            .sum::<u32>();
        assert!(
            v_count > 0,
            "Strided sampling over 1100 members must sample tail members 1024..1100"
        );

        let mut cand = reader.unpack_centroid_profile(cid)?.residues;
        for step in 0..36usize {
            let slot = &mut cand[1 + step * 3];
            *slot = if *slot == Residue::V {
                Residue::I
            } else {
                Residue::V
            };
        }
        let unhoisted = reader.evaluate_construct_fitness(cid, &clade, &cand)?;
        let from_hoisted = hoisted.evaluate_construct_residues(&cand);
        assert_eq!(unhoisted.mutated_positions, 36);
        assert_eq!(from_hoisted.mutated_positions, 36);
        assert_eq!(
            from_hoisted.delta_e_total.to_bits(),
            unhoisted.delta_e_total.to_bits()
        );
        Ok(())
    }

    fn build_epistasis_parity_test_vault(
        dir: &std::path::Path,
    ) -> anyhow::Result<VaultReader<LocalMmapStorage>> {
        let mut sto = String::from(
            "# STOCKHOLM 1.0\n#=GF ID SinglePassParitySmall\n#=GF AC PF90101.1\n\
             S000 ACDEFGHIKLMNPQRSTVWY\n",
        );
        for i in 1..40usize {
            let mut row: Vec<u8> = b"ACDEFGHIKLMNPQRSTVWY".to_vec();
            if i % 3 == 0 {
                row[1] = b'V';
                row[7] = b'Y';
            } else if i % 5 == 0 {
                row[1] = b'-';
                row[12] = b'W';
            }
            let seq = std::str::from_utf8(&row)?;
            let _ = writeln!(sto, "S{i:03} {seq}");
        }
        sto.push_str("//\n");

        sto.push_str(
            "# STOCKHOLM 1.0\n#=GF ID SinglePassParityLarge\n#=GF AC PF90102.1\n\
             L0000 ACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n",
        );
        for i in 1..1150usize {
            let mut row: Vec<u8> = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKL".to_vec();
            if i % 2 == 0 {
                row[2] = b'F';
                row[18] = b'K';
            } else if i % 7 == 0 {
                row[5] = b'-';
                row[25] = b'Q';
            }
            let seq = std::str::from_utf8(&row)?;
            let _ = writeln!(sto, "L{i:04} {seq}");
        }
        sto.push_str("//\n");
        sto.push_str(
            "# STOCKHOLM 1.0\n#=GF ID SingleMember\n#=GF AC PF90103.1\n\
             U000 ACDEFGHIKLMNPQRSTVWY\n//\n",
        );

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let vault_path = dir.join("single_pass_epistasis_parity.pvault");
        writer.finish(&vault_path)?;
        VaultReader::open(LocalMmapStorage::open(&vault_path)?)
    }

    fn reference_two_pass_epistasis(
        reader: &VaultReader<LocalMmapStorage>,
        cid: ClusterId,
        filter: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ColumnEpistasisReport> {
        let clade = reader.compute_filtered_column_profile(cid, filter)?;
        let ranked_cols = select_ranked_epistasis_columns(&clade, 12);
        let m = ranked_cols.len();
        let meta = reader
            .index_view()
            .cluster_meta(cid)
            .ok_or_else(|| anyhow::anyhow!("missing meta"))?;
        let profile = reader.unpack_centroid_profile(cid)?;
        let (sampled_ids, _) = sample_strided_cluster_seq_ids(meta.seq_id_range(), filter, None);
        let block_bytes = if meta.member_count > 1 {
            reader
                .storage()
                .fetch_extent(meta.delta_extent().ok_or_else(|| anyhow::anyhow!("ext"))?)?
        } else {
            bytes::Bytes::new()
        };
        let mut ref_matrix = Vec::with_capacity(sampled_ids.len() * m);
        let mut col_buf = vec![CENTROID_GAP_BYTE; ranked_cols.last().copied().unwrap_or(0) + 1];
        let view = reader.index_view();
        for &raw_id in &sampled_ids {
            if let Some((entry, role)) =
                SeqId::new(raw_id).and_then(|sid| view.resolve_cluster_member(cid, &meta, sid))
            {
                match role {
                    ClusterMemberRole::Centroid => {
                        for &c in &ranked_cols {
                            ref_matrix.push(profile.residues[c].as_u8().min(20));
                        }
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
                            if decode_record_to_centroid_columns_prefix_with_lut_into(
                                &ctx,
                                rec,
                                &mut col_buf,
                                ranked_cols.last().copied().unwrap_or(0),
                            )
                            .is_ok()
                            {
                                for &c in &ranked_cols {
                                    let b = col_buf[c];
                                    ref_matrix.push(if b == CENTROID_GAP_BYTE {
                                        20
                                    } else {
                                        b.min(20)
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
        let rows = ref_matrix.len() / m.max(1);
        let couplings = if rows == 0 {
            Vec::new()
        } else {
            select_top_apc_couplings(&ref_matrix, rows, &ranked_cols, 16)
        };
        Ok(ColumnEpistasisReport {
            cluster_id: cid,
            evaluated_seqs: u32::try_from(rows)?,
            active_columns: u16::try_from(m)?,
            coordinate_frame: pvault_core::epistasis::EpistasisCoordinateFrame::Centroid,
            top_couplings: couplings,
        })
    }

    #[test]
    fn test_single_pass_compute_column_epistasis_bit_exact_parity() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let reader = build_epistasis_parity_test_vault(tmp.path())?;
        for cid_raw in 0..3u32 {
            let cid = ClusterId::new(cid_raw).expect("cid");
            let meta = reader.index_view().cluster_meta(cid).expect("meta");
            let mut subset = RoaringBitmap::new();
            for sid in meta.seq_id_range().step_by(2) {
                subset.insert(sid);
            }
            for filter in [None, Some(&subset)] {
                let actual = reader.compute_column_epistasis(cid, filter, 12, 16)?;
                let expected = reference_two_pass_epistasis(&reader, cid, filter)?;
                assert_eq!(actual.evaluated_seqs, expected.evaluated_seqs);
                assert_eq!(actual.active_columns, expected.active_columns);
                assert_eq!(actual.top_couplings.len(), expected.top_couplings.len());
                for (a, e) in actual.top_couplings.iter().zip(&expected.top_couplings) {
                    assert_eq!(a.col_i, e.col_i);
                    assert_eq!(a.col_j, e.col_j);
                    assert_eq!(a.raw_mi_bits.to_bits(), e.raw_mi_bits.to_bits());
                    assert_eq!(a.mi_apc_bits.to_bits(), e.mi_apc_bits.to_bits());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_potts_recompute_epistasis_report_preserves_direct_coupling_ranking()
    -> anyhow::Result<()> {
        // Build a synthetic Stockholm cluster with >= 160 diverse rows (so Ekeberg Neff >= 64)
        // containing a 3-node Markov chain A(0) - B(5) - C(10) embedded in 20 columns.
        let mut sto =
            String::from("# STOCKHOLM 1.0\n#=GF ID PottsMarkovCluster\n#=GF AC PF90200.1\n");
        let mut rng: u64 = 0x517C_C1B7_2722_0A95;
        let alphabet = *b"ACDEFGHIKLMNPQRSTVWY";
        let mut next_u64 = || {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for i in 0..180usize {
            let mut row = [b'A'; 20];
            for slot in &mut row {
                *slot = alphabet[(next_u64() % 20) as usize];
            }
            let a_idx = (next_u64() % 4) as usize;
            let b_idx = if (next_u64() % 100) < 90 {
                a_idx
            } else {
                (a_idx + 1 + (next_u64() % 3) as usize) % 4
            };
            let c_idx = if (next_u64() % 100) < 90 {
                b_idx
            } else {
                (b_idx + 1 + (next_u64() % 3) as usize) % 4
            };
            row[0] = alphabet[a_idx];
            row[5] = alphabet[b_idx];
            row[10] = alphabet[c_idx];
            let seq = std::str::from_utf8(&row)?;
            let _ = writeln!(sto, "P{i:03} {seq}");
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("potts_markov.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let cid = ClusterId::new(0).ok_or_else(|| anyhow::anyhow!("cid0"))?;
        let clade = reader.compute_filtered_column_profile(cid, None)?;
        let mut hoisted = reader.build_hoisted_epistasis_table(cid, &clade, None, None)?;

        assert!(
            hoisted.effective_neff >= 64.0,
            "Expected Neff >= 64, got {}",
            hoisted.effective_neff
        );
        assert!(
            hoisted.potts_regime().is_solved(),
            "Expected solved Potts regime on deep Markov cluster, got {:?}",
            hoisted.potts_regime()
        );
        let initial_top2: Vec<(usize, usize)> = hoisted.epistasis_report.top_couplings[..2]
            .iter()
            .map(|p| (p.col_i.as_usize(), p.col_j.as_usize()))
            .collect();
        assert!(
            initial_top2.contains(&(0, 5)) && initial_top2.contains(&(5, 10)),
            "Initial Potts-upgraded top-2 must be (0,5) and (5,10), got {initial_top2:?}"
        );

        // Recompute epistasis report (e.g. after 3D contact-map attachment): Potts ranking must be preserved!
        hoisted.recompute_epistasis_report(&clade, 20, 16);
        let recomputed_top2: Vec<(usize, usize)> = hoisted.epistasis_report.top_couplings[..2]
            .iter()
            .map(|p| (p.col_i.as_usize(), p.col_j.as_usize()))
            .collect();
        assert!(
            recomputed_top2.contains(&(0, 5)) && recomputed_top2.contains(&(5, 10)),
            "recompute_epistasis_report must preserve Potts top-2 direct contacts, got {recomputed_top2:?}"
        );
        Ok(())
    }

    #[test]
    fn test_viral_single_cluster_activates_gemme_and_deep_cluster_streams_over_1024()
    -> anyhow::Result<()> {
        // 1. Ultra-conserved viral single cluster (32 distinct homologs at ~94% ID -> Ekeberg Neff == 1.0)
        let mut sto_viral =
            String::from("# STOCKHOLM 1.0\n#=GF ID ViralCluster\n#=GF AC PF90301.1\n");
        let base = *b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
        let alphabet = *b"ACDEFGHIKLMNPQRSTVWY";
        let _ = writeln!(sto_viral, "WT {}", std::str::from_utf8(&base)?);
        for i in 0..32usize {
            let mut row = base;
            row[10 + (i % 30)] = alphabet[(i + 3) % 20];
            if i >= 16 {
                row[15 + (i % 25)] = alphabet[(i + 7) % 20];
            }
            let _ = writeln!(sto_viral, "V{i:03} {}", std::str::from_utf8(&row)?);
        }
        sto_viral.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto_viral.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let viral_path = tmp.path().join("viral.pvault");
        writer.finish(&viral_path)?;
        let reader = VaultReader::open(LocalMmapStorage::open(&viral_path)?)?;
        let cid = ClusterId::new(0).ok_or_else(|| anyhow::anyhow!("cid0"))?;
        let clade = reader.compute_filtered_column_profile(cid, None)?;
        assert!(
            clade.neff < MIN_GEMME_EFFECTIVE_NEFF,
            "viral clade must have Ekeberg Neff < 4.0, got {}",
            clade.neff
        );
        let hoisted = reader.build_hoisted_epistasis_table(cid, &clade, None, None)?;
        assert_eq!(
            hoisted.fitness_model(),
            EpistaticFitnessModel::GemmeTraceAndMinDist,
            "viral single cluster with >= 16 unique homologs must activate GEMME"
        );

        // 2. Deep single cluster (1,200 members > MAX_EPISTASIS_SAMPLED_ROWS = 1,024):
        //    bitmasks stay capped at 1,024 while GemmeStreamingStats sees all 1,200 members!
        let mut sto_deep =
            String::from("# STOCKHOLM 1.0\n#=GF ID DeepCluster\n#=GF AC PF90302.1\n");
        let deep_base = *b"ACDEFGHIKLMNPQRSTVWY";
        let _ = writeln!(sto_deep, "WT {}", std::str::from_utf8(&deep_base)?);
        for i in 1..1200usize {
            let mut row = deep_base;
            if i == 6 || i == 13 || i == 20 {
                // Close single-mutant homologs placed at indices skipped by 1024-row striding
                // (s * 1200 / 1024 jumps 5->7, 12->14, 19->21).
                row[1] = b'W';
            } else {
                // Span 2..=8 mutations across diverse columns so d_max >> T_JET(1)^2.
                let n_mut = 2 + (i % 7);
                for m in 0..n_mut {
                    let pos = 3 + ((i + m * 3) % 17);
                    row[pos] = alphabet[(i * 7 + m * 5) % 20];
                }
            }
            let _ = writeln!(sto_deep, "D{i:04} {}", std::str::from_utf8(&row)?);
        }
        sto_deep.push_str("//\n");
        let mut w_deep = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto_deep.as_bytes()), |c| w_deep.add_cluster(c))?;
        let deep_path = tmp.path().join("deep.pvault");
        w_deep.finish(&deep_path)?;
        let deep_reader = VaultReader::open(LocalMmapStorage::open(&deep_path)?)?;
        let deep_clade = deep_reader.compute_filtered_column_profile(cid, None)?;
        let deep_table = deep_reader.build_hoisted_epistasis_table_with_potts_policy(
            HoistedTableBuildSpec {
                cluster_id: cid,
                clade_profile: &deep_clade,
                filtered_seqs: None,
                pinned_seq_id: None,
                epistasis_report: None,
                max_active_cols: 32,
                top_k: 16,
                apc_init: ApcMiInitMode::ComputeIfDeep,
            },
            PottsColumnScope::FullOccupancyFiltered,
            PottsSolvePolicy::Skip,
        )?;
        assert_eq!(
            usize::from(deep_table.sampled_rows),
            MAX_EPISTASIS_SAMPLED_ROWS
        );
        assert_eq!(
            deep_table.fitness_model(),
            EpistaticFitnessModel::GemmeTraceAndMinDist
        );
        assert!(deep_table.potts_model().is_none());
        // Mutation W at col 1 (only in rows 1101..=1103) must beat unobserved P at col 1
        let epi_w = deep_table.dms_delta_e_epistatic()[1][Residue::W.as_usize()];
        let epi_p = deep_table.dms_delta_e_epistatic()[1][Residue::P.as_usize()];
        assert!(
            epi_w > epi_p,
            "20k streaming must observe rare W ({epi_w}) strictly above unobserved P ({epi_p})"
        );
        Ok(())
    }

    #[test]
    fn sample_strided_cluster_seq_ids_pins_deterministically_with_tenant_isolation() {
        // Unfiltered 4,877-member cluster (modeled on TPS11 UniRef30 cluster 8,369,538)
        let start = 267_737_046u32;
        let range = start..(start + 4_877);
        for offset in [0u32, 1, 2, 1_200, 2_411, 4_875, 4_876] {
            let pin = SeqId::new(start + offset).expect("non-zero SeqId");
            let (ids, total) = sample_strided_cluster_seq_ids(range.clone(), None, Some(pin));
            assert_eq!(total, 4_877);
            assert_eq!(ids.len(), MAX_EPISTASIS_SAMPLED_ROWS);
            assert_eq!(ids[0], start, "centroid at slot 0 must never be evicted");
            assert!(
                ids.binary_search(&pin.get()).is_ok(),
                "offset +{offset} must be deterministically pinned in 1,024-row slice"
            );
            assert!(
                ids.windows(2).all(|w| w[0] < w[1]),
                "sampled_ids must remain strictly ascending and deduplicated"
            );
        }

        // Filtered RoaringBitmap: eligible pin is preserved; excluded/out-of-range pin is rejected.
        let mut bm = RoaringBitmap::new();
        for raw in (start..(start + 3_000)).step_by(2) {
            bm.insert(raw);
        }
        let eligible = SeqId::new(start + 1_202).expect("eligible");
        let (f_ids, f_total) =
            sample_strided_cluster_seq_ids(range.clone(), Some(&bm), Some(eligible));
        assert_eq!(f_total, 1_500);
        assert_eq!(f_ids.len(), MAX_EPISTASIS_SAMPLED_ROWS);
        assert_eq!(f_ids[0], start);
        assert!(f_ids.binary_search(&eligible.get()).is_ok());
        assert!(f_ids.windows(2).all(|w| w[0] < w[1]));

        let excluded = SeqId::new(start + 1_201).expect("excluded odd id");
        let (excl_ids, _) =
            sample_strided_cluster_seq_ids(range.clone(), Some(&bm), Some(excluded));
        assert!(
            excl_ids.binary_search(&excluded.get()).is_err(),
            "tenant/WHERE-excluded pinned_seq_id must never leak into sampled_ids"
        );

        let oob = SeqId::new(start + 9_999).expect("oob");
        let (oob_ids, _) = sample_strided_cluster_seq_ids(range, None, Some(oob));
        assert!(oob_ids.binary_search(&oob.get()).is_err());
    }
}
