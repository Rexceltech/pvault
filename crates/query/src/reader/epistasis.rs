//! Zero-Shot Epistatic DMS & APC-Corrected Mutual Information Engine
//! (`pvault_query::reader::epistasis`).

use crate::reader::VaultReader;
use crate::reader::conservation::{
    CladeConservationProfile, ColumnEpistasisCoupling, ColumnEpistasisReport,
    ConstructBatchRankEntry, ConstructFitnessSummary, DEFAULT_DMS_TOP_K, DmsDoubleMutantEntry,
    DmsSingleMutantEntry, MAX_CONSTRUCT_BATCH_SIZE, MAX_CONSTRUCT_SEQ_LEN, MAX_DMS_WINDOW_COLS,
    MutationalEffectClass, VaultConservationExt, WindowedDmsReport,
};
use crate::reader::search::project_delta_columns;
use pvault_codec::delta_codec::{
    CENTROID_GAP_BYTE, DeltaDecodeContext, decode_record_to_centroid_columns_prefix_with_lut_into,
};
use pvault_core::search::align_query_to_centroid;
use pvault_core::types::{CentroidPos, ClusterId, ClusterMemberRole, Residue, SeqId};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;

/// Maximum number of cluster member rows sampled into a [`HoistedClusterEpistasisTable`] (`RM-43`).
pub const MAX_EPISTASIS_SAMPLED_ROWS: usize = 256;

/// Non-gap column bitmask slot index inside `[SampledRowBitmask; 21]` (`0..20` = canonical amino acids).
pub const NON_GAP_BITMASK_SLOT: usize = 20;

/// Fixed 256-bit row bitmask over up to 256 sampled homolog sequences (`32 bytes`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SampledRowBitmask(pub [u64; 4]);

impl SampledRowBitmask {
    #[inline]
    pub fn set(&mut self, row_idx: usize) {
        let word = row_idx >> 6;
        let bit = row_idx & 63;
        if let Some(slot) = self.0.get_mut(word) {
            *slot |= 1u64 << bit;
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    #[inline]
    #[must_use]
    pub const fn and_popcnt(self, other: Self) -> u32 {
        (self.0[0] & other.0[0]).count_ones()
            + (self.0[1] & other.0[1]).count_ones()
            + (self.0[2] & other.0[2]).count_ones()
            + (self.0[3] & other.0[3]).count_ones()
    }
}

/// Cache-resident hoisted cluster epistasis and conservation lookup table (`RM-43` / `INV-HOIST-TABLE-CACHE-1`).
///
/// Pre-transposes up to `256` sampled MSA rows into a flat `L × 21` array of [`SampledRowBitmask`]
/// (`672 B` per column = `201.6 KiB` for `L = 300`, fitting inside L1/L2 cache) alongside the
/// per-column Dirichlet log-odds profile (`dms_delta_e`), `RM-19` ultraconserved column flags,
/// and top-$K$ epistatic column couplings.
#[derive(Clone, Debug)]
pub struct HoistedClusterEpistasisTable {
    pub cluster_id: ClusterId,
    pub centroid_residues: Vec<Residue>,
    pub sampled_rows: u16,
    col_residue_masks: Vec<[SampledRowBitmask; 21]>,
    pub dms_delta_e: Vec<[f32; 20]>,
    pub ultraconserved_flags: Vec<bool>,
    pub dominant_residues: Vec<Residue>,
    pub epistasis_report: ColumnEpistasisReport,
}

/// Unified request parameters for evaluating a single construct, a batch of candidate
/// constructs, and/or a windowed in-silico DMS scan against a [`HoistedClusterEpistasisTable`].
#[derive(Clone, Debug, Default)]
pub struct HoistedConstructSuiteRequest<'a> {
    pub base_residues: Option<&'a [Residue]>,
    pub include_single_fitness: bool,
    pub batch_construct_seqs: Option<&'a [String]>,
    pub dms_span_1idx: Option<[u16; 2]>,
    pub dms_top_k: usize,
}

/// Cohesive evaluation report produced by [`HoistedClusterEpistasisTable::evaluate_suite`].
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HoistedConstructSuiteReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub construct_fitness: Option<ConstructFitnessSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_evaluated_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_leaderboard: Option<Vec<ConstructBatchRankEntry>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dms_window: Option<WindowedDmsReport>,
}

impl HoistedConstructSuiteReport {
    /// Truncates `batch_leaderboard` (preserving `batch_evaluated_count`) and
    /// `dms_window` mutant lists to satisfy inline response byte budgets (`INV-5.1`).
    pub fn truncate_inline(&mut self, max_leaderboard: usize, max_dms_entries: usize) {
        if let Some(ref mut lb) = self.batch_leaderboard {
            lb.truncate(max_leaderboard);
        }
        if let Some(ref mut dms) = self.dms_window {
            dms.top_single_mutants.truncate(max_dms_entries);
            dms.top_double_mutants.truncate(max_dms_entries);
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct ProjectedMutatedSite {
    col_idx: usize,
    wt_aa: Residue,
    mut_aa: Residue,
    indep_delta_e: f32,
}

#[derive(Clone, Debug)]
struct MutatedSitesScan {
    sites: Vec<ProjectedMutatedSite>,
    total_mutated_positions: u16,
    delta_e_indep: f32,
    ultraconserved_violations: u16,
    worst_single: Option<ProjectedMutatedSite>,
}

impl HoistedClusterEpistasisTable {
    /// Returns the `SampledRowBitmask` at `(col_idx, slot)` (`0..20` canonical amino acids, `20` = non-gap mask).
    #[inline]
    #[must_use]
    pub fn column_bitmask(&self, col_idx: usize, slot: usize) -> SampledRowBitmask {
        self.col_residue_masks
            .get(col_idx)
            .and_then(|arr| arr.get(slot))
            .copied()
            .unwrap_or_default()
    }

    /// Recomputes `self.epistasis_report` directly from the hoisted bitmask table with zero `.pvpack` I/O.
    pub fn recompute_epistasis_report(
        &mut self,
        clade_profile: &CladeConservationProfile,
        max_active_cols: usize,
        top_k: usize,
    ) {
        self.epistasis_report = compute_epistasis_report_from_bitmasks(
            self.cluster_id,
            clade_profile,
            &self.col_residue_masks,
            usize::from(self.sampled_rows),
            max_active_cols,
            top_k,
        );
    }

    /// Total byte footprint of the hoisted `L × 21` bitmask table (`672 B` per column).
    #[inline]
    #[must_use]
    pub const fn bitmask_table_bytes(&self) -> usize {
        self.col_residue_masks.len() * core::mem::size_of::<[SampledRowBitmask; 21]>()
    }

    /// Projects `construct_residues` onto `self.centroid_residues` via $O(L)$ direct copy when
    /// lengths match or semi-global dynamic programming (`align_query_to_centroid`) when lengths differ.
    #[must_use]
    pub fn project_construct_to_centroid(
        &self,
        construct_residues: &[Residue],
    ) -> Vec<Option<Residue>> {
        let c_len = self.centroid_residues.len();
        let mut construct_at_col: Vec<Option<Residue>> = vec![None; c_len];
        if c_len == 0 || construct_residues.is_empty() {
            return construct_at_col;
        }
        if construct_residues.len() == c_len {
            for (c, &r) in construct_residues.iter().enumerate() {
                construct_at_col[c] = Some(r);
            }
        } else {
            let aln = align_query_to_centroid(&self.centroid_residues, construct_residues);
            let mut ins_dummy = vec![0u16; c_len];
            project_delta_columns(
                &self.centroid_residues,
                &aln.query_to_centroid,
                &mut construct_at_col,
                &mut ins_dummy,
            );
        }
        construct_at_col
    }

    /// Evaluates a single candidate construct against the hoisted table with zero `.pvpack` I/O,
    /// producing a `ConstructFitnessSummary` bit-identical (`0.0` ULP) to [`VaultEpistasisExt::evaluate_construct_fitness`].
    #[must_use]
    pub fn evaluate_construct_residues(
        &self,
        construct_residues: &[Residue],
    ) -> ConstructFitnessSummary {
        let c_len = self.centroid_residues.len();
        if c_len == 0 || construct_residues.is_empty() || self.dms_delta_e.len() != c_len {
            return ConstructFitnessSummary::default();
        }
        let scan = self.scan_construct_mutations(construct_residues);
        if scan.sites.is_empty() {
            return ConstructFitnessSummary::default();
        }
        let (delta_e_epistatic, _) = self.compute_epistatic_sum_and_worst_defect(&scan.sites);
        let delta_e_total = scan.delta_e_indep + delta_e_epistatic;
        ConstructFitnessSummary {
            mutated_positions: scan.total_mutated_positions,
            delta_e_indep: scan.delta_e_indep,
            delta_e_epistatic,
            delta_e_total,
            effect_class: MutationalEffectClass::from_delta_e(delta_e_total),
        }
    }

    /// Scores a batch of `1..=128` candidate construct sequences against the hoisted table in a single pass
    /// and returns a deterministic leaderboard sorted descending by `composite_score` ($\Delta E_{\text{total}}$).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Batch size <= 128 fits in u16"
    )]
    pub fn evaluate_construct_batch(
        &self,
        construct_seqs: &[String],
    ) -> anyhow::Result<Vec<ConstructBatchRankEntry>> {
        if construct_seqs.is_empty() {
            anyhow::bail!("construct_seqs must contain at least 1 candidate sequence");
        }
        if construct_seqs.len() > MAX_CONSTRUCT_BATCH_SIZE {
            anyhow::bail!(
                "construct_seqs batch size {} exceeds maximum allowed ({MAX_CONSTRUCT_BATCH_SIZE})",
                construct_seqs.len()
            );
        }

        let mut entries = Vec::with_capacity(construct_seqs.len());
        for (idx, raw_entry) in construct_seqs.iter().enumerate() {
            let (label, residues) = parse_labeled_construct_sequence(raw_entry, idx)?;
            let scan = self.scan_construct_mutations(&residues);
            let (delta_e_epistatic, worst_pair) =
                self.compute_epistatic_sum_and_worst_defect(&scan.sites);
            let composite_score = scan.delta_e_indep + delta_e_epistatic;
            let top_defect = format_top_defect(&scan.sites, scan.worst_single, worst_pair);

            entries.push(ConstructBatchRankEntry {
                rank: 0,
                construct_idx: idx as u16,
                construct_label: label,
                mutated_sites: scan.total_mutated_positions,
                composite_score,
                delta_log_odds: scan.delta_e_indep,
                epistatic_penalty: delta_e_epistatic,
                ultraconserved_violations: scan.ultraconserved_violations,
                effect_class: MutationalEffectClass::from_delta_e(composite_score),
                top_defect,
            });
        }

        entries.sort_by(|a, b| {
            b.composite_score
                .total_cmp(&a.composite_score)
                .then_with(|| {
                    a.ultraconserved_violations
                        .cmp(&b.ultraconserved_violations)
                })
                .then_with(|| a.mutated_sites.cmp(&b.mutated_sites))
                .then_with(|| a.construct_idx.cmp(&b.construct_idx))
        });

        for (i, entry) in entries.iter_mut().enumerate() {
            entry.rank = (i + 1) as u16;
        }
        Ok(entries)
    }

    /// Performs a windowed in-silico saturation mutagenesis (DMS) scan across 1-indexed inclusive columns
    /// `[col_start_1idx, col_end_1idx]` ($W \le 64$), evaluating all $19 \times W$ single-point substitutions
    /// and epistatically coupled double mutants via hardware `popcnt` on the hoisted bitmasks.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Centroid column indices <= 65535 and top_k <= 64 fit in u16/u32"
    )]
    pub fn scan_windowed_dms(
        &self,
        base_residues: Option<&[Residue]>,
        col_start_1idx: u16,
        col_end_1idx: u16,
        top_k: usize,
    ) -> anyhow::Result<WindowedDmsReport> {
        let c_len = self.centroid_residues.len();
        if c_len == 0 {
            anyhow::bail!("Cluster centroid has zero length");
        }
        if col_start_1idx == 0 || col_end_1idx < col_start_1idx || usize::from(col_end_1idx) > c_len
        {
            anyhow::bail!(
                "Invalid scan_mutagenesis_span [{col_start_1idx}, {col_end_1idx}]: must satisfy 1 <= start <= end <= {c_len}"
            );
        }
        let window_cols = col_end_1idx - col_start_1idx + 1;
        if window_cols > MAX_DMS_WINDOW_COLS {
            anyhow::bail!(
                "scan_mutagenesis_span width {window_cols} exceeds maximum allowed ({MAX_DMS_WINDOW_COLS} columns)"
            );
        }

        let max_cap = usize::from(MAX_DMS_WINDOW_COLS) * 19;
        let effective_k = if top_k == 0 {
            DEFAULT_DMS_TOP_K
        } else {
            top_k.min(max_cap)
        };
        let start_0idx = usize::from(col_start_1idx - 1);
        let end_0idx = usize::from(col_end_1idx - 1);

        let base_col_residues = self.resolve_base_reference_columns(base_residues);
        let (locked_mask, locked_count) = self.compute_window_lock_mask(start_0idx, end_0idx);
        let mutable_count = window_cols.saturating_sub(locked_count);
        let locked_columns_hex = format!("0x{locked_mask:016x}");

        let (mut single_mutants, evaluated_single_mutants) =
            self.sweep_window_single_mutants(&base_col_residues, start_0idx, end_0idx);
        single_mutants.sort_by(|a, b| {
            b.composite_score
                .total_cmp(&a.composite_score)
                .then_with(|| a.col.cmp(&b.col))
                .then_with(|| a.mut_aa.cmp(&b.mut_aa))
        });
        single_mutants.truncate(effective_k);
        for (idx, item) in single_mutants.iter_mut().enumerate() {
            item.rank = (idx + 1) as u16;
        }

        let (mut double_mutants, evaluated_double_mutants) =
            self.sweep_window_double_mutants(&base_col_residues, start_0idx, end_0idx);
        double_mutants.sort_by(|a, b| {
            b.composite_score
                .total_cmp(&a.composite_score)
                .then_with(|| b.epistatic_synergy.total_cmp(&a.epistatic_synergy))
                .then_with(|| a.col_i.cmp(&b.col_i))
                .then_with(|| a.col_j.cmp(&b.col_j))
                .then_with(|| a.mut_i.cmp(&b.mut_i))
                .then_with(|| a.mut_j.cmp(&b.mut_j))
        });
        double_mutants.truncate(effective_k);
        for (idx, item) in double_mutants.iter_mut().enumerate() {
            item.rank = (idx + 1) as u16;
        }

        Ok(WindowedDmsReport {
            col_start: col_start_1idx,
            col_end: col_end_1idx,
            window_cols,
            evaluated_single_mutants,
            evaluated_double_mutants,
            mutable_columns_count: mutable_count,
            locked_columns_count: locked_count,
            locked_columns_hex,
            top_single_mutants: single_mutants,
            top_double_mutants: double_mutants,
        })
    }

    /// Evaluates any combination of single-construct fitness, batch construct leaderboard (`1..=128`),
    /// and windowed in-silico DMS (`W <= 64`) against the hoisted table in a single cohesive pass.
    pub fn evaluate_suite(
        &self,
        req: &HoistedConstructSuiteRequest<'_>,
    ) -> anyhow::Result<HoistedConstructSuiteReport> {
        let construct_fitness = match (req.include_single_fitness, req.base_residues) {
            (true, Some(res)) => Some(self.evaluate_construct_residues(res)),
            _ => None,
        };
        let (batch_evaluated_count, batch_leaderboard) = match req.batch_construct_seqs {
            Some(seqs) if !seqs.is_empty() => {
                let lb = self.evaluate_construct_batch(seqs)?;
                let count = lb.len();
                (Some(count), Some(lb))
            }
            _ => (None, None),
        };
        let dms_window = match req.dms_span_1idx {
            Some([col_start, col_end]) => Some(self.scan_windowed_dms(
                req.base_residues,
                col_start,
                col_end,
                req.dms_top_k,
            )?),
            None => None,
        };
        Ok(HoistedConstructSuiteReport {
            construct_fitness,
            batch_evaluated_count,
            batch_leaderboard,
            dms_window,
        })
    }

    fn scan_construct_mutations(&self, construct_residues: &[Residue]) -> MutatedSitesScan {
        if construct_residues.len() == self.centroid_residues.len() {
            let mut sites = Vec::new();
            let mut total_mutated_positions = 0u16;
            let mut delta_e_indep = 0.0f32;
            let mut ultraconserved_violations = 0u16;
            let mut worst_single: Option<ProjectedMutatedSite> = None;

            for (col_idx, (&wt_aa, &mut_aa)) in self
                .centroid_residues
                .iter()
                .zip(construct_residues.iter())
                .enumerate()
            {
                if mut_aa != wt_aa {
                    total_mutated_positions = total_mutated_positions.saturating_add(1);
                    let mut_idx = mut_aa.as_usize().min(19);
                    let site_delta = self.dms_delta_e[col_idx][mut_idx];
                    delta_e_indep += site_delta;

                    if self
                        .ultraconserved_flags
                        .get(col_idx)
                        .copied()
                        .unwrap_or(false)
                        && mut_aa
                            != self
                                .dominant_residues
                                .get(col_idx)
                                .copied()
                                .unwrap_or(wt_aa)
                    {
                        ultraconserved_violations = ultraconserved_violations.saturating_add(1);
                    }

                    let candidate_site = ProjectedMutatedSite {
                        col_idx,
                        wt_aa,
                        mut_aa,
                        indep_delta_e: site_delta,
                    };
                    if worst_single.is_none_or(|w| site_delta < w.indep_delta_e) {
                        worst_single = Some(candidate_site);
                    }

                    if sites.len() < 32 {
                        sites.push(candidate_site);
                    }
                }
            }

            MutatedSitesScan {
                sites,
                total_mutated_positions,
                delta_e_indep,
                ultraconserved_violations,
                worst_single,
            }
        } else {
            let construct_at_col = self.project_construct_to_centroid(construct_residues);
            self.collect_mutated_sites(&construct_at_col)
        }
    }

    fn collect_mutated_sites(&self, construct_at_col: &[Option<Residue>]) -> MutatedSitesScan {
        let mut sites = Vec::new();
        let mut total_mutated_positions = 0u16;
        let mut delta_e_indep = 0.0f32;
        let mut ultraconserved_violations = 0u16;
        let mut worst_single: Option<ProjectedMutatedSite> = None;

        for (col_idx, (&wt_aa, maybe_mut)) in self
            .centroid_residues
            .iter()
            .zip(construct_at_col.iter())
            .enumerate()
        {
            if let Some(mut_aa) = *maybe_mut
                && mut_aa != wt_aa
            {
                total_mutated_positions = total_mutated_positions.saturating_add(1);
                let mut_idx = mut_aa.as_usize().min(19);
                let site_delta = self.dms_delta_e[col_idx][mut_idx];
                delta_e_indep += site_delta;

                if self
                    .ultraconserved_flags
                    .get(col_idx)
                    .copied()
                    .unwrap_or(false)
                    && mut_aa
                        != self
                            .dominant_residues
                            .get(col_idx)
                            .copied()
                            .unwrap_or(wt_aa)
                {
                    ultraconserved_violations = ultraconserved_violations.saturating_add(1);
                }

                let candidate_site = ProjectedMutatedSite {
                    col_idx,
                    wt_aa,
                    mut_aa,
                    indep_delta_e: site_delta,
                };
                if worst_single.is_none_or(|w| site_delta < w.indep_delta_e) {
                    worst_single = Some(candidate_site);
                }

                if sites.len() < 32 {
                    sites.push(candidate_site);
                }
            }
        }

        MutatedSitesScan {
            sites,
            total_mutated_positions,
            delta_e_indep,
            ultraconserved_violations,
            worst_single,
        }
    }

    fn compute_epistatic_sum_and_worst_defect(
        &self,
        sites: &[ProjectedMutatedSite],
    ) -> (
        f32,
        Option<(ProjectedMutatedSite, ProjectedMutatedSite, f32)>,
    ) {
        if sites.len() < 2 || self.sampled_rows == 0 {
            return (0.0, None);
        }
        let mut delta_e_epistatic = 0.0f32;
        let mut worst_pair: Option<(ProjectedMutatedSite, ProjectedMutatedSite, f32)> = None;

        for (a_idx, &site_a) in sites.iter().enumerate() {
            for &site_b in sites.iter().skip(a_idx + 1) {
                let pair_epistatic = self.pairwise_site_epistasis(
                    site_a.col_idx,
                    site_a.wt_aa,
                    site_a.mut_aa,
                    site_b.col_idx,
                    site_b.wt_aa,
                    site_b.mut_aa,
                );
                delta_e_epistatic += pair_epistatic;
                let combined_pair_score =
                    site_a.indep_delta_e + site_b.indep_delta_e + pair_epistatic;
                if pair_epistatic < -0.05
                    && worst_pair.is_none_or(|(_, _, w)| combined_pair_score < w)
                {
                    worst_pair = Some((site_a, site_b, combined_pair_score));
                }
            }
        }

        (delta_e_epistatic, worst_pair)
    }

    #[inline]
    #[must_use]
    pub fn pairwise_site_epistasis(
        &self,
        col_a: usize,
        wt_a: Residue,
        mut_a: Residue,
        col_b: usize,
        wt_b: Residue,
        mut_b: Residue,
    ) -> f32 {
        if self.sampled_rows == 0 {
            return 0.0;
        }
        let masks_a = &self.col_residue_masks[col_a];
        let masks_b = &self.col_residue_masks[col_b];
        let non_gap_a = masks_a[NON_GAP_BITMASK_SLOT];
        let non_gap_b = masks_b[NON_GAP_BITMASK_SLOT];
        let n_ij = non_gap_a.and_popcnt(non_gap_b);
        if n_ij == 0 {
            return 0.0;
        }

        let mut_mask_a = masks_a[mut_a.as_usize().min(19)];
        let mut_mask_b = masks_b[mut_b.as_usize().min(19)];
        let wt_mask_a = masks_a[wt_a.as_usize().min(19)];
        let wt_mask_b = masks_b[wt_b.as_usize().min(19)];

        let c_mut_a = mut_mask_a.and_popcnt(non_gap_b);
        let c_mut_b = mut_mask_b.and_popcnt(non_gap_a);
        let c_mut_ab = mut_mask_a.and_popcnt(mut_mask_b);

        let c_wt_a = wt_mask_a.and_popcnt(non_gap_b);
        let c_wt_b = wt_mask_b.and_popcnt(non_gap_a);
        let c_wt_ab = wt_mask_a.and_popcnt(wt_mask_b);

        let mut_log2 = pairwise_epistatic_log2_bits(c_mut_ab, c_mut_a, c_mut_b, n_ij);
        let wt_log2 = pairwise_epistatic_log2_bits(c_wt_ab, c_wt_a, c_wt_b, n_ij);
        0.25 * (mut_log2 - wt_log2).clamp(-2.5, 2.5)
    }

    fn resolve_base_reference_columns(&self, base_residues: Option<&[Residue]>) -> Vec<Residue> {
        let Some(residues) = base_residues else {
            return self.centroid_residues.clone();
        };
        if residues.is_empty() {
            return self.centroid_residues.clone();
        }
        let projected = self.project_construct_to_centroid(residues);
        self.centroid_residues
            .iter()
            .zip(projected.iter())
            .map(|(&wt, maybe_r)| maybe_r.unwrap_or(wt))
            .collect()
    }

    fn compute_window_lock_mask(&self, start_0idx: usize, end_0idx: usize) -> (u64, u16) {
        let mut mask = 0u64;
        let mut locked = 0u16;
        for (offset, col_idx) in (start_0idx..=end_0idx).enumerate() {
            if self
                .ultraconserved_flags
                .get(col_idx)
                .copied()
                .unwrap_or(false)
            {
                if offset < 64 {
                    mask |= 1u64 << offset;
                }
                locked += 1;
            }
        }
        (mask, locked)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Window column indices <= 65535 and evaluated single mutants <= 1216 fit in u16/u32"
    )]
    fn sweep_window_single_mutants(
        &self,
        base_col_residues: &[Residue],
        start_0idx: usize,
        end_0idx: usize,
    ) -> (Vec<DmsSingleMutantEntry>, u32) {
        let existing_mutations: Vec<(usize, Residue, Residue)> = self
            .centroid_residues
            .iter()
            .zip(base_col_residues.iter())
            .enumerate()
            .filter_map(|(c, (&wt, &cur))| (wt != cur).then_some((c, wt, cur)))
            .take(32)
            .collect();

        let window_len = end_0idx - start_0idx + 1;
        let mut singles = Vec::with_capacity(window_len * 19);
        for (col_idx, &ref_aa) in base_col_residues
            .iter()
            .enumerate()
            .take(end_0idx + 1)
            .skip(start_0idx)
        {
            let wt_aa = self.centroid_residues[col_idx];
            let ref_delta = self.dms_delta_e[col_idx][ref_aa.as_usize().min(19)];
            let ultraconserved = self
                .ultraconserved_flags
                .get(col_idx)
                .copied()
                .unwrap_or(false);
            let col_1idx = (col_idx + 1) as u16;
            let ref_char = ref_aa.to_char();

            for &cand_aa in &Residue::ALL[..20] {
                if cand_aa == ref_aa {
                    continue;
                }
                let cand_delta = self.dms_delta_e[col_idx][cand_aa.as_usize()];
                let delta_log_odds = cand_delta - ref_delta;
                let mut epistatic_penalty = 0.0f32;
                for &(other_col, other_wt, other_mut) in &existing_mutations {
                    if other_col != col_idx {
                        epistatic_penalty += self.pairwise_site_epistasis(
                            col_idx, wt_aa, cand_aa, other_col, other_wt, other_mut,
                        );
                    }
                }
                let composite_score = delta_log_odds + epistatic_penalty;
                let mut_char = cand_aa.to_char();
                singles.push(DmsSingleMutantEntry {
                    rank: 0,
                    col: col_1idx,
                    wt_aa: ref_char,
                    mut_aa: mut_char,
                    mutation_code: format!("{ref_char}{col_1idx}{mut_char}"),
                    composite_score,
                    delta_log_odds,
                    epistatic_penalty,
                    ultraconserved,
                });
            }
        }
        let evaluated = singles.len() as u32;
        (singles, evaluated)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Window column indices <= 65535 fit in u16"
    )]
    fn sweep_window_double_mutants(
        &self,
        base_col_residues: &[Residue],
        start_0idx: usize,
        end_0idx: usize,
    ) -> (Vec<DmsDoubleMutantEntry>, u32) {
        if self.sampled_rows == 0 || start_0idx > end_0idx {
            return (Vec::new(), 0);
        }

        let candidate_pairs = self.select_window_coupled_column_pairs(start_0idx, end_0idx);
        let mut doubles = Vec::new();
        let mut evaluated_double_mutants = 0u32;

        for (col_a, col_b, mi_apc_bits) in candidate_pairs {
            let ref_a = base_col_residues[col_a];
            let ref_b = base_col_residues[col_b];
            let base_delta_a = self.dms_delta_e[col_a][ref_a.as_usize().min(19)];
            let base_delta_b = self.dms_delta_e[col_b][ref_b.as_usize().min(19)];
            let col_a_1idx = (col_a + 1) as u16;
            let col_b_1idx = (col_b + 1) as u16;
            let wt_char_a = ref_a.to_char();
            let wt_char_b = ref_b.to_char();

            let masks_a = &self.col_residue_masks[col_a];
            let masks_b = &self.col_residue_masks[col_b];
            let non_gap_a = masks_a[NON_GAP_BITMASK_SLOT];
            let non_gap_b = masks_b[NON_GAP_BITMASK_SLOT];
            let n_ij = non_gap_a.and_popcnt(non_gap_b);
            if n_ij == 0 {
                continue;
            }

            for &mut_a in &Residue::ALL[..20] {
                if mut_a == ref_a {
                    continue;
                }
                let mut_mask_a = masks_a[mut_a.as_usize()];
                let c_mut_a = mut_mask_a.and_popcnt(non_gap_b);
                if c_mut_a == 0 {
                    continue;
                }
                let delta_a = self.dms_delta_e[col_a][mut_a.as_usize()] - base_delta_a;

                for &mut_b in &Residue::ALL[..20] {
                    if mut_b == ref_b {
                        continue;
                    }
                    evaluated_double_mutants = evaluated_double_mutants.saturating_add(1);
                    let mut_mask_b = masks_b[mut_b.as_usize()];
                    let c_mut_ab = mut_mask_a.and_popcnt(mut_mask_b);
                    if c_mut_ab == 0 {
                        continue;
                    }
                    let c_mut_b = mut_mask_b.and_popcnt(non_gap_a);
                    let mut_log2 = pairwise_epistatic_log2_bits(c_mut_ab, c_mut_a, c_mut_b, n_ij);
                    let epistatic_synergy = 0.25 * mut_log2.clamp(-2.5, 2.5);
                    if epistatic_synergy <= 0.0 {
                        continue;
                    }
                    let delta_b = self.dms_delta_e[col_b][mut_b.as_usize()] - base_delta_b;
                    let delta_log_odds = delta_a + delta_b;
                    let composite_score = delta_log_odds + epistatic_synergy;
                    let mut_char_a = mut_a.to_char();
                    let mut_char_b = mut_b.to_char();

                    doubles.push(DmsDoubleMutantEntry {
                        rank: 0,
                        col_i: col_a_1idx,
                        wt_i: wt_char_a,
                        mut_i: mut_char_a,
                        col_j: col_b_1idx,
                        wt_j: wt_char_b,
                        mut_j: mut_char_b,
                        mutation_code: format!(
                            "{wt_char_a}{col_a_1idx}{mut_char_a}+{wt_char_b}{col_b_1idx}{mut_char_b}"
                        ),
                        composite_score,
                        delta_log_odds,
                        epistatic_synergy,
                        mutual_info_apc_bits: mi_apc_bits,
                    });
                }
            }
        }

        (doubles, evaluated_double_mutants)
    }

    fn select_window_coupled_column_pairs(
        &self,
        start_0idx: usize,
        end_0idx: usize,
    ) -> Vec<(usize, usize, f32)> {
        let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
        for c in &self.epistasis_report.top_couplings {
            let ci = usize::from(c.col_i.0);
            let cj = usize::from(c.col_j.0);
            let (lo, hi) = if ci <= cj { (ci, cj) } else { (cj, ci) };
            let in_window =
                (lo >= start_0idx && lo <= end_0idx) || (hi >= start_0idx && hi <= end_0idx);
            if in_window && !pairs.iter().any(|&(a, b, _)| a == lo && b == hi) {
                pairs.push((lo, hi, c.mi_apc_bits));
                if pairs.len() >= 24 {
                    return pairs;
                }
            }
        }

        let polymorphic_cols: Vec<usize> = (start_0idx..=end_0idx)
            .filter(|&col_idx| {
                self.col_residue_masks.get(col_idx).is_some_and(|masks| {
                    masks[..20].iter().filter(|m| !m.is_empty()).take(2).count() >= 2
                })
            })
            .collect();

        for (i, &a) in polymorphic_cols.iter().enumerate() {
            for &b in polymorphic_cols.iter().skip(i + 1) {
                if pairs.len() >= 24 {
                    return pairs;
                }
                if !pairs.iter().any(|&(x, y, _)| x == a && y == b) {
                    pairs.push((a, b, 0.0));
                }
            }
        }
        pairs
    }
}

/// Parses a single candidate construct string, supporting optional `"label:SEQUENCE"` or
/// inline FASTA `">label\nSEQUENCE"` headers, and validates length bounds (`1..=MAX_CONSTRUCT_SEQ_LEN`).
pub fn parse_labeled_construct_sequence(
    raw: &str,
    default_idx: usize,
) -> anyhow::Result<(String, Vec<Residue>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Candidate construct sequence at index {default_idx} is empty");
    }

    let (label, seq_body) = if let Some(rest) = trimmed.strip_prefix('>') {
        if let Some((hdr, body)) = rest.split_once('\n') {
            let lbl = hdr.split_whitespace().next().unwrap_or("").trim();
            let resolved = if lbl.is_empty() {
                format!("construct_{default_idx}")
            } else {
                lbl.to_string()
            };
            (resolved, body)
        } else {
            anyhow::bail!(
                "FASTA header at construct index {default_idx} is missing sequence lines"
            );
        }
    } else if let Some((prefix, body)) = trimmed.split_once(':') {
        let lbl = prefix.trim();
        let resolved = if lbl.is_empty() {
            format!("construct_{default_idx}")
        } else {
            lbl.to_string()
        };
        (resolved, body)
    } else {
        (format!("construct_{default_idx}"), trimmed)
    };

    let residues: Vec<Residue> = seq_body
        .bytes()
        .filter(|b| !b.is_ascii_whitespace() && *b != b'-' && *b != b'.')
        .filter_map(Residue::from_ascii)
        .collect();

    if residues.is_empty() {
        anyhow::bail!(
            "Candidate construct '{label}' (index {default_idx}) contains 0 valid amino-acid residues"
        );
    }
    if residues.len() > MAX_CONSTRUCT_SEQ_LEN {
        anyhow::bail!(
            "Candidate construct '{label}' length {} exceeds maximum allowed ({MAX_CONSTRUCT_SEQ_LEN})",
            residues.len()
        );
    }

    Ok((label, residues))
}

/// Parses a multi-record FASTA text stream into `"label:SEQUENCE"` strings bounded by [`MAX_CONSTRUCT_BATCH_SIZE`].
pub fn parse_batch_fasta_constructs(fasta_text: &str) -> anyhow::Result<Vec<String>> {
    let mut out = Vec::new();
    let mut cur_label: Option<String> = None;
    let mut cur_seq = String::new();

    for raw_line in fasta_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(hdr) = line.strip_prefix('>') {
            if let Some(lbl) = cur_label.take() {
                if !cur_seq.is_empty() {
                    out.push(format!("{lbl}:{cur_seq}"));
                    cur_seq.clear();
                }
            } else if !cur_seq.is_empty() {
                out.push(cur_seq.clone());
                cur_seq.clear();
            }
            let id = hdr
                .split_whitespace()
                .next()
                .unwrap_or("construct")
                .replace(':', "_");
            cur_label = Some(id);
        } else if cur_label.is_some() {
            cur_seq.push_str(line);
        } else {
            out.push(line.to_string());
        }
    }

    if let Some(lbl) = cur_label.take() {
        if !cur_seq.is_empty() {
            out.push(format!("{lbl}:{cur_seq}"));
        }
    } else if !cur_seq.is_empty() {
        out.push(cur_seq);
    }

    if out.is_empty() {
        anyhow::bail!("Batch construct FASTA input contains no sequences");
    }
    if out.len() > MAX_CONSTRUCT_BATCH_SIZE {
        anyhow::bail!(
            "Batch construct FASTA contains {} sequences, exceeding maximum ({MAX_CONSTRUCT_BATCH_SIZE})",
            out.len()
        );
    }
    Ok(out)
}

/// Parses a `"START..END"` or `"START-END"` or `"START:END"` 1-indexed inclusive DMS column window specification.
pub fn parse_dms_window_spec(spec: &str) -> anyhow::Result<[u16; 2]> {
    let trimmed = spec.trim();
    let parts = trimmed
        .split_once("..")
        .or_else(|| trimmed.split_once('-'))
        .or_else(|| trimmed.split_once(':'));
    let Some((s_str, e_str)) = parts else {
        anyhow::bail!(
            "Invalid DMS window '{trimmed}': expected 1-indexed inclusive 'START..END' (e.g. '1..32')"
        );
    };
    let start: u16 = s_str
        .trim()
        .strip_prefix('=')
        .unwrap_or(s_str.trim())
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid DMS window start column in '{trimmed}'"))?;
    let end: u16 = e_str
        .trim()
        .strip_prefix('=')
        .unwrap_or(e_str.trim())
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid DMS window end column in '{trimmed}'"))?;
    if start == 0 || end < start || (end - start + 1) > MAX_DMS_WINDOW_COLS {
        anyhow::bail!(
            "Invalid DMS window '{trimmed}': must satisfy 1 <= start <= end and width <= {MAX_DMS_WINDOW_COLS}"
        );
    }
    Ok([start, end])
}

fn format_top_defect(
    sites: &[ProjectedMutatedSite],
    worst_single: Option<ProjectedMutatedSite>,
    worst_pair: Option<(ProjectedMutatedSite, ProjectedMutatedSite, f32)>,
) -> String {
    if sites.is_empty() {
        return "WT".to_string();
    }
    if let Some((sa, sb, pair_score)) = worst_pair
        && pair_score < worst_single.map_or(0.0, |s| s.indep_delta_e)
    {
        return format!(
            "{}{}{}+{}{}{} ({pair_score:+.2})",
            sa.wt_aa.to_char(),
            sa.col_idx + 1,
            sa.mut_aa.to_char(),
            sb.wt_aa.to_char(),
            sb.col_idx + 1,
            sb.mut_aa.to_char(),
        );
    }
    if let Some(single) = worst_single {
        return format!(
            "{}{}{} ({:+.2})",
            single.wt_aa.to_char(),
            single.col_idx + 1,
            single.mut_aa.to_char(),
            single.indep_delta_e,
        );
    }
    "WT".to_string()
}

/// Smooth coverage damping pseudocount ($\kappa = 10.0$) applied to raw non-gap Mutual Information
/// $w_{ij} = N_{ij} / (N_{ij} + \kappa)$ prior to Dunn et al. (2008) Average Product Correction (`RM-51`).
pub const MI_COVERAGE_DAMPING_KAPPA: f64 = 10.0;

/// Symmetric Bayesian Dirichlet total pseudocount concentration ($\lambda = 1.0$) for
/// pairwise epistatic construct fitness scoring (`RM-52`).
pub const EPISTASIS_DIRICHLET_LAMBDA: f32 = 1.0;

/// Precomputed wildtype, mutant, and canonical non-gap occurrence bitmasks at a single mutated column.
#[derive(Copy, Clone, Debug, Default)]
struct SiteSampledMasks {
    col_idx: usize,
    wt_byte: u8,
    mut_byte: u8,
    wt_mask: SampledRowBitmask,
    mut_mask: SampledRowBitmask,
    non_gap_mask: SampledRowBitmask,
}

/// Computes single-site marginal probabilities `(p_a, p_b)` and joint probability `p_ab`
/// under the symmetric Bayesian Dirichlet independent product prior ($\lambda = 1.0$)
/// over `n_ij` co-occurring non-gap rows (`RM-52`).
///
/// - `p_a = (c_a + lambda / 20.0) / (n_ij + lambda)`
/// - `p_b = (c_b + lambda / 20.0) / (n_ij + lambda)`
/// - `p_ab = (c_ab + lambda * p_a * p_b) / (n_ij + lambda)` when both single-site
///   states are empirically observed (`c_a > 0 && c_b > 0`), and `p_ab = p_a * p_b` when
///   either single-site marginal is unobserved (`c_a == 0 || c_b == 0 => c_ab == 0`).
#[inline]
#[must_use]
pub fn dirichlet_epistatic_probs(c_ab: u32, c_a: u32, c_b: u32, n_ij: u32) -> (f32, f32, f32) {
    const LAMBDA: f32 = EPISTASIS_DIRICHLET_LAMBDA;
    const AA_PRIOR: f32 = LAMBDA / 20.0;
    let inv_denom = 1.0 / ((n_ij as f32) + LAMBDA);
    let p_a = ((c_a as f32) + AA_PRIOR) * inv_denom;
    let p_b = ((c_b as f32) + AA_PRIOR) * inv_denom;
    let p_ind = p_a * p_b;
    let p_ab = if c_ab == 0 && (c_a == 0 || c_b == 0) {
        p_ind
    } else {
        ((c_ab as f32) + LAMBDA * p_ind) * inv_denom
    };
    (p_a, p_b, p_ab)
}

/// Computes the pairwise log-odds epistatic enrichment `log2(p_ab / (p_a * p_b))` in bits
/// under the symmetric Bayesian Dirichlet product prior (`RM-52`).
#[inline]
#[must_use]
pub fn pairwise_epistatic_log2_bits(c_ab: u32, c_a: u32, c_b: u32, n_ij: u32) -> f32 {
    if n_ij == 0 || (c_ab == 0 && (c_a == 0 || c_b == 0)) {
        return 0.0;
    }
    let (p_a, p_b, p_ab) = dirichlet_epistatic_probs(c_ab, c_a, c_b, n_ij);
    let p_ind = p_a * p_b;
    if p_ind <= 0.0 || p_ab <= 0.0 {
        0.0
    } else {
        (p_ab / p_ind).log2()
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

    /// Builds a cache-resident [`HoistedClusterEpistasisTable`] (`L × 21` `SampledRowBitmask`s, `672 B/col`)
    /// in a single pass over up to `256` sampled MSA rows (`RM-43` / `INV-HOIST-TABLE-CACHE-1`).
    fn build_hoisted_epistasis_table(
        &self,
        cluster_id: ClusterId,
        clade_profile: &CladeConservationProfile,
        filtered_seqs: Option<&RoaringBitmap>,
        epistasis_report: Option<ColumnEpistasisReport>,
    ) -> anyhow::Result<HoistedClusterEpistasisTable>;
}

impl<S: VaultStorage> VaultEpistasisExt<S> for VaultReader<S> {
    /// Computes APC-corrected pairwise mutual information ($MI_{ij}^{\text{APC}}$, Dunn et al. 2008)
    /// across up to `max_active_cols` variable columns of `cluster_id`, annotating 3D $C_\alpha - C_\alpha$
    /// distances from Section 6/7 when available.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Active column count m <= 128 and evaluated_seqs <= 512 fit in u16/u32"
    )]
    fn compute_column_epistasis(
        &self,
        cluster_id: ClusterId,
        filtered_seqs: Option<&RoaringBitmap>,
        max_active_cols: usize,
        top_k: usize,
    ) -> anyhow::Result<ColumnEpistasisReport> {
        let clade = self.compute_filtered_column_profile(cluster_id, filtered_seqs)?;
        let c_len = clade.columns.len();
        if c_len < 2 || clade.matched_seq_count == 0 {
            return Ok(ColumnEpistasisReport {
                cluster_id,
                evaluated_seqs: clade.matched_seq_count,
                active_columns: 0,
                top_couplings: Vec::new(),
            });
        }

        let ranked_cols = select_ranked_epistasis_columns(&clade, max_active_cols);
        let m = ranked_cols.len();

        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;

        let seq_range = meta.seq_id_range();
        let matched_ids: Vec<u32> = match filtered_seqs {
            Some(bm) => bm.range(seq_range).take(512).collect(),
            None => seq_range.take(512).collect(),
        };
        let n_eval = matched_ids.len();
        if n_eval == 0 {
            return Ok(ColumnEpistasisReport {
                cluster_id,
                evaluated_seqs: 0,
                active_columns: m as u16,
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

        // Alphabet size = 21 (0..20 canonical residues, 20 = gap or non-canonical)
        let mut active_matrix = Vec::with_capacity(n_eval * m);
        let max_active_col = ranked_cols.last().copied().unwrap_or(0);
        let mut col_bytes_buf = vec![CENTROID_GAP_BYTE; max_active_col + 1];
        let tables = &view.header().global_rans_cdfs;
        let luts = self.decode_luts();

        for &raw_id in &matched_ids {
            let Some((entry, role)) = SeqId::new(raw_id)
                .and_then(|seq_id| view.resolve_cluster_member(cluster_id, &meta, seq_id))
            else {
                continue;
            };
            match role {
                ClusterMemberRole::Centroid => {
                    for &c in &ranked_cols {
                        active_matrix.push(profile.residues[c].as_u8().min(20));
                    }
                }
                ClusterMemberRole::DeltaRecord { .. } => {
                    if let Some(rec) = role.slice_from_block(&block_bytes) {
                        let ctx = DeltaDecodeContext {
                            tables,
                            luts,
                            centroid: &profile.residues,
                            col_entropy_bins: &profile.entropy_bins,
                            pct_id_to_centroid: entry.pct_id_to_centroid,
                        };
                        if decode_record_to_centroid_columns_prefix_with_lut_into(
                            &ctx,
                            rec,
                            &mut col_bytes_buf,
                            max_active_col,
                        )
                        .is_ok()
                        {
                            for &c in &ranked_cols {
                                let byte = col_bytes_buf[c];
                                active_matrix.push(if byte == CENTROID_GAP_BYTE {
                                    20u8
                                } else {
                                    byte.min(20)
                                });
                            }
                        }
                    }
                }
            }
        }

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
        let profile = self.unpack_centroid_profile(cluster_id)?;
        let c_len = profile.residues.len();
        if c_len == 0 || construct_residues.is_empty() || clade_profile.columns.len() != c_len {
            return Ok(ConstructFitnessSummary::default());
        }

        let construct_at_col =
            project_residues_onto_centroid(&profile.residues, construct_residues);
        let (mut site_masks, total_mutated_positions, delta_e_indep) =
            collect_unhoisted_mutated_sites(&profile.residues, clade_profile, &construct_at_col);
        if site_masks.is_empty() {
            return Ok(ConstructFitnessSummary::default());
        }

        let delta_e_epistatic = if site_masks.len() >= 2 {
            populate_unhoisted_site_masks(self, cluster_id, &profile, &mut site_masks);
            sum_unhoisted_pairwise_epistasis(&site_masks)
        } else {
            0.0
        };

        let delta_e_total = delta_e_indep + delta_e_epistatic;
        let effect_class = MutationalEffectClass::from_delta_e(delta_e_total);
        Ok(ConstructFitnessSummary {
            mutated_positions: total_mutated_positions,
            delta_e_indep,
            delta_e_epistatic,
            delta_e_total,
            effect_class,
        })
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Sampled row count <= 256 fits in u16"
    )]
    fn build_hoisted_epistasis_table(
        &self,
        cluster_id: ClusterId,
        clade_profile: &CladeConservationProfile,
        filtered_seqs: Option<&RoaringBitmap>,
        epistasis_report: Option<ColumnEpistasisReport>,
    ) -> anyhow::Result<HoistedClusterEpistasisTable> {
        let profile = self.unpack_centroid_profile(cluster_id)?;
        let c_len = profile.residues.len();
        let dms_delta_e: Vec<[f32; 20]> = clade_profile
            .columns
            .iter()
            .map(|c| c.dms_delta_e)
            .collect();
        let ultraconserved_flags: Vec<bool> = clade_profile
            .columns
            .iter()
            .map(super::conservation::ColumnConservationStats::is_ultraconserved)
            .collect();
        let dominant_residues: Vec<Residue> = clade_profile
            .columns
            .iter()
            .map(|c| c.dominant_residue)
            .collect();

        let mut col_residue_masks = vec![[SampledRowBitmask::default(); 21]; c_len];
        let sampled_rows = populate_sampled_column_bitmasks(
            self,
            cluster_id,
            &profile,
            filtered_seqs,
            &mut col_residue_masks,
        );

        let resolved_report = epistasis_report.unwrap_or_else(|| {
            compute_epistasis_report_from_bitmasks(
                cluster_id,
                clade_profile,
                &col_residue_masks,
                sampled_rows,
                32,
                16,
            )
        });

        Ok(HoistedClusterEpistasisTable {
            cluster_id,
            centroid_residues: profile.residues,
            sampled_rows: sampled_rows as u16,
            col_residue_masks,
            dms_delta_e,
            ultraconserved_flags,
            dominant_residues,
            epistasis_report: resolved_report,
        })
    }
}

fn project_residues_onto_centroid(
    centroid_residues: &[Residue],
    construct_residues: &[Residue],
) -> Vec<Option<Residue>> {
    let c_len = centroid_residues.len();
    let mut construct_at_col: Vec<Option<Residue>> = vec![None; c_len];
    if construct_residues.len() == c_len {
        for (c, &r) in construct_residues.iter().enumerate() {
            construct_at_col[c] = Some(r);
        }
    } else {
        let aln = align_query_to_centroid(centroid_residues, construct_residues);
        let mut ins_dummy = vec![0u16; c_len];
        project_delta_columns(
            centroid_residues,
            &aln.query_to_centroid,
            &mut construct_at_col,
            &mut ins_dummy,
        );
    }
    construct_at_col
}

fn collect_unhoisted_mutated_sites(
    centroid_residues: &[Residue],
    clade_profile: &CladeConservationProfile,
    construct_at_col: &[Option<Residue>],
) -> (Vec<SiteSampledMasks>, u16, f32) {
    let mut site_masks: Vec<SiteSampledMasks> = Vec::new();
    let mut total_mutated_positions = 0u16;
    let mut delta_e_indep = 0.0f32;
    for (col_idx, (&wt_aa, maybe_mut)) in centroid_residues
        .iter()
        .zip(construct_at_col.iter())
        .enumerate()
    {
        if let Some(mut_aa) = *maybe_mut
            && mut_aa != wt_aa
        {
            total_mutated_positions = total_mutated_positions.saturating_add(1);
            let mut_idx = mut_aa.as_usize().min(19);
            delta_e_indep += clade_profile.columns[col_idx].dms_delta_e[mut_idx];
            if site_masks.len() < 32 {
                site_masks.push(SiteSampledMasks {
                    col_idx,
                    wt_byte: wt_aa.as_u8(),
                    mut_byte: mut_aa.as_u8(),
                    wt_mask: SampledRowBitmask::default(),
                    mut_mask: SampledRowBitmask::default(),
                    non_gap_mask: SampledRowBitmask::default(),
                });
            }
        }
    }
    (site_masks, total_mutated_positions, delta_e_indep)
}

/// Samples up to [`MAX_EPISTASIS_SAMPLED_ROWS`] (`256`) sequence IDs across `seq_range`
/// using deterministic even striding `(0..sample_n).map(|s| (s * member_count) / sample_n)`.
fn sample_strided_cluster_seq_ids(
    seq_range: core::ops::Range<u32>,
    filtered_seqs: Option<&RoaringBitmap>,
) -> Vec<u32> {
    if let Some(bm) = filtered_seqs {
        let all: Vec<u32> = bm.range(seq_range).collect();
        let member_count = all.len();
        if member_count <= MAX_EPISTASIS_SAMPLED_ROWS {
            return all;
        }
        let sample_n = MAX_EPISTASIS_SAMPLED_ROWS;
        (0..sample_n)
            .map(|s| all[(s * member_count) / sample_n])
            .collect()
    } else {
        let member_count = seq_range.len();
        if member_count <= MAX_EPISTASIS_SAMPLED_ROWS {
            return seq_range.collect();
        }
        let sample_n = MAX_EPISTASIS_SAMPLED_ROWS;
        (0..sample_n)
            .map(|s| {
                let offset = u32::try_from((s * member_count) / sample_n).unwrap_or(0);
                seq_range.start + offset
            })
            .collect()
    }
}

fn populate_unhoisted_site_masks<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    profile: &pvault_storage::reader::CentroidProfile,
    site_masks: &mut [SiteSampledMasks],
) {
    let Some(meta) = reader.cluster_meta(cluster_id) else {
        return;
    };
    if meta.member_count <= 1 {
        return;
    }
    let Some(extent) = meta.delta_extent() else {
        return;
    };
    let Ok(block_bytes) = reader.storage().fetch_extent(extent) else {
        return;
    };

    let view = reader.index_view();
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();
    let max_mut_col = site_masks.last().map_or(0, |s| s.col_idx);
    let mut sampled_rows = 0usize;
    let mut col_bytes_buf = vec![CENTROID_GAP_BYTE; max_mut_col + 1];

    for raw_id in sample_strided_cluster_seq_ids(meta.seq_id_range(), None) {
        if sampled_rows >= MAX_EPISTASIS_SAMPLED_ROWS {
            break;
        }
        let Some(seq_id) = SeqId::new(raw_id) else {
            continue;
        };
        let Some((entry, role)) = view.resolve_cluster_member(cluster_id, &meta, seq_id) else {
            continue;
        };
        match role {
            ClusterMemberRole::Centroid => {
                for site in &mut *site_masks {
                    let b = profile.residues[site.col_idx].as_u8();
                    if b < 20 {
                        site.non_gap_mask.set(sampled_rows);
                    }
                    if b == site.mut_byte {
                        site.mut_mask.set(sampled_rows);
                    }
                    if b == site.wt_byte {
                        site.wt_mask.set(sampled_rows);
                    }
                }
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
                    && decode_record_to_centroid_columns_prefix_with_lut_into(
                        &ctx,
                        rec,
                        &mut col_bytes_buf,
                        max_mut_col,
                    )
                    .is_ok()
                {
                    for site in &mut *site_masks {
                        let b = col_bytes_buf[site.col_idx];
                        if b < 20 {
                            site.non_gap_mask.set(sampled_rows);
                        }
                        if b == site.mut_byte {
                            site.mut_mask.set(sampled_rows);
                        }
                        if b == site.wt_byte {
                            site.wt_mask.set(sampled_rows);
                        }
                    }
                    sampled_rows += 1;
                }
            }
        }
    }
}

fn sum_unhoisted_pairwise_epistasis(site_masks: &[SiteSampledMasks]) -> f32 {
    let mut delta_e_epistatic = 0.0f32;
    for (a, &site_a) in site_masks.iter().enumerate() {
        for site_b in site_masks.iter().skip(a + 1) {
            let n_ij = site_a.non_gap_mask.and_popcnt(site_b.non_gap_mask);
            if n_ij == 0 {
                continue;
            }
            let c_mut_a = site_a.mut_mask.and_popcnt(site_b.non_gap_mask);
            let c_mut_b = site_b.mut_mask.and_popcnt(site_a.non_gap_mask);
            let c_mut_ab = site_a.mut_mask.and_popcnt(site_b.mut_mask);

            let c_wt_a = site_a.wt_mask.and_popcnt(site_b.non_gap_mask);
            let c_wt_b = site_b.wt_mask.and_popcnt(site_a.non_gap_mask);
            let c_wt_ab = site_a.wt_mask.and_popcnt(site_b.wt_mask);

            let mut_log2 = pairwise_epistatic_log2_bits(c_mut_ab, c_mut_a, c_mut_b, n_ij);
            let wt_log2 = pairwise_epistatic_log2_bits(c_wt_ab, c_wt_a, c_wt_b, n_ij);
            let j_term = (mut_log2 - wt_log2).clamp(-2.5, 2.5);
            delta_e_epistatic += 0.25 * j_term;
        }
    }
    delta_e_epistatic
}

fn populate_sampled_column_bitmasks<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    profile: &pvault_storage::reader::CentroidProfile,
    filtered_seqs: Option<&RoaringBitmap>,
    col_residue_masks: &mut [[SampledRowBitmask; 21]],
) -> usize {
    let c_len = profile.residues.len();
    let mut sampled_rows = 0usize;
    if c_len == 0 {
        return 0;
    }
    let Some(meta) = reader.cluster_meta(cluster_id) else {
        return 0;
    };
    if meta.member_count <= 1 {
        return 0;
    }
    let Some(extent) = meta.delta_extent() else {
        return 0;
    };
    let Ok(block_bytes) = reader.storage().fetch_extent(extent) else {
        return 0;
    };

    let view = reader.index_view();
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();
    let max_col = c_len - 1;
    let mut col_bytes_buf = vec![CENTROID_GAP_BYTE; c_len];
    let sampled_ids = sample_strided_cluster_seq_ids(meta.seq_id_range(), filtered_seqs);

    for raw_id in sampled_ids {
        if sampled_rows >= MAX_EPISTASIS_SAMPLED_ROWS {
            break;
        }
        let Some(seq_id) = SeqId::new(raw_id) else {
            continue;
        };
        let Some((entry, role)) = view.resolve_cluster_member(cluster_id, &meta, seq_id) else {
            continue;
        };
        match role {
            ClusterMemberRole::Centroid => {
                let word = sampled_rows >> 6;
                let bit_mask = 1u64 << (sampled_rows & 63);
                for (col_masks, &res) in col_residue_masks.iter_mut().zip(profile.residues.iter()) {
                    let b = res.as_u8() as usize;
                    if b < 20 {
                        col_masks[b].0[word] |= bit_mask;
                        col_masks[NON_GAP_BITMASK_SLOT].0[word] |= bit_mask;
                    }
                }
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
                    && decode_record_to_centroid_columns_prefix_with_lut_into(
                        &ctx,
                        rec,
                        &mut col_bytes_buf,
                        max_col,
                    )
                    .is_ok()
                {
                    let word = sampled_rows >> 6;
                    let bit_mask = 1u64 << (sampled_rows & 63);
                    for (col_masks, &byte) in col_residue_masks.iter_mut().zip(col_bytes_buf.iter())
                    {
                        let b = byte as usize;
                        if b < 20 {
                            col_masks[b].0[word] |= bit_mask;
                            col_masks[NON_GAP_BITMASK_SLOT].0[word] |= bit_mask;
                        }
                    }
                    sampled_rows += 1;
                }
            }
        }
    }
    sampled_rows
}

fn select_ranked_epistasis_columns(
    clade: &CladeConservationProfile,
    max_active_cols: usize,
) -> Vec<usize> {
    let c_len = clade.columns.len();
    let cap_cols = max_active_cols.clamp(2, 128).min(c_len);
    if c_len <= cap_cols {
        (0..c_len).collect()
    } else {
        let mut col_sel = pvault_core::sort::TopKU64Selector::with_capacity(cap_cols);
        for (col_idx, col) in clade.columns.iter().enumerate() {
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
    reason = "Active column count m <= 128 and sampled_rows <= 256 fit in u16/u32"
)]
fn compute_epistasis_report_from_bitmasks(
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
            top_couplings: Vec::new(),
        };
    }

    let mi_matrix = compute_damped_mi_matrix_from_bitmasks(col_residue_masks, &ranked_cols);
    let top_couplings = select_top_apc_couplings_from_mi_matrix(&mi_matrix, &ranked_cols, top_k);
    ColumnEpistasisReport {
        cluster_id,
        evaluated_seqs: sampled_rows as u32,
        active_columns: m as u16,
        top_couplings,
    }
}

struct BitmaskMiLookups {
    log2_count: [f64; MAX_EPISTASIS_SAMPLED_ROWS + 1],
    count_log2_count: [f64; MAX_EPISTASIS_SAMPLED_ROWS + 1],
}

#[expect(
    clippy::cast_precision_loss,
    reason = "k <= 256 fits losslessly in f64"
)]
static BITMASK_MI_LOOKUPS: std::sync::LazyLock<BitmaskMiLookups> = std::sync::LazyLock::new(|| {
    let mut log2_count = [0.0f64; MAX_EPISTASIS_SAMPLED_ROWS + 1];
    let mut count_log2_count = [0.0f64; MAX_EPISTASIS_SAMPLED_ROWS + 1];
    for k in 1..=MAX_EPISTASIS_SAMPLED_ROWS {
        let kf = k as f64;
        let l2 = kf.log2();
        log2_count[k] = l2;
        count_log2_count[k] = kf * l2;
    }
    BitmaskMiLookups {
        log2_count,
        count_log2_count,
    }
});

fn compute_damped_mi_matrix_from_bitmasks(
    col_residue_masks: &[[SampledRowBitmask; 21]],
    ranked_cols: &[usize],
) -> Vec<f64> {
    let m = ranked_cols.len();
    let mut mi_matrix = vec![0.0f64; m * m];
    if m < 2 {
        return mi_matrix;
    }

    let luts = &*BITMASK_MI_LOOKUPS;
    let mut obs_slab = vec![SampledRowBitmask::default(); m * 20];
    let mut obs_counts = vec![0u8; m];
    for (slot_idx, &col_idx) in ranked_cols.iter().enumerate() {
        if let Some(masks) = col_residue_masks.get(col_idx) {
            let mut count = 0usize;
            let base = slot_idx * 20;
            for &mask in &masks[..20] {
                if !mask.is_empty() {
                    obs_slab[base + count] = mask;
                    count += 1;
                }
            }
            obs_counts[slot_idx] = u8::try_from(count).unwrap_or(0);
        }
    }

    let mut marg_a = [0u32; 20];
    let mut marg_b = [0u32; 20];

    for a in 0..m {
        let len_a = usize::from(obs_counts[a]);
        if len_a < 2 {
            continue;
        }
        let obs_a = &obs_slab[a * 20..a * 20 + len_a];
        let non_gap_a = col_residue_masks[ranked_cols[a]][NON_GAP_BITMASK_SLOT];

        for b in (a + 1)..m {
            let len_b = usize::from(obs_counts[b]);
            if len_b < 2 {
                continue;
            }
            let obs_b = &obs_slab[b * 20..b * 20 + len_b];
            let non_gap_b = col_residue_masks[ranked_cols[b]][NON_GAP_BITMASK_SLOT];
            let n_ij = non_gap_a.and_popcnt(non_gap_b);
            if n_ij == 0 {
                continue;
            }

            let mut sum_ca_log2 = 0.0f64;
            for (ia, &mask_a) in obs_a.iter().enumerate() {
                let c_a = mask_a.and_popcnt(non_gap_b);
                marg_a[ia] = c_a;
                sum_ca_log2 += luts.count_log2_count[c_a as usize];
            }
            let mut sum_cb_log2 = 0.0f64;
            for (ib, &mask_b) in obs_b.iter().enumerate() {
                let c_b = mask_b.and_popcnt(non_gap_a);
                marg_b[ib] = c_b;
                sum_cb_log2 += luts.count_log2_count[c_b as usize];
            }

            let mut sum_cab_log2 = 0.0f64;
            for (ia, &mask_a) in obs_a.iter().enumerate() {
                let mut rem_a = marg_a[ia];
                if rem_a == 0 {
                    continue;
                }
                for (ib, &mask_b) in obs_b.iter().enumerate() {
                    if marg_b[ib] == 0 {
                        continue;
                    }
                    let c_ab = mask_a.and_popcnt(mask_b);
                    if c_ab != 0 {
                        sum_cab_log2 += luts.count_log2_count[c_ab as usize];
                        rem_a -= c_ab;
                        if rem_a == 0 {
                            break;
                        }
                    }
                }
            }

            let n_ij_f = f64::from(n_ij);
            let mi = luts.log2_count[n_ij as usize]
                + (sum_cab_log2 - sum_ca_log2 - sum_cb_log2) / n_ij_f;
            let w_ij = n_ij_f / (n_ij_f + MI_COVERAGE_DAMPING_KAPPA);
            let damped_mi = mi.max(0.0) * w_ij;
            mi_matrix[a * m + b] = damped_mi;
            mi_matrix[b * m + a] = damped_mi;
        }
    }

    mi_matrix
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

    // Average Product Correction (APC, Dunn et al. 2008)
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
        .map(|(score_rank, ab_packed)| {
            let a = (ab_packed >> 16) as usize;
            let b = (ab_packed & 0xFFFF) as usize;
            let mi_apc_bits = f32::from_bits(!((score_rank >> 32) as u32));
            let raw_mi_bits = f32::from_bits(!((score_rank & 0xFFFF_FFFF) as u32));
            ColumnEpistasisCoupling {
                col_i: CentroidPos(ranked_cols[a] as u16),
                col_j: CentroidPos(ranked_cols[b] as u16),
                raw_mi_bits,
                mi_apc_bits,
                distance_angstroms: None,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;

    #[test]
    fn test_rm51_gap_excluded_non_gap_pair_normalization_invariant_truncated_columns()
    -> anyhow::Result<()> {
        // Two columns with 100% invariant Ala (state 0) across 50% of rows and shared N/C-terminal
        // truncation gaps (state 20) across the other 50% of rows must evaluate to 0.0 bits MI.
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

        // End-to-end verification through VaultReader::compute_column_epistasis on a cluster
        // where 50% of members have invariant 'A' across all positions and 50% have N/C-terminal gaps '-'.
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
        for coupling in &report.top_couplings {
            assert!(
                coupling.raw_mi_bits.abs() < f32::EPSILON,
                "Expected 0.0 raw_mi_bits for invariant gapped columns {:?}-{:?}, got {}",
                coupling.col_i,
                coupling.col_j,
                coupling.raw_mi_bits
            );
            assert!(
                coupling.mi_apc_bits.abs() < f32::EPSILON,
                "Expected 0.0 mi_apc_bits (NMI) for invariant gapped columns {:?}-{:?}, got {}",
                coupling.col_i,
                coupling.col_j,
                coupling.mi_apc_bits
            );
        }
        Ok(())
    }

    #[test]
    fn test_rm51_coverage_damping_scales_sparse_co_occurring_pairs() {
        // Perfect 1-bit correlated columns (50% AA, 50% CC) at low non-gap depth (N_ij = 10)
        // vs deep non-gap depth (N_ij = 90)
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
        // Raw MI = 1.0 bit, coverage damping w_ij = 10 / (10 + 10) = 0.5 -> 0.5 bits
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
        // Raw MI = 1.0 bit, coverage damping w_ij = 90 / (90 + 10) = 0.9 -> 0.9 bits
        assert!((mi_deep - 0.9).abs() < 1e-9, "got {mi_deep}");
        assert!(mi_deep > mi_sparse);
    }

    #[test]
    fn test_rm52_symmetric_dirichlet_prior_unobserved_double_mutant_zero_bits() -> anyhow::Result<()>
    {
        // 1. Direct mathematical verification at c_ab = 0, c_a = 0, c_b = 0 across MSA depths
        for n_ij in [1u32, 10, 50, 250] {
            let (p_a, p_b, p_ab) = dirichlet_epistatic_probs(0, 0, 0, n_ij);
            let log_odds = (p_ab / (p_a * p_b)).log2();
            assert!(
                log_odds.abs() < f32::EPSILON,
                "Unobserved double mutation (c_ab=0, c_a=0, c_b=0) must yield 0.0 bits at N_ij={n_ij}, got {log_odds}"
            );
            assert!(pairwise_epistatic_log2_bits(0, 0, 0, n_ij).abs() < f32::EPSILON);
        }

        // 2. When c_ab = 0 but single mutations were observed (c_a > 0, c_b > 0), p_ab <= p_a * p_b (non-positive log-odds)
        let (p_a_obs, p_b_obs, p_ab_zero) = dirichlet_epistatic_probs(0, 25, 25, 250);
        assert!(p_ab_zero < p_a_obs * p_b_obs);
        assert!(pairwise_epistatic_log2_bits(0, 25, 25, 250) < 0.0);

        // 3. When c_ab > 0 and enriched above independence, log-odds > 0.0 bits
        let (p_a_enr, p_b_enr, p_ab_enr) = dirichlet_epistatic_probs(20, 25, 25, 250);
        let expected_p_a = (25.0 + 1.0 / 20.0) / (250.0 + 1.0);
        let expected_p_ab = (20.0 + 1.0 * expected_p_a * expected_p_a) / (250.0 + 1.0);
        assert!((p_a_enr - expected_p_a).abs() < 1e-6);
        assert!((p_b_enr - expected_p_a).abs() < 1e-6);
        assert!((p_ab_enr - expected_p_ab).abs() < 1e-6);
        assert!(pairwise_epistatic_log2_bits(20, 25, 25, 250) > 0.0);

        // 4. End-to-end construct fitness evaluation on an unobserved double mutant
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
        // Introduce an unobserved double mutation at positions 0 and 1 (A->W, C->W)
        construct[0] = Residue::W;
        construct[1] = Residue::W;

        let fitness = reader.evaluate_construct_fitness(cid, &clade, &construct)?;
        assert_eq!(fitness.mutated_positions, 2);
        assert!(
            fitness.delta_e_epistatic <= 0.0,
            "Unobserved double mutation must never receive a positive epistatic bonus, got {}",
            fitness.delta_e_epistatic
        );
        assert_eq!(fitness.effect_class, MutationalEffectClass::Destabilizing);
        Ok(())
    }

    #[test]
    fn test_rm43_hoisted_table_bit_identical_parity_and_672b_per_col_layout() -> anyhow::Result<()>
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

        assert_eq!(hoisted.bitmask_table_bytes(), 20 * 672);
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
        // Build a 20-column cluster where columns 0 and 1 co-evolve:
        // Centroid M00 has A at col 0, C at col 1, and conserved CDEFGHIKLMNPQRSTVWY across 2..20,
        // while 16 homologs have V at col 0 and L at col 1 (strong compensatory pair A1V+C2L).
        let mut sto = String::from(
            "# STOCKHOLM 1.0\n#=GF ID BatchDmsTest\n#=GF AC PF90044.1\nM00 ACDEFGHIKLMNPQRSTVWY\n",
        );
        for i in 1..6 {
            let _ = writeln!(sto, "M{i:02} ACDEFGHIKLMNPQRSTVWY");
        }
        for i in 6..22 {
            let _ = writeln!(sto, "M{i:02} VLDEFGHIKLMNPQRSTVWY");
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
        let hoisted = reader.build_hoisted_epistasis_table(cid, &clade, None, None)?;

        let batch_inputs = vec![
            "wt:ACDEFGHIKLMNPQRSTVWY".to_string(),
            "synergistic_double:VLDEFGHIKLMNPQRSTVWY".to_string(),
            "clash_double:WWDEFGHIKLMNPQRSTVWY".to_string(),
            "indel_short:ACDEFGHIKLMNPQRSTVW".to_string(),
        ];
        let leaderboard = hoisted.evaluate_construct_batch(&batch_inputs)?;
        assert_eq!(leaderboard.len(), 4);
        assert_eq!(leaderboard[0].rank, 1);
        assert_eq!(leaderboard[0].construct_label, "synergistic_double");
        assert!(leaderboard[0].composite_score > leaderboard[1].composite_score);
        assert_eq!(leaderboard[3].construct_label, "clash_double");
        assert!(leaderboard[3].composite_score < -1.0);
        assert!(leaderboard[3].top_defect.contains('-'));

        // Verify 129-construct batch cap error
        let oversized: Vec<String> = (0..129)
            .map(|i| format!("c{i}:ACDEFGHIKLMNPQRSTVWY"))
            .collect();
        assert!(hoisted.evaluate_construct_batch(&oversized).is_err());

        // Windowed DMS over columns 1..=10 relative to minority wild-type construct ACDEFGHIKLMNPQRSTVWY
        let (_, wt_residues) = parse_labeled_construct_sequence("wt:ACDEFGHIKLMNPQRSTVWY", 0)?;
        let dms = hoisted.scan_windowed_dms(Some(&wt_residues), 1, 10, 8)?;
        assert_eq!(dms.col_start, 1);
        assert_eq!(dms.col_end, 10);
        assert_eq!(dms.window_cols, 10);
        assert_eq!(dms.evaluated_single_mutants, 10 * 19);
        // Columns 0 and 1 are polymorphic (mutable), columns 2..10 are 100% conserved (locked)
        assert_eq!(dms.mutable_columns_count, 2);
        assert_eq!(dms.locked_columns_count, 8);
        assert_eq!(dms.locked_columns_hex, "0x00000000000003fc");
        assert!(!dms.top_single_mutants.is_empty());
        assert!(
            dms.top_single_mutants[0].mutation_code == "A1V"
                || dms.top_single_mutants[0].mutation_code == "C2L"
        );
        assert!(dms.top_single_mutants[0].composite_score > 0.0);
        assert!(!dms.top_double_mutants.is_empty());
        assert_eq!(dms.top_double_mutants[0].mutation_code, "A1V+C2L");
        assert!(dms.top_double_mutants[0].epistatic_synergy > 0.0);

        // Also verify default centroid-anchored DMS (where centroid is consensus VLDEFGHIKLMNPQRSTVWY)
        let dms_centroid = hoisted.scan_windowed_dms(None, 1, 10, 8)?;
        assert!(!dms_centroid.top_double_mutants.is_empty());
        assert_eq!(dms_centroid.top_double_mutants[0].mutation_code, "V1A+L2C");

        // Verify out-of-range DMS window error
        assert!(hoisted.scan_windowed_dms(None, 0, 5, 8).is_err());
        assert!(hoisted.scan_windowed_dms(None, 1, 25, 8).is_err());
        Ok(())
    }

    #[test]
    fn test_dirichlet_epistatic_probs_monotonicity_strided_sampling_and_true_mutation_count()
    -> anyhow::Result<()> {
        // 1. Strict monotonicity of dirichlet_epistatic_probs and pairwise_epistatic_log2_bits as c_ab increases 0 -> 1 -> 2
        for (c_a, c_b, n_ij) in [(5u32, 5u32, 50u32), (25, 25, 250), (2, 10, 100)] {
            let (_, _, p0) = dirichlet_epistatic_probs(0, c_a, c_b, n_ij);
            let (_, _, p1) = dirichlet_epistatic_probs(1, c_a, c_b, n_ij);
            let (_, _, p2) = dirichlet_epistatic_probs(2, c_a, c_b, n_ij);
            assert!(
                p0 < p1 && p1 < p2,
                "Expected strict monotonicity p0 < p1 < p2, got {p0}, {p1}, {p2}"
            );

            let l0 = pairwise_epistatic_log2_bits(0, c_a, c_b, n_ij);
            let l1 = pairwise_epistatic_log2_bits(1, c_a, c_b, n_ij);
            let l2 = pairwise_epistatic_log2_bits(2, c_a, c_b, n_ij);
            assert!(
                l0 < l1 && l1 < l2,
                "Expected strict log-odds monotonicity l0 < l1 < l2, got {l0}, {l1}, {l2}"
            );
        }

        // 2. Deterministic even striding across >256 members and true pre-truncation mutated_positions (>32 mutations)
        let wt_str = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"; // 40 columns
        let mut sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID StrideAndMutCountTest\n#=GF AC PF90099.1\nM000 {wt_str}\n"
        );
        // Members 1..256 are identical to WT; members 256..300 carry compensatory double mutant V at col 0, L at col 1
        for i in 1..256 {
            let _ = writeln!(sto, "M{i:03} {wt_str}");
        }
        let tail_mut_str = "VLDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        for i in 256..300 {
            let _ = writeln!(sto, "M{i:03} {tail_mut_str}");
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

        // Strided sampling across 300 members must include rows from 256..300 (where col 0 has V)
        let v_slot = Residue::V.as_usize();
        let v_count = hoisted
            .column_bitmask(0, v_slot)
            .0
            .iter()
            .map(|w| w.count_ones())
            .sum::<u32>();
        assert!(
            v_count > 0,
            "Strided sampling over 300 members must sample tail members 256..300"
        );

        // Mutate 36 of the 40 positions (> 32 pairwise cap) and verify true mutation count (36) is reported
        let mut cand = reader.unpack_centroid_profile(cid)?.residues;
        for slot in cand.iter_mut().take(36) {
            *slot = if *slot == Residue::W {
                Residue::Y
            } else {
                Residue::W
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
}
