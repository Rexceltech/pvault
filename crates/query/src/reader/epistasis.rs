//! Zero-Shot Epistatic DMS & APC-Corrected Mutual Information Engine
//! (`pvault_query::reader::epistasis`).

use crate::backend::VaultStorage;
use crate::reader::VaultReader;
use crate::reader::conservation::{
    CladeConservationProfile, ColumnEpistasisCoupling, ColumnEpistasisReport,
    ConstructFitnessSummary, MutationalEffectClass, VaultConservationExt,
};
use crate::reader::search::project_delta_columns;
use pvault_codec::delta_codec::{
    CENTROID_GAP_BYTE, DeltaDecodeContext, decode_record_to_centroid_columns_prefix_with_lut_into,
};
use pvault_core::search::align_query_to_centroid;
use pvault_core::types::{CentroidPos, ClusterId, ClusterMemberRole, Residue, SeqId};
use roaring::RoaringBitmap;

/// Fixed 256-bit row bitmask over up to 256 sampled homolog sequences.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct SampledRowBitmask([u64; 4]);

impl SampledRowBitmask {
    #[inline]
    fn set(&mut self, row_idx: usize) {
        let word = row_idx >> 6;
        let bit = row_idx & 63;
        if let Some(slot) = self.0.get_mut(word) {
            *slot |= 1u64 << bit;
        }
    }

    #[inline]
    const fn and_popcnt(self, other: Self) -> u32 {
        (self.0[0] & other.0[0]).count_ones()
            + (self.0[1] & other.0[1]).count_ones()
            + (self.0[2] & other.0[2]).count_ones()
            + (self.0[3] & other.0[3]).count_ones()
    }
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
}

impl<S: VaultStorage> VaultEpistasisExt<S> for VaultReader<S> {
    /// Computes APC-corrected pairwise mutual information ($MI_{ij}^{\text{APC}}$, Dunn et al. 2008)
    /// across up to `max_active_cols` variable columns of `cluster_id`, annotating 3D $C_\alpha - C_\alpha$
    /// distances from Section 6/7 when available.
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::too_many_lines,
        reason = "Mutual information and APC contingency table probabilities fit in f32/f64"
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

        let cap_cols = max_active_cols.clamp(2, 128).min(c_len);
        // Rank columns by evolutionary co-variation potential: occupancy * min(entropy, 2.5)
        let ranked_cols: Vec<usize> = if c_len <= cap_cols {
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
        };
        let m = ranked_cols.len();

        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;

        let seq_range = meta.seq_id_range();
        let matched_ids: Vec<u32> = match filtered_seqs {
            Some(bm) => seq_range.filter(|&id| bm.contains(id)).take(512).collect(),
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
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let Some((entry, role)) = view.resolve_cluster_member(&meta, seq_id) else {
                continue;
            };
            match role {
                ClusterMemberRole::Centroid => {
                    for &c in &ranked_cols {
                        active_matrix.push(profile.residues[c].as_u8().min(20));
                    }
                }
                ClusterMemberRole::DeltaRecord { .. } => {
                    let Some(rec) = role.slice_from_block(&block_bytes) else {
                        continue;
                    };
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
                    .is_err()
                    {
                        continue;
                    }
                    for &c in &ranked_cols {
                        let byte = col_bytes_buf[c];
                        let st = if byte == CENTROID_GAP_BYTE {
                            20u8
                        } else {
                            byte.min(20)
                        };
                        active_matrix.push(st);
                    }
                }
            }
        }

        let rows = active_matrix.len() / m;
        if rows == 0 {
            return Ok(ColumnEpistasisReport {
                cluster_id,
                evaluated_seqs: 0,
                active_columns: m as u16,
                top_couplings: Vec::new(),
            });
        }

        let mi_matrix = compute_non_gap_damped_mi_matrix(&active_matrix, rows, m);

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
            return Ok(ColumnEpistasisReport {
                cluster_id,
                evaluated_seqs: rows as u32,
                active_columns: m as u16,
                top_couplings: Vec::new(),
            });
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

        let couplings: Vec<ColumnEpistasisCoupling> = pair_buf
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
            .collect();

        Ok(ColumnEpistasisReport {
            cluster_id,
            evaluated_seqs: rows as u32,
            active_columns: m as u16,
            top_couplings: couplings,
        })
    }

    /// Evaluates the zero-shot epistatic mutational fitness ($\Delta E_{\text{indep}} + \Delta E_{\text{epistatic}}$)
    /// of `construct_residues` relative to `cluster_id` and its clade conservation profile.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::too_many_lines,
        reason = "Epistatic log-likelihood sums fit in f32 and mutated_positions <= 32 fits in u16"
    )]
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

        // Map construct residues onto centroid columns
        let mut construct_at_col: Vec<Option<Residue>> = vec![None; c_len];
        if construct_residues.len() == c_len {
            for (c, &r) in construct_residues.iter().enumerate() {
                construct_at_col[c] = Some(r);
            }
        } else {
            let aln = align_query_to_centroid(&profile.residues, construct_residues);
            let mut ins_dummy = vec![0u16; c_len];
            project_delta_columns(
                &profile.residues,
                &aln.query_to_centroid,
                &mut construct_at_col,
                &mut ins_dummy,
            );
        }

        // Collect mutated positions (col_idx, wt_aa, mut_aa)
        let mut site_masks: Vec<SiteSampledMasks> = Vec::new();
        let mut delta_e_indep = 0.0f32;
        for (col_idx, (&wt_aa, maybe_mut)) in profile
            .residues
            .iter()
            .zip(construct_at_col.iter())
            .enumerate()
        {
            if let Some(mut_aa) = *maybe_mut
                && mut_aa != wt_aa
            {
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

        if site_masks.is_empty() {
            return Ok(ConstructFitnessSummary::default());
        }

        let mut delta_e_epistatic = 0.0f32;
        if site_masks.len() >= 2
            && let Some(meta) = self.cluster_meta(cluster_id)
            && meta.member_count > 1
            && let Some(extent) = meta.delta_extent()
            && let Ok(block_bytes) = self.storage().fetch_extent(extent)
        {
            let view = self.index_view();
            let tables = &view.header().global_rans_cdfs;
            let luts = self.decode_luts();
            let k = site_masks.len();
            let max_mut_col = site_masks[k - 1].col_idx;
            let mut sampled_rows = 0usize;
            let mut col_bytes_buf = vec![CENTROID_GAP_BYTE; max_mut_col + 1];

            for raw_id in meta.seq_id_range().take(256) {
                let Some(seq_id) = SeqId::new(raw_id) else {
                    continue;
                };
                let Some((entry, role)) = view.resolve_cluster_member(&meta, seq_id) else {
                    continue;
                };
                match role {
                    ClusterMemberRole::Centroid => {
                        for site in &mut site_masks {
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
                            for site in &mut site_masks {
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

            for a in 0..k {
                let site_a = site_masks[a];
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
        }

        let delta_e_total = delta_e_indep + delta_e_epistatic;
        let effect_class = MutationalEffectClass::from_delta_e(delta_e_total);
        Ok(ConstructFitnessSummary {
            mutated_positions: site_masks.len() as u16,
            delta_e_indep,
            delta_e_epistatic,
            delta_e_total,
            effect_class,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::LocalMmapStorage;
    use crate::stockholm::parse_stockholm_stream;
    use crate::writer::VaultWriter;
    use pvault_core::types::TopologyMode;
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
}
