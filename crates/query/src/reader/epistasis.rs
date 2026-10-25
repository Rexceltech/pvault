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
    CENTROID_GAP_BYTE, DeltaDecodeContext, decode_record_to_centroid_columns_with_lut_into,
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
    const fn popcnt(self) -> u32 {
        self.0[0].count_ones()
            + self.0[1].count_ones()
            + self.0[2].count_ones()
            + self.0[3].count_ones()
    }

    #[inline]
    const fn and_popcnt(self, other: Self) -> u32 {
        (self.0[0] & other.0[0]).count_ones()
            + (self.0[1] & other.0[1]).count_ones()
            + (self.0[2] & other.0[2]).count_ones()
            + (self.0[3] & other.0[3]).count_ones()
    }
}

/// Precomputed wildtype and mutant occurrence bitmasks and marginal counts at a single mutated column.
#[derive(Copy, Clone, Debug, Default)]
struct SiteSampledMasks {
    col_idx: usize,
    wt_byte: u8,
    mut_byte: u8,
    wt_mask: SampledRowBitmask,
    mut_mask: SampledRowBitmask,
    c_wt: u32,
    c_mut: u32,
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
        const STATES: usize = 21;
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
        let mut ranked_cols: Vec<usize> = (0..c_len).collect();
        ranked_cols.sort_unstable_by(|&a, &b| {
            let sa = clade.columns[a].occupancy * clade.columns[a].shannon_entropy_bits.min(2.5);
            let sb = clade.columns[b].occupancy * clade.columns[b].shannon_entropy_bits.min(2.5);
            sb.total_cmp(&sa).then_with(|| a.cmp(&b))
        });
        ranked_cols.truncate(cap_cols);
        ranked_cols.sort_unstable();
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
        let mut col_bytes_buf = vec![CENTROID_GAP_BYTE; c_len];

        for &raw_id in &matched_ids {
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let Some((entry, role)) = view.resolve_cluster_member(meta, seq_id) else {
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
                        tables: &view.header().global_rans_cdfs,
                        luts: self.decode_luts(),
                        centroid: &profile.residues,
                        col_entropy_bins: &profile.entropy_bins,
                        pct_id_to_centroid: entry.pct_id_to_centroid,
                    };
                    if decode_record_to_centroid_columns_with_lut_into(
                        &ctx,
                        rec,
                        &mut col_bytes_buf,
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

        let inv_n = 1.0 / (rows as f64);
        let mut marginals = vec![[0u32; STATES]; m];
        for r in 0..rows {
            let row = &active_matrix[r * m..(r + 1) * m];
            for (idx, &st) in row.iter().enumerate() {
                marginals[idx][st as usize] += 1;
            }
        }

        let mut mi_matrix = vec![0.0f64; m * m];
        let mut joint = [[0u32; STATES]; STATES];

        for a in 0..m {
            for b in (a + 1)..m {
                for row_j in &mut joint {
                    row_j.fill(0);
                }
                for r in 0..rows {
                    let row = &active_matrix[r * m..(r + 1) * m];
                    joint[row[a] as usize][row[b] as usize] += 1;
                }
                let mut mi = 0.0f64;
                for s_a in 0..20 {
                    let c_a = marginals[a][s_a];
                    if c_a == 0 {
                        continue;
                    }
                    let p_a = f64::from(c_a) * inv_n;
                    for s_b in 0..20 {
                        let c_ab = joint[s_a][s_b];
                        if c_ab == 0 {
                            continue;
                        }
                        let c_b = marginals[b][s_b];
                        let p_b = f64::from(c_b) * inv_n;
                        let p_ab = f64::from(c_ab) * inv_n;
                        mi += p_ab * (p_ab / (p_a * p_b)).log2();
                    }
                }
                let clamped_mi = mi.max(0.0);
                mi_matrix[a * m + b] = clamped_mi;
                mi_matrix[b * m + a] = clamped_mi;
            }
        }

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

        let mut couplings = Vec::with_capacity((m * (m - 1)) / 2);
        for a in 0..m {
            for b in (a + 1)..m {
                let raw_mi = mi_matrix[a * m + b];
                let apc = if mean_all > 1e-12 {
                    (mean_col[a] * mean_col[b]) / mean_all
                } else {
                    0.0
                };
                let mi_apc = (raw_mi - apc).max(0.0);
                let col_i = ranked_cols[a];
                let col_j = ranked_cols[b];
                couplings.push(ColumnEpistasisCoupling {
                    col_i: CentroidPos(col_i as u16),
                    col_j: CentroidPos(col_j as u16),
                    raw_mi_bits: raw_mi as f32,
                    mi_apc_bits: mi_apc as f32,
                    distance_angstroms: None,
                });
            }
        }

        couplings.sort_unstable_by(|x, y| {
            y.mi_apc_bits
                .total_cmp(&x.mi_apc_bits)
                .then_with(|| y.raw_mi_bits.total_cmp(&x.raw_mi_bits))
                .then_with(|| x.col_i.0.cmp(&y.col_i.0))
                .then_with(|| x.col_j.0.cmp(&y.col_j.0))
        });
        if top_k > 0 && couplings.len() > top_k {
            couplings.truncate(top_k);
        }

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
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::too_many_lines,
        reason = "Epistatic log-likelihood sums fit in f32"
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
                        c_wt: 0,
                        c_mut: 0,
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
            let k = site_masks.len();
            let mut sampled_rows = 0usize;
            let mut col_bytes_buf = vec![CENTROID_GAP_BYTE; c_len];

            for raw_id in meta.seq_id_range().take(256) {
                let Some(seq_id) = SeqId::new(raw_id) else {
                    continue;
                };
                let Some((entry, role)) = view.resolve_cluster_member(meta, seq_id) else {
                    continue;
                };
                match role {
                    ClusterMemberRole::Centroid => {
                        for site in &mut site_masks {
                            let b = profile.residues[site.col_idx].as_u8();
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
                            tables: &view.header().global_rans_cdfs,
                            luts: self.decode_luts(),
                            centroid: &profile.residues,
                            col_entropy_bins: &profile.entropy_bins,
                            pct_id_to_centroid: entry.pct_id_to_centroid,
                        };
                        if let Some(rec) = role.slice_from_block(&block_bytes)
                            && decode_record_to_centroid_columns_with_lut_into(
                                &ctx,
                                rec,
                                &mut col_bytes_buf,
                            )
                            .is_ok()
                        {
                            for site in &mut site_masks {
                                let b = col_bytes_buf[site.col_idx];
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

            for site in &mut site_masks {
                site.c_mut = site.mut_mask.popcnt();
                site.c_wt = site.wt_mask.popcnt();
            }

            let n_s = (sampled_rows as f32).max(1.0);
            for a in 0..k {
                let site_a = site_masks[a];
                for site_b in site_masks.iter().skip(a + 1) {
                    let c_mut_ab = site_a.mut_mask.and_popcnt(site_b.mut_mask);
                    let c_wt_ab = site_a.wt_mask.and_popcnt(site_b.wt_mask);
                    let p_mut_ab = ((c_mut_ab as f32) + 0.25) / (n_s + 1.0);
                    let p_mut_ind = (((site_a.c_mut as f32) + 0.5) / (n_s + 1.0))
                        * (((site_b.c_mut as f32) + 0.5) / (n_s + 1.0));
                    let p_wt_ab = ((c_wt_ab as f32) + 0.25) / (n_s + 1.0);
                    let p_wt_ind = (((site_a.c_wt as f32) + 0.5) / (n_s + 1.0))
                        * (((site_b.c_wt as f32) + 0.5) / (n_s + 1.0));
                    let j_term = ((p_mut_ab / p_mut_ind.max(1e-6)).log2()
                        - (p_wt_ab / p_wt_ind.max(1e-6)).log2())
                    .clamp(-2.5, 2.5);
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
