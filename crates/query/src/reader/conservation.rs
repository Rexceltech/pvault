//! Clade Conservation, Effective MSA Depth (`Neff`), & Zero-Shot Epistatic DMS Engine
//! (`pvault_query::reader::conservation`).

use crate::reader::VaultReader;
use pvault_codec::delta_codec::{DeltaDecodeContext, accumulate_record_column_counts_with_lut};
use pvault_core::blosum::BLOSUM62_BG_PROBS;
use pvault_core::types::{
    CentroidPos, ClusterId, ClusterMemberRole, IdentityBucket, LogoResidueCount, Residue, SeqId,
};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use roaring::RoaringBitmap;

/// Minimum observed non-gap residues required in a column before `ConstructViolation` is emitted.
pub const MIN_VIOLATION_NON_GAP_COUNT: u32 = 5;

/// Calibrated per-bucket phylogenetic redundancy factors across [`IdentityBucket`]
/// (`[<60% (Low), 60-79% (Medium), 80-94% (High), >=95% (VeryHigh)]` / `[Below50, B50To79, B80To89, B90Plus]`).
pub const IDENTITY_BUCKET_REDUNDANCY_FACTORS: [f32; IdentityBucket::COUNT] =
    [0.05, 0.12, 0.45, 0.80];

/// Computes the identity-bucket down-weighted effective sequence depth (`neff`, `neff_per_sqrt_len`)
/// across the 4 [`IdentityBucket`] shells (`[0.05, 0.12, 0.45, 0.80]`).
#[inline]
#[must_use]
pub fn compute_weighted_neff(
    bucket_counts: &[u32; IdentityBucket::COUNT],
    mean_h: f32,
    matched_seq_count: u32,
    centroid_len: usize,
) -> (f32, f32) {
    if matched_seq_count == 0 || centroid_len == 0 {
        return (0.0, 0.0);
    }
    let denom_h = 1.0 + mean_h.max(0.0);
    let mut raw_neff = 0.0f32;
    for (&cnt, &red_factor) in bucket_counts
        .iter()
        .zip(&IDENTITY_BUCKET_REDUNDANCY_FACTORS)
    {
        if cnt == 0 {
            continue;
        }
        let n_f = cnt as f32;
        let bucket_neff = n_f / (1.0 + red_factor * (n_f - 1.0) / denom_h);
        raw_neff += bucket_neff.max(1.0);
    }
    let clamped_neff = raw_neff.clamp(1.0, matched_seq_count as f32);
    let per_sqrt = clamped_neff / (centroid_len.max(1) as f32).sqrt();
    (clamped_neff, per_sqrt)
}

/// Effective MSA depth (`Neff`) foldability classification (`1 byte`, non-zero niche).
#[repr(u8)]
#[derive(
    Copy,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum FoldabilityTier {
    /// $\text{Neff} < 16$: shallow homologous depth; single-sequence or template priors recommended.
    #[default]
    InsufficientShallow = 1,
    /// $16 \le \text{Neff} < 64$: moderate evolutionary covariance signal.
    ModerateConfidence = 2,
    /// $\text{Neff} \ge 64$: deep co-evolutionary signal ready for `AlphaFold2/3` / `ColabFold`.
    AlphaFold3Ready = 3,
}

const _: () = assert!(core::mem::size_of::<Option<FoldabilityTier>>() == 1);

impl FoldabilityTier {
    #[inline]
    #[must_use]
    pub fn from_neff(neff: f32) -> Self {
        if neff >= 64.0 {
            Self::AlphaFold3Ready
        } else if neff >= 16.0 {
            Self::ModerateConfidence
        } else {
            Self::InsufficientShallow
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InsufficientShallow => "insufficient_shallow",
            Self::ModerateConfidence => "moderate_confidence",
            Self::AlphaFold3Ready => "alphafold3_ready",
        }
    }
}

/// Zero-shot mutational effect classification (`1 byte`, non-zero niche).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum MutationalEffectClass {
    /// $\Delta E < -1.0$: evolutionary constraint violation / predicted destabilizing.
    Destabilizing = 1,
    /// $-1.0 \le \Delta E \le +0.5$: tolerated / nearly neutral polymorphism.
    NearlyNeutral = 2,
    /// $\Delta E > +0.5$: reversion toward clade consensus / predicted beneficial.
    Beneficial = 3,
}

const _: () = assert!(core::mem::size_of::<Option<MutationalEffectClass>>() == 1);

impl MutationalEffectClass {
    #[inline]
    #[must_use]
    pub fn from_delta_e(delta_e: f32) -> Self {
        if delta_e < -1.0 {
            Self::Destabilizing
        } else if delta_e > 0.5 {
            Self::Beneficial
        } else {
            Self::NearlyNeutral
        }
    }
}

/// Cohesive zero-shot epistatic construct fitness summary (`16 bytes`).
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ConstructFitnessSummary {
    pub mutated_positions: u16,
    pub delta_e_indep: f32,
    pub delta_e_epistatic: f32,
    pub delta_e_total: f32,
    pub effect_class: MutationalEffectClass,
}

impl Default for ConstructFitnessSummary {
    fn default() -> Self {
        Self {
            mutated_positions: 0,
            delta_e_indep: 0.0,
            delta_e_epistatic: 0.0,
            delta_e_total: 0.0,
            effect_class: MutationalEffectClass::NearlyNeutral,
        }
    }
}

/// Maximum number of candidate construct sequences evaluated in a single hoisted batch call (`RM-43`).
pub const MAX_CONSTRUCT_BATCH_SIZE: usize = 128;

/// Maximum candidate construct amino-acid length (`RM-43`).
pub const MAX_CONSTRUCT_SEQ_LEN: usize = 4096;

/// Maximum column span width $W = \text{col\_end} - \text{col\_start} + 1$ for windowed saturation mutagenesis (`RM-43`).
pub const MAX_DMS_WINDOW_COLS: u16 = 64;

/// Default inline top-$K$ cap for stabilizing single and double DMS mutants (`RM-43`).
pub const DEFAULT_DMS_TOP_K: usize = 16;

/// Ranked candidate construct entry in a hoisted batch leaderboard (`RM-43`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ConstructBatchRankEntry {
    pub rank: u16,
    pub construct_idx: u16,
    pub construct_label: String,
    pub mutated_sites: u16,
    pub composite_score: f32,
    pub delta_log_odds: f32,
    pub epistatic_penalty: f32,
    pub ultraconserved_violations: u16,
    pub effect_class: MutationalEffectClass,
    pub top_defect: String,
}

/// Ranked single-point substitution entry in a windowed in-silico DMS scan (`RM-43`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DmsSingleMutantEntry {
    pub rank: u16,
    pub col: u16,
    pub wt_aa: char,
    pub mut_aa: char,
    pub mutation_code: String,
    pub composite_score: f32,
    pub delta_log_odds: f32,
    pub epistatic_penalty: f32,
    pub ultraconserved: bool,
}

/// Ranked epistatically coupled double-mutant entry in a windowed in-silico DMS scan (`RM-43`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DmsDoubleMutantEntry {
    pub rank: u16,
    pub col_i: u16,
    pub wt_i: char,
    pub mut_i: char,
    pub col_j: u16,
    pub wt_j: char,
    pub mut_j: char,
    pub mutation_code: String,
    pub composite_score: f32,
    pub delta_log_odds: f32,
    pub epistatic_synergy: f32,
    pub mutual_info_apc_bits: f32,
}

/// Windowed in-silico saturation mutagenesis report over `[col_start, col_end]` (`RM-43`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WindowedDmsReport {
    pub col_start: u16,
    pub col_end: u16,
    pub window_cols: u16,
    pub evaluated_single_mutants: u32,
    pub evaluated_double_mutants: u32,
    pub mutable_columns_count: u16,
    pub locked_columns_count: u16,
    pub locked_columns_hex: String,
    pub top_single_mutants: Vec<DmsSingleMutantEntry>,
    pub top_double_mutants: Vec<DmsDoubleMutantEntry>,
}

/// Single APC-corrected mutual information co-evolutionary coupling pair `(col_i, col_j)`.
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ColumnEpistasisCoupling {
    pub col_i: CentroidPos,
    pub col_j: CentroidPos,
    pub raw_mi_bits: f32,
    pub mi_apc_bits: f32,
    pub distance_angstroms: Option<f32>,
}

/// Co-evolutionary epistasis report ($MI_{ij}^{\text{APC}}$) for a cluster or clade.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ColumnEpistasisReport {
    pub cluster_id: ClusterId,
    pub evaluated_seqs: u32,
    pub active_columns: u16,
    pub top_couplings: Vec<ColumnEpistasisCoupling>,
}

/// Per-column evolutionary conservation, logo, and zero-shot DMS statistics computed across a filtered clade.
#[derive(Clone, Debug, PartialEq)]
pub struct ColumnConservationStats {
    pub col_idx: CentroidPos,
    pub dominant_residue: Residue,
    pub non_gap_count: u32,
    pub occupancy: f32,
    pub shannon_entropy_bits: f32,
    pub info_content_bits: f32,
    pub top_residues: [LogoResidueCount; 4],
    /// Site-independent Dirichlet-regularized log-odds mutational landscape (`Delta E_i`)
    /// across the 20 canonical amino acids (`Residue::ALL[0..20]`).
    pub dms_delta_e: [f32; 20],
}

impl ColumnConservationStats {
    /// Summarizes a 26-element amino acid frequency table into a `ColumnConservationStats` entry.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "Sequence counts in a single cluster fit within f32 mantissa for entropy/DMS ratios"
    )]
    pub fn from_counts(
        col_idx: CentroidPos,
        counts: &[u32; Residue::COUNT],
        matched_seq_count: u32,
        fallback_aa: Residue,
    ) -> Self {
        let max_entropy_bits = 20.0f32.log2();
        let non_gap_total: u32 = counts.iter().sum();
        let occupancy = if matched_seq_count > 0 {
            (non_gap_total as f32) / (matched_seq_count as f32)
        } else {
            0.0
        };

        let mut entropy = if non_gap_total > 0 {
            0.0f32
        } else {
            max_entropy_bits
        };
        let mut ranked = [LogoResidueCount {
            residue: fallback_aa,
            count: 0,
        }; 4];

        if non_gap_total > 0 {
            let inv_denom = 1.0 / (non_gap_total as f32);
            for (r_idx, &c) in counts.iter().enumerate() {
                if c == 0 {
                    continue;
                }
                let p = (c as f32) * inv_denom;
                entropy -= p * p.log2();

                let res = Residue::ALL[r_idx];
                for slot in 0..4 {
                    if c > ranked[slot].count {
                        for shift in (slot + 1..4).rev() {
                            ranked[shift] = ranked[shift - 1];
                        }
                        ranked[slot] = LogoResidueCount {
                            residue: res,
                            count: c,
                        };
                        break;
                    }
                }
            }
        }

        // Compute Dirichlet-regularized zero-shot DMS landscape across the 20 canonical amino acids.
        // Because both p_mut and p_wt share the same Dirichlet denominator (non_gap_total + 1.0),
        // the denominator cancels identically in p_mut / p_wt = mut_num / wt_num.
        let wt_idx = fallback_aa.as_usize().min(19);
        let inv_wt_num = 1.0 / ((counts[wt_idx] as f32) + BLOSUM62_BG_PROBS[wt_idx].max(1e-4));
        let mut dms_delta_e = [0.0f32; 20];
        for (aa_idx, slot) in dms_delta_e.iter_mut().enumerate() {
            if aa_idx == wt_idx {
                *slot = 0.0;
            } else {
                let mut_num = (counts[aa_idx] as f32) + BLOSUM62_BG_PROBS[aa_idx].max(1e-4);
                *slot = (mut_num * inv_wt_num).log2();
            }
        }

        let info_content_bits = if non_gap_total > 0 {
            (occupancy * (max_entropy_bits - entropy).max(0.0)).max(0.0)
        } else {
            0.0
        };
        Self {
            col_idx,
            dominant_residue: ranked[0].residue,
            non_gap_count: non_gap_total,
            occupancy,
            shannon_entropy_bits: entropy,
            info_content_bits,
            top_residues: ranked,
            dms_delta_e,
        }
    }

    /// Returns `true` when this column satisfies the `RM-19` ultraconserved evolutionary lock threshold
    /// (`non_gap_count >= MIN_VIOLATION_NON_GAP_COUNT && occupancy >= 0.50 && shannon_entropy_bits <= 0.25`).
    #[inline]
    #[must_use]
    pub fn is_ultraconserved(&self) -> bool {
        self.non_gap_count >= MIN_VIOLATION_NON_GAP_COUNT
            && self.occupancy >= 0.50
            && self.shannon_entropy_bits <= 0.25
    }
}

/// Complete clade-specific conservation & effective MSA depth profile for a cluster subset.
#[derive(Clone, Debug, PartialEq)]
pub struct CladeConservationProfile {
    pub cluster_id: ClusterId,
    pub matched_seq_count: u32,
    pub total_cluster_seqs: u32,
    pub neff: f32,
    pub neff_per_sqrt_len: f32,
    pub foldability_tier: FoldabilityTier,
    pub columns: Vec<ColumnConservationStats>,
}

pub trait VaultConservationExt<S: VaultStorage> {
    /// Clade-Specific Conservation Comparison (`< 2 ms`):
    /// Computes exact per-column Shannon entropy, occupancy, and top-4 sequence logo frequencies across
    /// `filtered_seqs` (or the entire cluster when `None`) using the **$O(1)$ `DeltaOp::Match` differential
    /// prefix-sum accumulator** (`accumulate_record_column_counts_with_lut`) with zero `.a3m` string allocations.
    fn compute_filtered_column_profile(
        &self,
        cluster_id: ClusterId,
        filtered_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<CladeConservationProfile>;
}

impl<S: VaultStorage> VaultConservationExt<S> for VaultReader<S> {
    fn compute_filtered_column_profile(
        &self,
        cluster_id: ClusterId,
        filtered_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<CladeConservationProfile> {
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
        if matched_ids.is_empty() || c_len == 0 {
            return Ok(CladeConservationProfile {
                cluster_id,
                matched_seq_count: 0,
                total_cluster_seqs: meta.member_count,
                neff: 0.0,
                neff_per_sqrt_len: 0.0,
                foldability_tier: FoldabilityTier::InsufficientShallow,
                columns: Vec::new(),
            });
        }

        // Compute identity-bucket weighted effective MSA depth (Neff)
        let mut bucket_counts = [0u32; IdentityBucket::COUNT];
        for &raw_id in &matched_ids {
            let pct_id = if raw_id == meta.first_seq_id {
                100
            } else {
                SeqId::new(raw_id)
                    .and_then(|sid| view.seq_entry_in_cluster(cluster_id, meta.first_seq_id, sid))
                    .map_or(100, |e| e.pct_id_to_centroid)
            };
            let b = IdentityBucket::from_pct_id(pct_id).as_usize();
            bucket_counts[b] = bucket_counts[b].saturating_add(1);
        }

        let (match_diff, mut col_counts) = fold_reduce_cluster_column_counts(
            self,
            &view,
            cluster_id,
            &meta,
            &profile,
            &matched_ids,
        )?;

        let mut running_matches: i32 = 0;
        let mut columns = Vec::with_capacity(c_len);
        let mut entropy_sum = 0.0f32;
        for (col_idx, (&centroid_aa, counts)) in profile
            .residues
            .iter()
            .zip(col_counts.iter_mut())
            .enumerate()
        {
            running_matches += match_diff[col_idx];
            if running_matches > 0 {
                counts[centroid_aa.as_usize()] =
                    counts[centroid_aa.as_usize()].saturating_add(running_matches.cast_unsigned());
            }
            let c_pos = CentroidPos(u16::try_from(col_idx).unwrap_or(u16::MAX));
            let col_stat =
                ColumnConservationStats::from_counts(c_pos, counts, matched_seq_count, centroid_aa);
            entropy_sum += col_stat.shannon_entropy_bits;
            columns.push(col_stat);
        }

        let mean_h = entropy_sum / (c_len.max(1) as f32);
        let (neff, neff_per_sqrt_len) =
            compute_weighted_neff(&bucket_counts, mean_h, matched_seq_count, c_len);
        let foldability_tier = FoldabilityTier::from_neff(neff);

        Ok(CladeConservationProfile {
            cluster_id,
            matched_seq_count,
            total_cluster_seqs: meta.member_count,
            neff,
            neff_per_sqrt_len,
            foldability_tier,
            columns,
        })
    }
}

fn fold_reduce_cluster_column_counts<S: VaultStorage>(
    reader: &VaultReader<S>,
    view: &pvault_storage::format::PinnedIndexView<'_>,
    cluster_id: ClusterId,
    meta: &pvault_core::types::RawClusterMeta,
    profile: &crate::reader::CentroidProfile,
    matched_ids: &[u32],
) -> anyhow::Result<(Vec<i32>, Vec<[u32; Residue::COUNT]>)> {
    let c_len = profile.residues.len();
    let extent = meta
        .delta_extent()
        .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
    let block_bytes = reader.storage().fetch_extent(extent)?;
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();

    let min_grain = pvault_storage::config::PvaultResourceConfig::global()
        .query
        .rayon_grain_for_centroid_len(c_len);

    Ok(matched_ids
        .par_iter()
        .with_min_len(min_grain)
        .fold(
            || (vec![0i32; c_len + 1], vec![[0u32; Residue::COUNT]; c_len]),
            |(mut diff, mut counts), &raw_id| {
                if let Some(seq_id) = SeqId::new(raw_id)
                    && let Some((entry, role)) =
                        view.resolve_cluster_member(cluster_id, meta, seq_id)
                {
                    match role {
                        ClusterMemberRole::Centroid => {
                            diff[0] += 1;
                            diff[c_len] -= 1;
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
                                let _ = accumulate_record_column_counts_with_lut(
                                    &ctx,
                                    rec,
                                    &mut diff,
                                    &mut counts,
                                );
                            }
                        }
                    }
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
        ))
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
    fn test_rm50_neff_identity_bucket_downweighting_monotonicity() {
        let mean_h = 0.5f32;
        let c_len = 100usize;

        // 100 sequences concentrated in >= 90% / VeryHigh bucket (red_factor = 0.80)
        let (neff_b90_plus, _) = compute_weighted_neff(&[0, 0, 0, 100], mean_h, 100, c_len);
        // 100 sequences distributed across <50%/Low (0.05) and 50-79%/Medium (0.12) buckets
        let (neff_diverged, _) = compute_weighted_neff(&[50, 50, 0, 0], mean_h, 100, c_len);

        assert!(
            neff_b90_plus < 5.0,
            "Expected tight >=90% cluster to have strongly down-weighted Neff, got {neff_b90_plus}"
        );
        assert!(
            neff_diverged > 20.0,
            "Expected diverged <80% cluster to retain high Neff, got {neff_diverged}"
        );
        assert!(
            neff_b90_plus * 5.0 < neff_diverged,
            "Expected >=90% bucket cluster Neff ({neff_b90_plus}) to be < 1/5th of diverged cluster Neff ({neff_diverged})"
        );
        assert_eq!(
            FoldabilityTier::from_neff(neff_b90_plus),
            FoldabilityTier::InsufficientShallow
        );
        assert_eq!(
            FoldabilityTier::from_neff(neff_diverged),
            FoldabilityTier::ModerateConfidence
        );

        // Verify strict ordering across all 4 individual buckets
        let (n0, _) = compute_weighted_neff(&[100, 0, 0, 0], mean_h, 100, c_len);
        let (n1, _) = compute_weighted_neff(&[0, 100, 0, 0], mean_h, 100, c_len);
        let (n2, _) = compute_weighted_neff(&[0, 0, 100, 0], mean_h, 100, c_len);
        let (n3, _) = compute_weighted_neff(&[0, 0, 0, 100], mean_h, 100, c_len);
        assert!(n0 > n1 && n1 > n2 && n2 > n3);
    }

    #[test]
    fn test_rm50_vault_cluster_profile_neff_paralog_vs_diverged() -> anyhow::Result<()> {
        // Cluster 0: 20 near-identical sequences (>=95% identity to centroid)
        // Cluster 1: 20 diverged homologs (~50% identity to centroid)
        let mut sto = String::from(
            "# STOCKHOLM 1.0\n#=GF ID TightParalogs\n#=GF AC PF90001.1\nC0_00 ACDEFGHIKLMNPQRSTVWY\n",
        );
        for i in 1..20 {
            let _ = writeln!(sto, "C0_{i:02} ACDEFGHIKLMNPQRSTVWY");
        }
        sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID DivergedHomologs\n#=GF AC PF90002.1\nC1_00 ACDEFGHIKLMNPQRSTVWY\n");
        let aas = b"ACDEFGHIKLMNPQRSTVWY";
        for i in 1..20 {
            let mut seq = Vec::with_capacity(20);
            for col in 0..20 {
                if col < 10 {
                    seq.push(aas[col]);
                } else {
                    seq.push(aas[(col + i) % 20]);
                }
            }
            let s = String::from_utf8(seq)?;
            let _ = writeln!(sto, "C1_{i:02} {s}");
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("rm50.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let cid0 = ClusterId::new(0).ok_or_else(|| anyhow::anyhow!("cid0"))?;
        let cid1 = ClusterId::new(1).ok_or_else(|| anyhow::anyhow!("cid1"))?;
        let prof_tight = reader.compute_filtered_column_profile(cid0, None)?;
        let prof_div = reader.compute_filtered_column_profile(cid1, None)?;

        assert_eq!(prof_tight.matched_seq_count, 20);
        assert_eq!(prof_div.matched_seq_count, 20);
        assert!(
            prof_tight.neff < prof_div.neff,
            "Tight paralog Neff ({}) must be strictly less than diverged Neff ({})",
            prof_tight.neff,
            prof_div.neff
        );
        assert!(
            prof_tight.neff < 2.0,
            "20 identical sequences in B90Plus should yield Neff < 2.0, got {}",
            prof_tight.neff
        );
        Ok(())
    }
}
