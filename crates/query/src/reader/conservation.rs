//! Clade Conservation, Effective MSA Depth (`Neff`), & Zero-Shot Epistatic DMS Engine
//! (`pvault_query::reader::conservation`).

use crate::reader::VaultReader;
use pvault_codec::delta_codec::{DeltaDecodeContext, accumulate_record_column_counts_with_lut};
use pvault_core::blosum::{BLOSUM62_BG_PROBS, blosum62_dirichlet_column_delta_e};
use pvault_core::types::{
    CentroidCol0, ClusterId, ClusterMemberRole, IdentityBucket, LogoResidueCount, Residue, SeqId,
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

pub use pvault_core::epistasis::{
    ColumnEpistasisCoupling, ColumnEpistasisReport, ConstructBatchRankEntry,
    ConstructFitnessSummary, DEFAULT_DMS_TOP_K, DmsCoordinateFrame, DmsDoubleMutantEntry,
    DmsSingleMutantEntry, EpistasisGatingMode, HoistedColumn3dContacts, MAX_CONSTRUCT_BATCH_SIZE,
    MAX_CONSTRUCT_MUTATED_SITES, MAX_CONSTRUCT_SEQ_LEN, MAX_DMS_WINDOW_COLS, MutationalEffectClass,
    WindowedDmsReport,
};

/// Dirichlet pseudocount concentration $\alpha = 0.10$ distributed over normalized canonical
/// 20-state [`BLOSUM62_BG_PROBS`] (`INV-WAVE5-CLADE-ENTROPY-1`).
pub const CLADE_DIRICHLET_ALPHA: f32 = 0.10;

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "Sequence counts in a single cluster fit within f32 mantissa for smoothed entropy"
)]
fn compute_dirichlet_smoothed_entropy_bits(
    counts: &[u32; Residue::COUNT],
    canon_total: u32,
) -> f32 {
    if canon_total == 0 {
        return 20.0f32.log2();
    }
    let bg_sum: f32 = BLOSUM62_BG_PROBS[..20].iter().sum();
    let inv_bg = if bg_sum > 0.0 { 1.0 / bg_sum } else { 0.05 };
    let inv_denom = 1.0 / ((canon_total as f32) + CLADE_DIRICHLET_ALPHA);
    let mut h_smooth = 0.0f32;
    for (r_idx, &q_raw) in BLOSUM62_BG_PROBS[..20].iter().enumerate() {
        let q_a = q_raw * inv_bg;
        let p_a = ((counts[r_idx] as f32) + CLADE_DIRICHLET_ALPHA * q_a) * inv_denom;
        if p_a > 0.0 {
            h_smooth -= p_a * p_a.log2();
        }
    }
    h_smooth.max(0.0)
}

/// Per-column evolutionary conservation, logo, and zero-shot DMS statistics computed across a filtered clade.
#[derive(Clone, Debug, PartialEq)]
pub struct ColumnConservationStats {
    pub col_idx: CentroidCol0,
    pub dominant_residue: Residue,
    pub non_gap_count: u32,
    pub occupancy: f32,
    pub shannon_entropy_bits: f32,
    /// Dirichlet-smoothed 20-state column entropy ($\alpha = 0.10$) preventing artificial
    /// `H = 0.00 bits` collapse on finite clades while leaving empirical `shannon_entropy_bits` untouched.
    pub smoothed_entropy_bits: f32,
    pub info_content_bits: f32,
    pub top_residues: [LogoResidueCount; 4],
    /// Empirical canonical amino acid frequency distribution across the 20 canonical amino acids
    /// (`Residue::ALL[0..20]`, summing to `1.0` when canonical residues are present, or `0.0` if none).
    pub aa_frequencies: [f32; 20],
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
        col_idx: CentroidCol0,
        counts: &[u32; Residue::COUNT],
        matched_seq_count: u32,
        fallback_aa: Residue,
    ) -> Self {
        let max_entropy_bits = 20.0f32.log2();
        let non_gap_total: u32 = counts.iter().sum();
        let canon_total: u32 = counts[..20].iter().sum();
        let occupancy = if matched_seq_count > 0 {
            (non_gap_total as f32) / (matched_seq_count as f32)
        } else {
            0.0
        };

        let mut entropy = if canon_total > 0 {
            0.0f32
        } else {
            max_entropy_bits
        };
        let mut ranked = [LogoResidueCount {
            residue: fallback_aa,
            count: 0,
        }; 4];
        let mut aa_frequencies = [0.0f32; 20];

        if canon_total > 0 {
            let inv_canon = 1.0 / (canon_total as f32);
            for (r_idx, &c) in counts[..20].iter().enumerate() {
                if c == 0 {
                    continue;
                }
                let p = (c as f32) * inv_canon;
                aa_frequencies[r_idx] = p;
                entropy -= p * p.log2();
            }
            entropy = entropy.clamp(0.0, max_entropy_bits);
        }

        if non_gap_total > 0 {
            for (r_idx, &c) in counts.iter().enumerate() {
                if c == 0 {
                    continue;
                }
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

        // Unified PSI-BLAST BLOSUM62 conditional Dirichlet posterior (Henikoff & Henikoff 1996;
        // Altschul et al. 1997, beta = 10.0). `compute_filtered_column_profile` overwrites this
        // with effective column depth `M_eff_i = neff * occupancy_i` once clade `neff` is known.
        let dms_delta_e =
            blosum62_dirichlet_column_delta_e(&aa_frequencies, canon_total as f32, fallback_aa);

        let smoothed_entropy_bits = compute_dirichlet_smoothed_entropy_bits(counts, canon_total);
        let info_content_bits = if canon_total > 0 {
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
            smoothed_entropy_bits,
            info_content_bits,
            top_residues: ranked,
            aa_frequencies,
            dms_delta_e,
        }
    }

    /// Empirical frequency of the dominant residue (`top_residues[0].count / non_gap_count`).
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "Sequence counts in a single cluster fit within f32 mantissa"
    )]
    pub fn dominant_frequency(&self) -> f32 {
        if self.non_gap_count == 0 {
            0.0
        } else {
            (self.top_residues[0].count as f32) / (self.non_gap_count as f32)
        }
    }

    /// Returns `true` when this column satisfies the Dirichlet-smoothed ultraconserved lock threshold
    /// (`non_gap_count >= MIN_VIOLATION_NON_GAP_COUNT && occupancy >= 0.70 && dominant_frequency >= 0.90 && shannon_entropy_bits <= 0.15 && smoothed_entropy_bits <= 0.25`).
    #[inline]
    #[must_use]
    pub fn is_ultraconserved(&self) -> bool {
        self.non_gap_count >= MIN_VIOLATION_NON_GAP_COUNT
            && self.occupancy >= 0.70
            && self.dominant_frequency() >= 0.90
            && self.shannon_entropy_bits <= 0.15
            && self.smoothed_entropy_bits <= 0.25
    }
}

/// Single-query unanchored evolutionary impossibility conjunction (`INV-WAVE-A1-UNANCHORED-DELTA-E`):
/// returns `true` iff a clade column is deeply conserved (`neff >= 50.0`, `occupancy >= 0.80`,
/// `smoothed_entropy_bits <= 1.0`) AND `query_aa` incurs a centroid-invariant site log-odds
/// penalty `Delta_h_i <= -5.0 nats` relative to `col_stat.dominant_residue`
/// (`LN_2 * blosum62_dirichlet_column_delta_e(&col_stat.aa_frequencies, neff * occupancy, dominant)[query_aa]`).
#[inline]
#[must_use]
pub fn is_single_query_evolutionary_impossibility(
    col_stat: &ColumnConservationStats,
    neff: f32,
    query_aa: Residue,
) -> bool {
    let q_idx = query_aa.as_usize();
    let dom_idx = col_stat.dominant_residue.as_usize();
    if q_idx >= 20
        || dom_idx >= 20
        || query_aa == col_stat.dominant_residue
        || col_stat.non_gap_count == 0
        || !neff.is_finite()
        || !col_stat.occupancy.is_finite()
        || !col_stat.smoothed_entropy_bits.is_finite()
        || neff < 50.0
        || col_stat.occupancy < 0.80
        || col_stat.smoothed_entropy_bits > 1.0
    {
        return false;
    }
    let freq_sum: f32 = col_stat.aa_frequencies.iter().copied().sum();
    if !freq_sum.is_finite() || freq_sum <= 0.0 {
        return false;
    }
    let neff_col = neff * col_stat.occupancy;
    let delta_bits = blosum62_dirichlet_column_delta_e(
        &col_stat.aa_frequencies,
        neff_col,
        col_stat.dominant_residue,
    )[q_idx];
    delta_bits.is_finite() && (delta_bits * core::f32::consts::LN_2) <= -5.0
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
    /// Unfiltered `M`-column cluster centroid reference sequence (`Domain 4`), invariant across facet filters.
    pub centroid_residues: Vec<Residue>,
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
                centroid_residues: profile.residues,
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

        let (mut columns, entropy_sum) = finalize_column_stats_from_counts(
            &profile.residues,
            &match_diff,
            &mut col_counts,
            matched_seq_count,
        );

        let mean_h = entropy_sum / (c_len.max(1) as f32);
        let (neff, neff_per_sqrt_len) =
            compute_weighted_neff(&bucket_counts, mean_h, matched_seq_count, c_len);
        let foldability_tier = FoldabilityTier::from_neff(neff);

        // Finalize per-column DMS landscape with effective column depth `M_eff_i = neff * occupancy_i`
        // under the unified PSI-BLAST BLOSUM62 conditional Dirichlet posterior (beta = 10.0).
        for (col, &centroid_aa) in columns.iter_mut().zip(profile.residues.iter()) {
            let m_eff_i = (neff * col.occupancy).max(0.0);
            col.dms_delta_e =
                blosum62_dirichlet_column_delta_e(&col.aa_frequencies, m_eff_i, centroid_aa);
        }

        Ok(CladeConservationProfile {
            cluster_id,
            matched_seq_count,
            total_cluster_seqs: meta.member_count,
            neff,
            neff_per_sqrt_len,
            foldability_tier,
            centroid_residues: profile.residues,
            columns,
        })
    }
}

pub(super) fn finalize_column_stats_from_counts(
    centroid: &[Residue],
    match_diff: &[i32],
    col_counts: &mut [[u32; Residue::COUNT]],
    matched_seq_count: u32,
) -> (Vec<ColumnConservationStats>, f32) {
    let mut running_matches: i32 = 0;
    let mut columns = Vec::with_capacity(centroid.len());
    let mut entropy_sum = 0.0f32;
    for (col_idx, (&centroid_aa, counts)) in centroid.iter().zip(col_counts.iter_mut()).enumerate()
    {
        running_matches += match_diff[col_idx];
        if running_matches > 0 {
            counts[centroid_aa.as_usize()] =
                counts[centroid_aa.as_usize()].saturating_add(running_matches.cast_unsigned());
        }
        let Some(c_pos) = CentroidCol0::try_from_usize(col_idx) else {
            continue;
        };
        let col_stat =
            ColumnConservationStats::from_counts(c_pos, counts, matched_seq_count, centroid_aa);
        entropy_sum += col_stat.shannon_entropy_bits;
        columns.push(col_stat);
    }
    (columns, entropy_sum)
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
        assert_eq!(prof_tight.centroid_residues.len(), 20);
        let empty_bm = RoaringBitmap::new();
        let prof_empty = reader.compute_filtered_column_profile(cid0, Some(&empty_bm))?;
        assert_eq!(prof_empty.matched_seq_count, 0);
        assert!(prof_empty.columns.is_empty());
        assert_eq!(prof_empty.centroid_residues, prof_tight.centroid_residues);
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

    #[test]
    fn test_conservation_entropy_strictly_over_canonical_20_alphabet() {
        let col0 = CentroidCol0::new(0).expect("col0");
        let max_h = 20.0f32.log2();

        // 1. All-X ambiguous column -> max entropy, zero info content, zero canonical freqs
        let mut all_x = [0u32; Residue::COUNT];
        all_x[Residue::X.as_usize()] = 25;
        let x_stat = ColumnConservationStats::from_counts(col0, &all_x, 25, Residue::X);
        assert!((x_stat.shannon_entropy_bits - max_h).abs() < 1e-6);
        assert!((x_stat.smoothed_entropy_bits - max_h).abs() < 1e-6);
        assert_eq!(x_stat.info_content_bits, 0.0);
        assert_eq!(x_stat.aa_frequencies, [0.0f32; 20]);
        assert_eq!(x_stat.non_gap_count, 25);

        // 2. Pure canonical A mixed with ambiguous X/B/Z must preserve H = 0.0 and freq[A] = 1.0
        let mut mixed_a = [0u32; Residue::COUNT];
        mixed_a[Residue::A.as_usize()] = 18;
        mixed_a[Residue::X.as_usize()] = 4;
        mixed_a[Residue::B.as_usize()] = 2;
        mixed_a[Residue::Z.as_usize()] = 1;
        let a_stat = ColumnConservationStats::from_counts(col0, &mixed_a, 25, Residue::A);
        assert_eq!(a_stat.shannon_entropy_bits, 0.0);
        assert!((a_stat.aa_frequencies[Residue::A.as_usize()] - 1.0).abs() < 1e-6);

        // 3. Uniform 20 canonical AAs + ambiguous X/B/Z must never exceed log2(20)
        let mut uniform_plus_ambig = [10u32; Residue::COUNT];
        uniform_plus_ambig[Residue::X.as_usize()] = 50;
        let u_stat =
            ColumnConservationStats::from_counts(col0, &uniform_plus_ambig, 310, Residue::A);
        assert!(
            u_stat.shannon_entropy_bits <= max_h + 1e-6,
            "entropy {} exceeded log2(20) = {max_h}",
            u_stat.shannon_entropy_bits
        );
        assert!((u_stat.shannon_entropy_bits - max_h).abs() < 1e-5);
    }

    #[test]
    fn test_single_query_impossibility_guards_non_finite_and_empty_stats() {
        let col0 = CentroidCol0::new(0).expect("col0");
        let mut counts = [0u32; Residue::COUNT];
        counts[Residue::W.as_usize()] = 100;
        let valid_w = ColumnConservationStats::from_counts(col0, &counts, 100, Residue::W);
        assert!(is_single_query_evolutionary_impossibility(
            &valid_w,
            100.0,
            Residue::D
        ));
        assert!(!is_single_query_evolutionary_impossibility(
            &valid_w,
            f32::NAN,
            Residue::D
        ));
        assert!(!is_single_query_evolutionary_impossibility(
            &valid_w,
            f32::INFINITY,
            Residue::D
        ));

        let mut zero_freq = valid_w.clone();
        zero_freq.aa_frequencies = [0.0; 20];
        assert!(!is_single_query_evolutionary_impossibility(
            &zero_freq,
            100.0,
            Residue::D
        ));

        let mut zero_nongap = valid_w.clone();
        zero_nongap.non_gap_count = 0;
        assert!(!is_single_query_evolutionary_impossibility(
            &zero_nongap,
            100.0,
            Residue::D
        ));

        let mut non_canonical_dom = valid_w.clone();
        non_canonical_dom.dominant_residue = Residue::X;
        assert!(!is_single_query_evolutionary_impossibility(
            &non_canonical_dom,
            100.0,
            Residue::D
        ));

        let mut nan_entropy = valid_w;
        nan_entropy.smoothed_entropy_bits = f32::NAN;
        assert!(!is_single_query_evolutionary_impossibility(
            &nan_entropy,
            100.0,
            Residue::D
        ));
    }
}
