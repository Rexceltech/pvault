//! Direct Zero-`.a3m` Match-Column Pooled Epistasis & Ekeberg (2013) Sequence Reweighting
//! (`pvault_query::reader::epistasis_pool`).
//!
//! Strictly upholds `INV-AUDIT-NO-A3M-1` and `INV-COMPUTE-GATE-TWO-LANE`: decodes homologous
//! cluster member match columns directly via `decode_record_to_centroid_columns_with_lut_into`
//! and projects them onto the `L`-column anchor frame into a flat contiguous `Vec<u8>` matrix
//! (`N * L` bytes, `N <= 1,024`, `L <= 4,096`), with zero `.a3m` ASCII stringification, zero
//! lowercase insertion decoding, and zero per-member Gotoh realignment.

use crate::reader::VaultReader;
use crate::reader::conservation::{
    CladeConservationProfile, ColumnConservationStats, FoldabilityTier,
    compute_dirichlet_smoothed_entropy_bits_from_freqs, dominant_canonical_residue_from_freqs,
};
use crate::reader::epistasis::{
    ColumnEpistasisReport, ColumnInsertionCounts, HoistedClusterEpistasisTable,
    MAX_EPISTASIS_SAMPLED_ROWS, NON_GAP_BITMASK_SLOT, SampledRowBitmask,
    compute_epistasis_report_from_bitmasks, decode_record_cols_and_insertions,
};
use crate::reader::search::{HomologSearchParams, TransitiveClusterHit, VaultSearchExt};
use pvault_codec::delta_codec::{CENTROID_GAP_BYTE, DeltaDecodeContext};
use pvault_core::blosum::blosum62_dirichlet_column_delta_e;
use pvault_core::search::{CompositionBiasMode, EValueThreshold, HomologSearchPassMode};
use pvault_core::types::{
    CentroidCol, CentroidCol0, ClusterId, ClusterMemberRole, Construct, ConstructPos0, DeltaOp,
    FrameProjection, LogoResidueCount, Residue, SeqId, SequenceDelta, VaultEntityKind,
};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use roaring::RoaringBitmap;

/// Shallow primary-cluster `Neff` gate below which multi-cluster match-column pooling activates.
/// Deep primary clusters (`primary_neff >= 100.0`) are never pooled.
pub const POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD: f32 = 100.0;

/// Maximum number of homologous clusters pooled into a single `FlatMsaMatrix` (`256 x 4 = 1,024`).
pub const POOLED_EPISTASIS_MAX_CLUSTERS: usize = 256;

/// Default diverse members sampled per homologous cluster (`256 x 4 = 1,024` total cap; expands
/// adaptively up to `32` per cluster when fewer than `256` clusters match).
pub const POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER: usize = 4;

/// Maximum adaptive per-cluster cap when fewer than `POOLED_EPISTASIS_MAX_CLUSTERS` match.
const POOLED_EPISTASIS_ADAPTIVE_CLUSTER_CEILING: usize = 24;

/// Pooled Pass-1 `Neff` threshold below which conditional Pass-2 `QueryPssmProfile` search activates
/// (`0 ms` Pass-2 overhead whenever Pass-1 already achieves `Neff >= 150.0`).
pub const POOLED_EPISTASIS_PSSM_SECOND_PASS_NEFF_FLOOR: f32 = 150.0;

/// Minimum centroid sequence identity (`%`) for a secondary cluster to join a pooled MSA.
pub const POOLED_EPISTASIS_MIN_CENTROID_PCT_ID: u8 = 25;

/// Minimum alignment coverage (`%`) required for pooled clusters (`cov_query` or `cov_target`
/// under canonical `MMseqs2` / `ColabFold` `cov_mode = 1`, Steinegger & Söding 2017 / Mirdita et al. 2022).
pub const POOLED_EPISTASIS_MIN_COVERAGE_PCT: u8 = 50;

/// Canonical `MMseqs2` default Karlin-Altschul E-value gate (`-e 1e-3`, Steinegger & Söding 2017)
/// required for secondary clusters admitted into a pooled `FullLengthProtein` MSA
/// (`INV-POOL-COMPBIAS-COVM1-1`).
pub const POOLED_EPISTASIS_TARGET_COV_MAX_EVALUE: f64 = 1e-3;

/// Single-sequence BLOSUM62 bit-score-per-aligned-column floor (`0.25 bits/col`) for
/// bidirectional (`cov_query >= 50% && cov_target >= 50%`, `MMseqs2 cov_mode = 0`) homologs,
/// preserving genuine 25–30% identity globular orthologs while rejecting composition-biased noise.
pub const POOLED_EPISTASIS_BIDIR_MIN_BITS_PER_COL: f64 = 0.25;

/// Stricter Hopf et al. (2017, *Nature Biotechnology* 35:128) `EVmutation` bit-score-per-aligned-column
/// homology density floor (`0.35 bits/col`) for asymmetric / one-sided (`cov_query >= 50%` XOR
/// `cov_target >= 50%`) hits, filtering out spurious repeat-sink and chimeric paralog alignments while
/// remaining strictly database-addition monotone.
pub const POOLED_EPISTASIS_ASYMMETRIC_MIN_BITS_PER_COL: f64 = 0.35;

/// Minimum reciprocal target coverage (`15%`) for query-covering (`cov_query >= 50%`) full-length
/// pooled hits when homology density is below [`POOLED_EPISTASIS_HIGH_CONF_BITS_PER_COL`],
/// rejecting ultra-long non-homologous repeat sinks while preserving genuine multi-domain fusions.
pub const POOLED_EPISTASIS_MIN_RECIPROCAL_TARGET_COV_PCT: u8 = 15;

/// Moderate-to-high confidence bit-score density (`0.50 bits/col`, Hopf 2017) permitting genuine
/// multi-domain fusion orthologs regardless of host protein length.
pub const POOLED_EPISTASIS_HIGH_CONF_BITS_PER_COL: f64 = 0.50;

/// Minimum aligned columns required for a `DomainSlice` cluster hit to contribute to a pooled MSA.
pub const POOLED_EPISTASIS_MIN_DOMAIN_ALIGNED_COLS: usize = 30;

/// Flat 1D matrix byte budget (`4 MiB`) enabling full `1,024`-row pooling up to `L = 4,096`.
pub const POOLED_EPISTASIS_MATRIX_BUDGET_BYTES: usize = 4 * 1024 * 1024;

/// Maximum anchor sequence length eligible for direct multi-cluster match-column pooling
/// (matching `MAX_COLABFOLD_QUERY_RESIDUES = 4,096`).
pub const POOLED_EPISTASIS_MAX_QUERY_LEN: usize = 4_096;

/// Canonical gap sentinel stored inside `FlatMsaMatrix` (`0..20` = canonical `Residue`, `20` = gap),
/// canonically owned by `pvault-core::epistasis`.
pub use pvault_core::epistasis::FLAT_MSA_GAP_BYTE;

/// Parameters controlling direct zero-`.a3m` multi-cluster match-column pooling.
#[derive(Clone, Debug)]
pub struct PooledEpistasisParams<'a> {
    pub primary_cluster_id: Option<ClusterId>,
    pub filtered_seqs: Option<&'a RoaringBitmap>,
    pub max_clusters: usize,
    pub max_seqs_per_cluster: usize,
    pub min_centroid_pct_id: u8,
    pub max_active_cols: usize,
    pub top_k: usize,
    /// APC MI initialization policy (defaults to [`pvault_core::epistasis::ApcMiInitMode::ComputeIfDeep`]
    /// for standalone callers; `VaultService` explicitly opts into `DeferUntilGatingResolved`).
    pub apc_init: pvault_core::epistasis::ApcMiInitMode,
    /// Domain-scoped Potts column selection policy (`FullOccupancyFiltered` by default).
    pub potts_column_scope: pvault_core::epistasis::PottsColumnScope,
}

impl Default for PooledEpistasisParams<'_> {
    fn default() -> Self {
        Self {
            primary_cluster_id: None,
            filtered_seqs: None,
            max_clusters: POOLED_EPISTASIS_MAX_CLUSTERS,
            max_seqs_per_cluster: POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER,
            min_centroid_pct_id: POOLED_EPISTASIS_MIN_CENTROID_PCT_ID,
            max_active_cols: 32,
            top_k: 16,
            apc_init: pvault_core::epistasis::ApcMiInitMode::ComputeIfDeep,
            potts_column_scope: pvault_core::epistasis::PottsColumnScope::FullOccupancyFiltered,
        }
    }
}

/// Output of direct zero-`.a3m` multi-cluster match-column pooling.
#[derive(Clone, Debug)]
pub struct PooledEpistasisResult {
    pub clade_profile: CladeConservationProfile,
    pub hoisted: HoistedClusterEpistasisTable,
    pub pooled_cluster_count: usize,
    pub pooled_raw_seqs: usize,
}

/// Computes exact symmetric non-gap Jaccard Ekeberg (2013) sequence weights (`w_s = 1 / m_s`,
/// `id(s, t) = matches(s, t) / union_non_gap(s, t) >= 0.80`, returning `0.0` when `union == 0`)
/// over a flat row-major `n_rows × l_cols` canonical AA matrix (`0..20` = AA, `>= 20` = gap).
///
/// Uses mathematically exact $O(1)$ non-gap count pruning (`5 * min(u_s, u_t) < 4 * max(u_s, u_t)`)
/// and monotonic prefix disagreement early exit (`4 * D_k > min(u_s, u_t)`) in 8-byte chunks,
/// parallelized deterministically via Rayon when `n_rows >= 128`.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Neighbor counts m_s <= 1024 fit exactly in f32 mantissa"
)]
pub fn compute_ekeberg_sequence_weights(flat_msa: &[u8], n_rows: usize, l_cols: usize) -> Vec<f32> {
    if n_rows == 0 || l_cols == 0 || flat_msa.len() < n_rows.saturating_mul(l_cols) {
        return Vec::new();
    }
    let non_gap_counts: Vec<u32> = (0..n_rows)
        .map(|s| {
            let row = &flat_msa[s * l_cols..(s + 1) * l_cols];
            let mut cnt = 0u32;
            for &b in row {
                cnt += u32::from(b < FLAT_MSA_GAP_BYTE);
            }
            cnt
        })
        .collect();

    let eval_row = |s: usize| -> f32 {
        let row_s = &flat_msa[s * l_cols..(s + 1) * l_cols];
        let u_s = non_gap_counts[s];
        let mut neighbors = 1u32;
        if u_s > 0 {
            for t in 0..n_rows {
                if t == s {
                    continue;
                }
                let u_t = non_gap_counts[t];
                let u_min = u_s.min(u_t);
                let u_max = u_s.max(u_t);
                // Exact upper bound: M <= u_min and U >= u_max => M/U <= u_min/u_max.
                if u_min == 0 || u_min.saturating_mul(5) < u_max.saturating_mul(4) {
                    continue;
                }
                let row_t = &flat_msa[t * l_cols..(t + 1) * l_cols];
                if ekeberg_pair_ge_80pct(row_s, row_t, u_min) {
                    neighbors += 1;
                }
            }
        }
        1.0 / (neighbors as f32)
    };

    if n_rows >= 128 {
        (0..n_rows).into_par_iter().map(eval_row).collect()
    } else {
        (0..n_rows).map(eval_row).collect()
    }
}

/// Exact early-exit test for `matches(row_s, row_t) / union_non_gap(row_s, row_t) >= 4/5`.
///
/// Because `U = M + D` and final `M <= u_min`, `5*M >= 4*(M + D) <=> M >= 4*D`, so the moment
/// `4 * D > u_min`, reaching `>= 0.80` is mathematically impossible regardless of remaining columns.
#[inline]
fn ekeberg_pair_ge_80pct(row_s: &[u8], row_t: &[u8], u_min: u32) -> bool {
    let mut matches = 0u32;
    let mut disagreements = 0u32;
    let (chunks_s, rem_s) = row_s.as_chunks::<8>();
    let (chunks_t, rem_t) = row_t.as_chunks::<8>();

    for (cs, ct) in chunks_s.iter().zip(chunks_t.iter()) {
        for k in 0..8 {
            let a = cs[k];
            let b = ct[k];
            let a_ok = a < FLAT_MSA_GAP_BYTE;
            let b_ok = b < FLAT_MSA_GAP_BYTE;
            if a_ok && b_ok && a == b {
                matches += 1;
            } else if a_ok || b_ok {
                disagreements += 1;
            }
        }
        if disagreements.saturating_mul(4) > u_min {
            return false;
        }
    }
    for (&a, &b) in rem_s.iter().zip(rem_t.iter()) {
        let a_ok = a < FLAT_MSA_GAP_BYTE;
        let b_ok = b < FLAT_MSA_GAP_BYTE;
        if a_ok && b_ok && a == b {
            matches += 1;
        } else if a_ok || b_ok {
            disagreements += 1;
        }
    }
    let union = matches.saturating_add(disagreements);
    union > 0 && matches.saturating_mul(5) >= union.saturating_mul(4)
}

/// Extracts aligned `(anchor_col_0based, centroid_col_0based)` pairs directly from a
/// `query_to_centroid` [`SequenceDelta`] without invoking Gotoh alignment.
fn aligned_pairs_from_query_delta(
    delta: &SequenceDelta,
    anchor_len: usize,
    centroid_len: usize,
) -> Vec<(u16, u16)> {
    let mut pairs = Vec::with_capacity(anchor_len.min(centroid_len));
    let mut q_pos = usize::from(delta.start_pos);
    let mut c_pos = 0usize;
    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                let n = usize::from(len.get());
                for _ in 0..n {
                    if q_pos < anchor_len
                        && c_pos < centroid_len
                        && let (Ok(q_u16), Ok(c_u16)) = (u16::try_from(q_pos), u16::try_from(c_pos))
                    {
                        pairs.push((q_u16, c_u16));
                    }
                    q_pos += 1;
                    c_pos += 1;
                }
            }
            DeltaOp::Substitute { ranks } => {
                for _ in 0..ranks.len() {
                    if q_pos < anchor_len
                        && c_pos < centroid_len
                        && let (Ok(q_u16), Ok(c_u16)) = (u16::try_from(q_pos), u16::try_from(c_pos))
                    {
                        pairs.push((q_u16, c_u16));
                    }
                    q_pos += 1;
                    c_pos += 1;
                }
            }
            DeltaOp::Delete { len } => {
                q_pos += usize::from(len.get());
            }
            DeltaOp::Insert { residues } => {
                c_pos += residues.len();
            }
        }
    }
    pairs
}

fn aligned_pairs_from_frame_projection(
    anchor_residues: &[Residue],
    centroid_residues: &[Residue],
) -> Vec<(u16, u16)> {
    let proj = FrameProjection::<Construct, CentroidCol>::build(anchor_residues, centroid_residues);
    let mut pairs = Vec::with_capacity(proj.aligned_pair_count());
    for q_idx in 0..anchor_residues.len() {
        if let Some(q0) = ConstructPos0::try_from_usize(q_idx)
            && let Some(c0) = proj.project_0based(q0)
            && let Ok(q_u16) = u16::try_from(q_idx)
        {
            pairs.push((q_u16, c0.get()));
        }
    }
    pairs
}

/// Canonical `MMseqs2` / `ColabFold` coverage policy for multi-cluster epistasis pooling
/// (`INV-POOL-COMPBIAS-COVM1-1`, Steinegger & Söding 2017; Mirdita et al. 2022).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PoolingCoveragePolicy {
    /// Domain-slice vault (`pfam_a`): target coverage `>= 50%` over at least `min(30, anchor_len)` columns.
    DomainSliceTarget,
    /// Full-length protein vault (`sprot`, `uniref30`, `envdb`): query coverage `>= 50%` (`cov_mode = 2`)
    /// OR target coverage `>= 50%` (`cov_mode = 1`) at canonical `MMseqs2` Karlin-Altschul `e_value <= 1e-3`.
    FullLengthOrTargetDomain,
}

/// Per-hit paralog-safe homology density & reciprocal-coverage filter (`MMseqs2` Karlin-Altschul
/// `E <= 1e-3`, Hopf et al. 2017 `EVmutation` `bits/col` density, database-addition monotone).
#[derive(Copy, Clone, Debug)]
struct PoolingParalogFilter {
    max_e_value: f64,
    bidir_min_bits_per_col: f64,
    asymmetric_min_bits_per_col: f64,
    min_reciprocal_target_cov_pct: u8,
    high_conf_bits_per_col: f64,
}

impl Default for PoolingParalogFilter {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl PoolingParalogFilter {
    const DEFAULT: Self = Self {
        max_e_value: POOLED_EPISTASIS_TARGET_COV_MAX_EVALUE,
        bidir_min_bits_per_col: POOLED_EPISTASIS_BIDIR_MIN_BITS_PER_COL,
        asymmetric_min_bits_per_col: POOLED_EPISTASIS_ASYMMETRIC_MIN_BITS_PER_COL,
        min_reciprocal_target_cov_pct: POOLED_EPISTASIS_MIN_RECIPROCAL_TARGET_COV_PCT,
        high_conf_bits_per_col: POOLED_EPISTASIS_HIGH_CONF_BITS_PER_COL,
    };

    #[inline]
    fn admits_full_length_hit(self, hit: &TransitiveClusterHit) -> bool {
        if !hit.e_value.is_finite()
            || !hit.bit_score.is_finite()
            || hit.bit_score <= 0.0
            || hit.aln_len == 0
            || hit.e_value > self.max_e_value
        {
            return false;
        }
        let bits_per_col = f64::from(hit.bit_score) / f64::from(hit.aln_len);
        if !bits_per_col.is_finite() {
            return false;
        }
        let cov_q_ok = hit.cov_query >= POOLED_EPISTASIS_MIN_COVERAGE_PCT;
        let cov_t_ok = hit.cov_target >= POOLED_EPISTASIS_MIN_COVERAGE_PCT;
        if cov_q_ok && cov_t_ok {
            return bits_per_col >= self.bidir_min_bits_per_col;
        }
        if bits_per_col < self.asymmetric_min_bits_per_col {
            return false;
        }
        if cov_t_ok {
            return true;
        }
        if cov_q_ok {
            return hit.cov_target >= self.min_reciprocal_target_cov_pct
                || bits_per_col >= self.high_conf_bits_per_col;
        }
        false
    }
}

/// Closed coverage-symmetry tier for a pooled homologous cluster (`MMseqs2 cov_mode = 0` vs `1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ClusterOrthologTier {
    /// Primary cluster or bidirectional full-length ortholog (`cov_query >= 50% && cov_target >= 50%`).
    BidirectionalOrtholog,
    /// Asymmetric / single-domain hit (`cov_query < 50%` XOR `cov_target < 50%`).
    AsymmetricDomainHit,
}

impl ClusterOrthologTier {
    #[inline]
    const fn from_hit(hit: &TransitiveClusterHit) -> Self {
        if hit.cov_query >= POOLED_EPISTASIS_MIN_COVERAGE_PCT
            && hit.cov_target >= POOLED_EPISTASIS_MIN_COVERAGE_PCT
        {
            Self::BidirectionalOrtholog
        } else {
            Self::AsymmetricDomainHit
        }
    }

    #[inline]
    const fn waterfill_weight(self) -> usize {
        match self {
            Self::BidirectionalOrtholog => 2,
            Self::AsymmetricDomainHit => 1,
        }
    }
}

/// Closed policy governing per-cluster member quota allocation within the `<= 1,024` row cap.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ClusterQuotaPolicy {
    /// Weighted water-filling across remaining clusters (`2x` weight for bidirectional full-length
    /// orthologs vs `1x` for asymmetric single-domain hits; `4` per cluster at `256` bidirectional
    /// clusters, expanding up to `24` when fewer clusters match so `Neff` is never starved).
    AdaptiveBreadthFirst {
        min_per_cluster: usize,
        max_per_cluster: usize,
    },
    /// Explicit caller-specified per-cluster cap.
    FixedPerCluster(usize),
}

impl ClusterQuotaPolicy {
    #[inline]
    fn from_params(max_seqs_per_cluster: usize) -> Self {
        if max_seqs_per_cluster == POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER {
            Self::AdaptiveBreadthFirst {
                min_per_cluster: POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER,
                max_per_cluster: POOLED_EPISTASIS_ADAPTIVE_CLUSTER_CEILING,
            }
        } else {
            Self::FixedPerCluster(max_seqs_per_cluster.max(1))
        }
    }

    #[inline]
    fn quota_for_cluster(
        self,
        remaining_budget: usize,
        remaining_weighted_plans: usize,
        tier: ClusterOrthologTier,
    ) -> usize {
        if remaining_budget == 0 || remaining_weighted_plans == 0 {
            return 0;
        }
        match self {
            Self::AdaptiveBreadthFirst {
                min_per_cluster,
                max_per_cluster,
            } => {
                let w = tier.waterfill_weight();
                let min_q = match tier {
                    ClusterOrthologTier::BidirectionalOrtholog => min_per_cluster,
                    ClusterOrthologTier::AsymmetricDomainHit => (min_per_cluster / 2).max(2),
                };
                remaining_budget
                    .saturating_mul(w)
                    .div_ceil(remaining_weighted_plans)
                    .clamp(min_q, max_per_cluster)
                    .min(remaining_budget)
            }
            Self::FixedPerCluster(cap) => cap.min(remaining_budget),
        }
    }
}

/// Closed outcome ADT of conditional Pass-1 / Pass-2 `QueryPssmProfile` pooling orchestration.
#[derive(Copy, Clone, Debug, PartialEq)]
enum PoolingPassOutcome {
    SufficientAfterPass1 {
        pass1_neff: f32,
    },
    ExpandedWithPssmPass2 {
        pass1_neff: f32,
        pass2_neff: f32,
        added_clusters: usize,
    },
}

impl PoolingCoveragePolicy {
    #[inline]
    const fn for_entity_kind(entity_kind: VaultEntityKind) -> Self {
        match entity_kind {
            VaultEntityKind::DomainSlice => Self::DomainSliceTarget,
            VaultEntityKind::FullLengthProtein => Self::FullLengthOrTargetDomain,
        }
    }

    #[inline]
    fn admits_hit(
        self,
        hit: &TransitiveClusterHit,
        anchor_len: usize,
        min_pct_id: u8,
        paralog_filter: PoolingParalogFilter,
    ) -> bool {
        if hit.pct_id_to_query < min_pct_id && hit.pct_id_aligned < min_pct_id {
            return false;
        }
        match self {
            Self::DomainSliceTarget => {
                let min_cols = POOLED_EPISTASIS_MIN_DOMAIN_ALIGNED_COLS.min(anchor_len);
                let aligned_q_cols = usize::from(
                    hit.query_span
                        .end_1based()
                        .saturating_sub(hit.query_span.start_1based())
                        .saturating_add(1),
                );
                hit.cov_target >= POOLED_EPISTASIS_MIN_COVERAGE_PCT && aligned_q_cols >= min_cols
            }
            Self::FullLengthOrTargetDomain => paralog_filter.admits_full_length_hit(hit),
        }
    }
}

fn hit_passes_pooling_coverage_with_filter(
    hit: &TransitiveClusterHit,
    entity_kind: VaultEntityKind,
    anchor_len: usize,
    min_pct_id: u8,
    paralog_filter: PoolingParalogFilter,
) -> bool {
    PoolingCoveragePolicy::for_entity_kind(entity_kind).admits_hit(
        hit,
        anchor_len,
        min_pct_id,
        paralog_filter,
    )
}

#[cfg(test)]
fn hit_passes_pooling_coverage(
    hit: &TransitiveClusterHit,
    entity_kind: VaultEntityKind,
    anchor_len: usize,
) -> bool {
    hit_passes_pooling_coverage_with_filter(
        hit,
        entity_kind,
        anchor_len,
        POOLED_EPISTASIS_MIN_CENTROID_PCT_ID,
        PoolingParalogFilter::DEFAULT,
    )
}

/// Deterministically selects up to `cap` maximally `%id`-spread members from a cluster:
/// always includes the cluster centroid (`meta.first_seq_id`) first when eligible, then sorts
/// a bounded `<= 512` candidate pool by `(pct_id_to_centroid ASC, seq_id ASC)` via $O(1)$
/// `mmap` `seq_dir` lookups and picks across evenly spaced divergence strata.
pub(crate) fn select_diverse_cluster_member_ids(
    view: &pvault_storage::format::PinnedIndexView<'_>,
    cluster_id: ClusterId,
    meta: &pvault_core::types::RawClusterMeta,
    filtered_seqs: Option<&RoaringBitmap>,
    cap: usize,
) -> Vec<u32> {
    if cap == 0 {
        return Vec::new();
    }
    let seq_range = meta.seq_id_range();
    let pool_cap = cap.max(512);
    let candidates: Vec<u32> = if let Some(bm) = filtered_seqs {
        let all: Vec<u32> = bm.range(seq_range).collect();
        if all.len() <= pool_cap {
            all
        } else {
            (0..pool_cap)
                .map(|s| all[(s * all.len()) / pool_cap])
                .collect()
        }
    } else {
        let count = seq_range.len();
        if count <= pool_cap {
            seq_range.collect()
        } else {
            (0..pool_cap)
                .map(|s| {
                    let off = u32::try_from((s * count) / pool_cap).unwrap_or(0);
                    seq_range.start + off
                })
                .collect()
        }
    };
    if candidates.len() <= cap {
        return candidates;
    }

    let seq_dir = view.seq_dir();
    let mut selected = Vec::with_capacity(cap);
    let mut non_centroids: Vec<(u8, u32)> = Vec::with_capacity(candidates.len());
    for raw_id in candidates {
        if raw_id == meta.first_seq_id {
            selected.push(raw_id);
        } else {
            let pct = SeqId::new(raw_id)
                .and_then(|sid| seq_dir.member_delta_attrs(sid, cluster_id, meta.first_seq_id))
                .map_or(100, |(_, pct_id, _)| pct_id);
            non_centroids.push((pct, raw_id));
        }
    }
    let rem = cap.saturating_sub(selected.len());
    if rem == 0 || non_centroids.is_empty() {
        selected.truncate(cap);
        return selected;
    }
    non_centroids.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let m = non_centroids.len();
    if m <= rem {
        selected.extend(non_centroids.into_iter().map(|(_, id)| id));
        return selected;
    }
    // Descending `%id` stratification across `[0 ..= 90% of (m - 1)]`: always retains the closest
    // non-centroid homolog (`idx = 0`, preserving Band-1 >=90% parent anchoring) while spanning
    // diverse evolutionary strata and excluding the single most divergent misaligned tail outlier.
    if rem == 1 {
        selected.push(non_centroids[0].1);
        return selected;
    }
    let span = (((m - 1) * 9) / 10).max(rem - 1).min(m - 1);
    for s in 0..rem {
        let idx = (s * span) / (rem - 1);
        selected.push(non_centroids[idx].1);
    }
    selected
}

struct PooledClusterPlan {
    cluster_id: ClusterId,
    aligned_pairs: Vec<(u16, u16)>,
    ortholog_tier: ClusterOrthologTier,
}

#[derive(Copy, Clone, Debug)]
struct HitAdmissionScope {
    entity_kind: VaultEntityKind,
    anchor_len: usize,
    min_pct_id: u8,
    max_clusters: usize,
    paralog_filter: PoolingParalogFilter,
}

fn append_hits_to_plans(
    hits: &[TransitiveClusterHit],
    scope: HitAdmissionScope,
    seen_cids: &mut Vec<u32>,
    plans: &mut Vec<PooledClusterPlan>,
    admitted_hits: &mut Vec<TransitiveClusterHit>,
) -> usize {
    let mut added = 0usize;
    for hit in hits {
        if plans.len() >= scope.max_clusters {
            break;
        }
        if seen_cids.contains(&hit.cluster_id.get()) {
            continue;
        }
        if !hit_passes_pooling_coverage_with_filter(
            hit,
            scope.entity_kind,
            scope.anchor_len,
            scope.min_pct_id,
            scope.paralog_filter,
        ) {
            continue;
        }
        let pairs = aligned_pairs_from_query_delta(
            &hit.query_to_centroid,
            scope.anchor_len,
            usize::from(hit.centroid_len),
        );
        if pairs.is_empty() {
            continue;
        }
        seen_cids.push(hit.cluster_id.get());
        plans.push(PooledClusterPlan {
            cluster_id: hit.cluster_id,
            aligned_pairs: pairs,
            ortholog_tier: ClusterOrthologTier::from_hit(hit),
        });
        admitted_hits.push(hit.clone());
        added += 1;
    }
    added
}

fn collect_pass1_pooled_plans<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
) -> (Vec<PooledClusterPlan>, Vec<u32>, Vec<TransitiveClusterHit>) {
    let search_params = HomologSearchParams {
        min_pct_id: params.min_centroid_pct_id,
        min_cov: 0,
        max_e_value: EValueThreshold::new(1e-2),
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::SinglePassFast,
        candidate_seqs: params.filtered_seqs,
        ..HomologSearchParams::default()
    };
    let hits = reader.search_homologous_clusters_with_params(anchor_residues, &search_params);
    let entity_kind = reader.entity_kind();
    let max_clusters = params.max_clusters.max(1);

    let mut plans = Vec::with_capacity(max_clusters.min(hits.len().saturating_add(1)));
    let mut seen_cids: Vec<u32> = Vec::with_capacity(max_clusters);
    let mut admitted_hits: Vec<TransitiveClusterHit> = Vec::with_capacity(hits.len().min(64));

    if let Some(primary_cid) = params.primary_cluster_id
        && let Ok(profile) = reader.unpack_centroid_profile(primary_cid)
    {
        let pairs = aligned_pairs_from_frame_projection(anchor_residues, &profile.residues);
        if !pairs.is_empty() {
            seen_cids.push(primary_cid.get());
            plans.push(PooledClusterPlan {
                cluster_id: primary_cid,
                aligned_pairs: pairs,
                ortholog_tier: ClusterOrthologTier::BidirectionalOrtholog,
            });
        }
    }

    let scope = HitAdmissionScope {
        entity_kind,
        anchor_len: anchor_residues.len(),
        min_pct_id: params.min_centroid_pct_id,
        max_clusters,
        paralog_filter: PoolingParalogFilter::DEFAULT,
    };
    let _ = append_hits_to_plans(&hits, scope, &mut seen_cids, &mut plans, &mut admitted_hits);
    (plans, seen_cids, admitted_hits)
}

#[cfg(test)]
fn collect_pooled_cluster_plans<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
) -> Vec<PooledClusterPlan> {
    collect_pass1_pooled_plans(reader, anchor_residues, params).0
}

fn expand_plans_with_pssm_pass2<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
    pass1_hits: &[TransitiveClusterHit],
    seen_cids: &mut Vec<u32>,
    plans: &mut Vec<PooledClusterPlan>,
) -> usize {
    let max_clusters = params.max_clusters.max(1);
    if plans.len() >= max_clusters {
        return 0;
    }
    let seeds = reader.extract_seed_centroids(anchor_residues, pass1_hits, 64);
    let pass_mode = if pass1_hits.len() < 256 {
        HomologSearchPassMode::TwoPassAdaptive
    } else {
        HomologSearchPassMode::TwoPassForced
    };
    let pass2_params = HomologSearchParams {
        min_pct_id: params.min_centroid_pct_id,
        min_cov: 0,
        max_e_value: EValueThreshold::new(1e-3),
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode,
        candidate_seqs: params.filtered_seqs,
        external_seed_centroids: &seeds,
        ..HomologSearchParams::default()
    };
    let pass2_hits = reader.search_homologous_clusters_with_params(anchor_residues, &pass2_params);
    let mut extra_hits = Vec::new();
    let scope = HitAdmissionScope {
        entity_kind: reader.entity_kind(),
        anchor_len: anchor_residues.len(),
        min_pct_id: params.min_centroid_pct_id,
        max_clusters,
        paralog_filter: PoolingParalogFilter::DEFAULT,
    };
    append_hits_to_plans(&pass2_hits, scope, seen_cids, plans, &mut extra_hits)
}

struct FlatMsaBuilder {
    l_cols: usize,
    quota_policy: ClusterQuotaPolicy,
    max_total_rows: usize,
    entity_kind: VaultEntityKind,
    flat_msa: Vec<u8>,
    col_ins_counts: Vec<ColumnInsertionCounts>,
    n_rows: usize,
}

impl FlatMsaBuilder {
    fn new(l_cols: usize, quota_policy: ClusterQuotaPolicy, entity_kind: VaultEntityKind) -> Self {
        let max_total_rows = (POOLED_EPISTASIS_MATRIX_BUDGET_BYTES / l_cols.max(1))
            .clamp(128, MAX_EPISTASIS_SAMPLED_ROWS);
        Self {
            l_cols,
            quota_policy,
            max_total_rows,
            entity_kind,
            flat_msa: Vec::with_capacity(max_total_rows.min(256) * l_cols),
            col_ins_counts: vec![ColumnInsertionCounts::default(); l_cols],
            n_rows: 0,
        }
    }

    #[inline]
    fn min_row_non_gap_for_plan(&self, aligned_cols: usize) -> usize {
        match self.entity_kind {
            VaultEntityKind::DomainSlice => 15.min(self.l_cols),
            VaultEntityKind::FullLengthProtein => {
                (self.l_cols / 4).min(aligned_cols.div_ceil(2)).max(1)
            }
        }
    }

    fn push_anchor_row(&mut self, anchor_residues: &[Residue]) {
        let mut non_gap = 0usize;
        for &res in anchor_residues {
            let b = res.as_u8();
            if b < FLAT_MSA_GAP_BYTE {
                self.flat_msa.push(b);
                non_gap += 1;
            } else {
                self.flat_msa.push(FLAT_MSA_GAP_BYTE);
            }
        }
        if non_gap > 0 {
            self.n_rows = 1;
        } else {
            self.flat_msa.clear();
        }
    }

    /// Projects internal member insertions (`committed_ins`) and internal centroid-to-anchor
    /// insertions onto anchor columns, deduplicating per row so `ins_open_rows <= sampled_rows`
    /// (`INV-S3A-3`, Trap A fix).
    fn record_projected_row_insertions(
        &mut self,
        plan: &PooledClusterPlan,
        c_to_q: &[u16],
        member_col_bytes: &[u8],
        committed_ins: &[(usize, u32)],
        last_mapped_q: usize,
        row_ins_scratch: &mut Vec<(usize, u32)>,
    ) {
        row_ins_scratch.clear();
        let add_event = |scratch: &mut Vec<(usize, u32)>, q_col: usize, len: u32| {
            if len == 0 || q_col >= last_mapped_q {
                return;
            }
            if let Some(existing) = scratch.iter_mut().find(|e| e.0 == q_col) {
                existing.1 = existing.1.saturating_add(len);
            } else {
                scratch.push((q_col, len));
            }
        };

        // 1. Member-relative insertions inside the centroid frame projected onto anchor columns.
        for &(left_c_col, ins_len) in committed_ins {
            if let Some(&q_u16) = c_to_q.get(left_c_col)
                && q_u16 != u16::MAX
            {
                add_event(row_ins_scratch, usize::from(q_u16), ins_len);
            }
        }

        // 2. Centroid-relative internal insertions between consecutive aligned anchor columns.
        for pair_win in plan.aligned_pairs.windows(2) {
            let (q0, c0) = (usize::from(pair_win[0].0), usize::from(pair_win[0].1));
            let c1 = usize::from(pair_win[1].1);
            if c1 > c0 + 1 && q0 < last_mapped_q {
                let mut extra = 0u32;
                for &b in member_col_bytes.iter().take(c1).skip(c0 + 1) {
                    extra += u32::from(b < FLAT_MSA_GAP_BYTE);
                }
                add_event(row_ins_scratch, q0, extra);
            }
        }

        for &(q_col, total_len) in row_ins_scratch.iter() {
            if let Some(slot) = self.col_ins_counts.get_mut(q_col) {
                slot.record_event(total_len);
            }
        }
    }
}

/// Reusable scratch buffers for single-cluster member decode & insertion projection.
struct PoolMemberScratch {
    col_bytes_buf: Vec<u8>,
    pending_ins: Vec<(usize, u32)>,
    committed_ins: Vec<(usize, u32)>,
    row_ins: Vec<(usize, u32)>,
    scratch_row: Vec<u8>,
}

impl PoolMemberScratch {
    fn new(c_len: usize, l_cols: usize) -> Self {
        Self {
            col_bytes_buf: vec![CENTROID_GAP_BYTE; c_len],
            pending_ins: Vec::new(),
            committed_ins: Vec::new(),
            row_ins: Vec::new(),
            scratch_row: vec![FLAT_MSA_GAP_BYTE; l_cols],
        }
    }
}

/// Immutable per-cluster decode environment for [`FlatMsaBuilder::append_member_row`].
struct PoolClusterDecodeCtx<'a> {
    plan: &'a PooledClusterPlan,
    profile: &'a crate::reader::CentroidProfile,
    centroid_bytes: &'a [u8],
    c_to_q: &'a [u16],
    block_bytes: &'a [u8],
    tables: &'a pvault_codec::tables::FrozenStaticCdfTables,
    luts: &'a pvault_codec::tables::StaticDecodeLutTables,
}

impl FlatMsaBuilder {
    fn append_member_row(
        &mut self,
        ctx: &PoolClusterDecodeCtx<'_>,
        entry: pvault_core::types::RawSeqEntry,
        role: ClusterMemberRole,
        scratch: &mut PoolMemberScratch,
    ) -> bool {
        scratch.scratch_row.fill(FLAT_MSA_GAP_BYTE);
        scratch.committed_ins.clear();
        let mut non_gap_mapped = 0usize;
        let mut last_mapped_q = 0usize;

        let member_slice: &[u8] = match role {
            ClusterMemberRole::Centroid => {
                for &(q_col, c_col) in &ctx.plan.aligned_pairs {
                    if let Some(&res) = ctx.profile.residues.get(usize::from(c_col)) {
                        let b = res.as_u8();
                        if b < FLAT_MSA_GAP_BYTE {
                            let qi = usize::from(q_col);
                            scratch.scratch_row[qi] = b;
                            non_gap_mapped += 1;
                            last_mapped_q = last_mapped_q.max(qi);
                        }
                    }
                }
                ctx.centroid_bytes
            }
            ClusterMemberRole::DeltaRecord { .. } => {
                let Some(rec) = role.slice_from_block(ctx.block_bytes) else {
                    return false;
                };
                let dctx = DeltaDecodeContext {
                    tables: ctx.tables,
                    luts: ctx.luts,
                    centroid: &ctx.profile.residues,
                    col_entropy_bins: &ctx.profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                if decode_record_cols_and_insertions(
                    &dctx,
                    rec,
                    &mut scratch.col_bytes_buf,
                    &mut scratch.pending_ins,
                    &mut scratch.committed_ins,
                )
                .is_err()
                {
                    return false;
                }
                for &(q_col, c_col) in &ctx.plan.aligned_pairs {
                    if let Some(&b) = scratch.col_bytes_buf.get(usize::from(c_col))
                        && b < FLAT_MSA_GAP_BYTE
                    {
                        let qi = usize::from(q_col);
                        scratch.scratch_row[qi] = b;
                        non_gap_mapped += 1;
                        last_mapped_q = last_mapped_q.max(qi);
                    }
                }
                &scratch.col_bytes_buf
            }
        };

        let min_row_non_gap = self.min_row_non_gap_for_plan(ctx.plan.aligned_pairs.len());
        if non_gap_mapped < min_row_non_gap {
            return false;
        }
        self.flat_msa.extend_from_slice(&scratch.scratch_row);
        self.n_rows += 1;
        if non_gap_mapped >= 2 {
            self.record_projected_row_insertions(
                ctx.plan,
                ctx.c_to_q,
                member_slice,
                &scratch.committed_ins,
                last_mapped_q,
                &mut scratch.row_ins,
            );
        }
        true
    }

    fn append_cluster_rows<S: VaultStorage>(
        &mut self,
        reader: &VaultReader<S>,
        plan: &PooledClusterPlan,
        filtered_seqs: Option<&RoaringBitmap>,
        remaining_weighted_plans: usize,
    ) -> usize {
        let view = reader.index_view();
        let Some(meta) = view.cluster_meta(plan.cluster_id) else {
            return 0;
        };
        let Ok(profile) = reader.unpack_centroid_profile(plan.cluster_id) else {
            return 0;
        };
        let c_len = profile.residues.len();
        if c_len == 0 {
            return 0;
        }
        let remaining_budget = self.max_total_rows.saturating_sub(self.n_rows);
        let quota = self.quota_policy.quota_for_cluster(
            remaining_budget,
            remaining_weighted_plans,
            plan.ortholog_tier,
        );
        if quota == 0 {
            return 0;
        }
        let sampled_ids =
            select_diverse_cluster_member_ids(&view, plan.cluster_id, &meta, filtered_seqs, quota);
        if sampled_ids.is_empty() {
            return 0;
        }
        let block_bytes = if meta.member_count > 1 {
            let Some(extent) = meta.delta_extent() else {
                return 0;
            };
            let Ok(bytes) = reader.storage().fetch_extent(extent) else {
                return 0;
            };
            bytes
        } else {
            bytes::Bytes::new()
        };

        let mut c_to_q = vec![u16::MAX; c_len];
        for &(q_col, c_col) in &plan.aligned_pairs {
            if let Some(slot) = c_to_q.get_mut(usize::from(c_col)) {
                *slot = q_col;
            }
        }
        let ctx = PoolClusterDecodeCtx {
            plan,
            profile: &profile,
            centroid_bytes: pvault_core::simd::residue_slice_as_u8(&profile.residues),
            c_to_q: &c_to_q,
            block_bytes: &block_bytes,
            tables: &view.header().global_rans_cdfs,
            luts: reader.decode_luts(),
        };
        let mut scratch = PoolMemberScratch::new(c_len, self.l_cols);
        let mut added = 0usize;
        for raw_id in sampled_ids {
            if self.n_rows >= self.max_total_rows {
                break;
            }
            if let Some(seq_id) = SeqId::new(raw_id)
                && let Some((entry, role)) =
                    view.resolve_cluster_member(plan.cluster_id, &meta, seq_id)
                && self.append_member_row(&ctx, entry, role, &mut scratch)
            {
                added += 1;
            }
        }
        added
    }
}

fn summarize_pooled_column(
    col_idx: usize,
    anchor_aa: Residue,
    flat_msa: &[u8],
    l_cols: usize,
    weights: &[f32],
    total_neff: f32,
    col_masks: &mut [SampledRowBitmask; 21],
) -> ColumnConservationStats {
    let max_entropy_bits = 20.0f32.log2();
    let mut weighted_aa = [0.0f32; 20];
    let mut raw_counts = [0u32; 20];
    let mut m_eff_i = 0.0f32;
    let mut non_gap_count = 0u32;

    for (r, &w_r) in weights.iter().enumerate() {
        let b = flat_msa[r * l_cols + col_idx];
        if b < FLAT_MSA_GAP_BYTE {
            let aa_idx = usize::from(b);
            weighted_aa[aa_idx] += w_r;
            raw_counts[aa_idx] += 1;
            m_eff_i += w_r;
            non_gap_count += 1;

            let word = r >> 6;
            let bit_mask = 1u64 << (r & 63);
            col_masks[aa_idx].0[word] |= bit_mask;
            col_masks[NON_GAP_BITMASK_SLOT].0[word] |= bit_mask;
        }
    }

    let mut aa_frequencies = [0.0f32; 20];
    let mut entropy = if m_eff_i > 0.0 {
        0.0f32
    } else {
        max_entropy_bits
    };
    if m_eff_i > 0.0 {
        let inv_m = 1.0 / m_eff_i;
        for aa in 0..20 {
            if weighted_aa[aa] > 0.0 {
                let p = weighted_aa[aa] * inv_m;
                aa_frequencies[aa] = p;
                entropy -= p * p.log2();
            }
        }
        entropy = entropy.clamp(0.0, max_entropy_bits);
    }

    let col_dms = blosum62_dirichlet_column_delta_e(&aa_frequencies, m_eff_i, anchor_aa);
    let occupancy = (m_eff_i / total_neff).clamp(0.0, 1.0);
    let info_content_bits = if m_eff_i > 0.0 {
        (occupancy * (max_entropy_bits - entropy).max(0.0)).max(0.0)
    } else {
        0.0
    };

    let mut ranked = [LogoResidueCount {
        residue: anchor_aa,
        count: 0,
    }; 4];
    for (aa_idx, &cnt) in raw_counts.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        let res = Residue::ALL[aa_idx];
        for slot in 0..4 {
            if cnt > ranked[slot].count {
                for shift in (slot + 1..4).rev() {
                    ranked[shift] = ranked[shift - 1];
                }
                ranked[slot] = LogoResidueCount {
                    residue: res,
                    count: cnt,
                };
                break;
            }
        }
    }

    let smoothed_entropy_bits =
        compute_dirichlet_smoothed_entropy_bits_from_freqs(&aa_frequencies, non_gap_count);
    let dominant_residue =
        dominant_canonical_residue_from_freqs(&aa_frequencies).unwrap_or(ranked[0].residue);
    let col_pos = CentroidCol0::try_from_usize(col_idx).unwrap_or(CentroidCol0::ZERO);
    ColumnConservationStats {
        col_idx: col_pos,
        dominant_residue,
        non_gap_count,
        occupancy,
        shannon_entropy_bits: entropy,
        smoothed_entropy_bits,
        info_content_bits,
        top_residues: ranked,
        aa_frequencies,
        dms_delta_e: col_dms,
    }
}

struct PooledFinalizeSpec<'a> {
    cluster_id: ClusterId,
    anchor_residues: &'a [Residue],
    flat_msa: &'a [u8],
    col_ins_counts: Vec<ColumnInsertionCounts>,
    n_rows: usize,
    weights: &'a [f32],
    max_active_cols: usize,
    top_k: usize,
    apc_init: pvault_core::epistasis::ApcMiInitMode,
    potts_column_scope: pvault_core::epistasis::PottsColumnScope,
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Pooled MSA row count <= 1024 and column length <= 4096 fit cleanly in f32/u16/u32"
)]
fn finalize_pooled_profile_and_table(
    spec: PooledFinalizeSpec<'_>,
) -> (CladeConservationProfile, HoistedClusterEpistasisTable) {
    let l_cols = spec.anchor_residues.len();
    let active_weights = &spec.weights[..spec.n_rows];
    let total_neff: f32 = active_weights.iter().copied().sum::<f32>().max(1.0);

    let mut columns = Vec::with_capacity(l_cols);
    let mut dms_delta_e = Vec::with_capacity(l_cols);
    let mut ultraconserved_flags = Vec::with_capacity(l_cols);
    let mut dominant_residues = Vec::with_capacity(l_cols);
    let mut col_residue_masks = vec![[SampledRowBitmask::default(); 21]; l_cols];

    for (col_idx, (&anchor_aa, col_masks)) in spec
        .anchor_residues
        .iter()
        .zip(col_residue_masks.iter_mut())
        .enumerate()
    {
        let col_stat = summarize_pooled_column(
            col_idx,
            anchor_aa,
            spec.flat_msa,
            l_cols,
            active_weights,
            total_neff,
            col_masks,
        );
        ultraconserved_flags.push(col_stat.is_ultraconserved());
        dominant_residues.push(col_stat.dominant_residue);
        dms_delta_e.push(col_stat.dms_delta_e);
        columns.push(col_stat);
    }

    let neff_per_sqrt_len = total_neff / (l_cols.max(1) as f32).sqrt();
    let clade_profile = CladeConservationProfile {
        cluster_id: spec.cluster_id,
        matched_seq_count: spec.n_rows as u32,
        total_cluster_seqs: spec.n_rows as u32,
        neff: total_neff,
        neff_per_sqrt_len,
        foldability_tier: FoldabilityTier::from_neff(total_neff),
        centroid_residues: spec.anchor_residues.to_vec(),
        columns,
    };

    let epistasis_report: ColumnEpistasisReport = compute_epistasis_report_from_bitmasks(
        spec.cluster_id,
        &clade_profile,
        &col_residue_masks,
        spec.n_rows,
        spec.max_active_cols,
        spec.top_k,
    );
    let hoisted = HoistedClusterEpistasisTable::from_input(
        pvault_core::epistasis::HoistedEpistasisBuildInput {
            centroid_residues: spec.anchor_residues.to_vec(),
            sampled_rows: spec.n_rows as u16,
            effective_neff: total_neff,
            col_residue_masks,
            dms_delta_e,
            ultraconserved_flags,
            dominant_residues,
            epistasis_report,
            apc_init: spec.apc_init,
        },
    )
    .with_column_insertion_counts(spec.col_ins_counts)
    .with_gemme_from_flat_msa(spec.flat_msa, spec.n_rows);
    let hoisted = if total_neff >= pvault_core::epistasis::MIN_EPISTASIS_PAIRWISE_NEFF {
        hoisted.with_potts_from_flat_msa(
            spec.flat_msa,
            spec.n_rows,
            spec.top_k,
            pvault_core::epistasis::PottsSolverConfig {
                column_scope: spec.potts_column_scope,
                ..pvault_core::epistasis::PottsSolverConfig::default()
            },
        )
    } else {
        hoisted
    };

    (clade_profile, hoisted)
}

fn materialize_pooled_msa<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    plans: &[PooledClusterPlan],
    quota_policy: ClusterQuotaPolicy,
    filtered_seqs: Option<&RoaringBitmap>,
) -> (FlatMsaBuilder, usize) {
    let mut builder =
        FlatMsaBuilder::new(anchor_residues.len(), quota_policy, reader.entity_kind());
    builder.push_anchor_row(anchor_residues);
    let mut pooled_cluster_count = 0usize;
    let mut remaining_weight: usize = plans
        .iter()
        .map(|p| p.ortholog_tier.waterfill_weight())
        .sum();
    for plan in plans {
        if builder.n_rows >= builder.max_total_rows {
            break;
        }
        if builder.append_cluster_rows(reader, plan, filtered_seqs, remaining_weight) > 0 {
            pooled_cluster_count += 1;
        }
        remaining_weight = remaining_weight.saturating_sub(plan.ortholog_tier.waterfill_weight());
    }
    (builder, pooled_cluster_count)
}

/// Builds a direct zero-`.a3m` multi-cluster match-column pooled [`CladeConservationProfile`]
/// and [`HoistedClusterEpistasisTable`] anchored on `anchor_residues` (`INV-AUDIT-NO-A3M-1`).
///
/// Executes Pass-1 `SinglePassFast` search with `%id`-stratified diversity thinning (`256 × 4`
/// breadth, `4 MiB` budget) and conditionally triggers Pass-2 `QueryPssmProfile` expansion
/// strictly when Pass-1 pooled `Neff < 150.0` (preserving `PoolingParalogFilter` and tenant
/// isolation). Returns `Ok(None)` when `anchor_residues` is empty, exceeds
/// [`POOLED_EPISTASIS_MAX_QUERY_LEN`] (`4,096`), or matches zero homologous clusters in `reader`.
pub fn build_pooled_epistasis_table<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor_residues: &[Residue],
    params: &PooledEpistasisParams<'_>,
) -> anyhow::Result<Option<PooledEpistasisResult>> {
    let l_cols = anchor_residues.len();
    if l_cols == 0 || l_cols > POOLED_EPISTASIS_MAX_QUERY_LEN {
        return Ok(None);
    }

    let (mut plans, mut seen_cids, pass1_hits) =
        collect_pass1_pooled_plans(reader, anchor_residues, params);
    let quota_policy = ClusterQuotaPolicy::from_params(params.max_seqs_per_cluster);

    let (mut builder, mut pooled_cluster_count) = if plans.is_empty() {
        (
            FlatMsaBuilder::new(l_cols, quota_policy, reader.entity_kind()),
            0usize,
        )
    } else {
        materialize_pooled_msa(
            reader,
            anchor_residues,
            &plans,
            quota_policy,
            params.filtered_seqs,
        )
    };

    let mut weights = if builder.n_rows > 0 && pooled_cluster_count > 0 {
        compute_ekeberg_sequence_weights(&builder.flat_msa, builder.n_rows, l_cols)
    } else {
        Vec::new()
    };
    let pass1_neff: f32 = weights.iter().copied().sum();

    let _pass_outcome = if pass1_neff < POOLED_EPISTASIS_PSSM_SECOND_PASS_NEFF_FLOOR {
        let added_clusters = expand_plans_with_pssm_pass2(
            reader,
            anchor_residues,
            params,
            &pass1_hits,
            &mut seen_cids,
            &mut plans,
        );
        if added_clusters > 0 {
            let (b2, c2) = materialize_pooled_msa(
                reader,
                anchor_residues,
                &plans,
                quota_policy,
                params.filtered_seqs,
            );
            builder = b2;
            pooled_cluster_count = c2;
            weights = if builder.n_rows > 0 && pooled_cluster_count > 0 {
                compute_ekeberg_sequence_weights(&builder.flat_msa, builder.n_rows, l_cols)
            } else {
                Vec::new()
            };
            let pass2_neff: f32 = weights.iter().copied().sum();
            PoolingPassOutcome::ExpandedWithPssmPass2 {
                pass1_neff,
                pass2_neff,
                added_clusters,
            }
        } else {
            PoolingPassOutcome::SufficientAfterPass1 { pass1_neff }
        }
    } else {
        PoolingPassOutcome::SufficientAfterPass1 { pass1_neff }
    };

    if builder.n_rows == 0 || pooled_cluster_count == 0 || plans.is_empty() {
        return Ok(None);
    }

    let report_cid = params.primary_cluster_id.unwrap_or(plans[0].cluster_id);
    let n_rows = builder.n_rows;
    let (clade_profile, hoisted) = finalize_pooled_profile_and_table(PooledFinalizeSpec {
        cluster_id: report_cid,
        anchor_residues,
        flat_msa: &builder.flat_msa,
        col_ins_counts: builder.col_ins_counts,
        n_rows,
        weights: &weights,
        max_active_cols: params.max_active_cols,
        top_k: params.top_k,
        apc_init: params.apc_init,
        potts_column_scope: params.potts_column_scope,
    });

    Ok(Some(PooledEpistasisResult {
        clade_profile,
        hoisted,
        pooled_cluster_count,
        pooled_raw_seqs: n_rows,
    }))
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

    fn residues_from_str(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    #[test]
    fn test_ekeberg_sequence_weights_symmetry_duplicate_invariance_and_disjoint_gaps() {
        // 3 identical copies of seq A (20 cols) + 1 diverged seq B (50% id) + 1 disjoint-gap seq C
        let l = 20usize;
        let seq_a = [0u8; 20];
        let mut seq_b = [0u8; 20];
        for slot in &mut seq_b[10..] {
            *slot = 1;
        }
        // Disjoint partial hits: seq_c has residues on [0..10], seq_d on [10..20] -> union == 20, matches == 0
        let mut seq_c = [FLAT_MSA_GAP_BYTE; 20];
        seq_c[..10].fill(2);
        let mut seq_d = [FLAT_MSA_GAP_BYTE; 20];
        seq_d[10..].fill(3);

        let mut flat = Vec::new();
        flat.extend_from_slice(&seq_a);
        flat.extend_from_slice(&seq_a);
        flat.extend_from_slice(&seq_a);
        flat.extend_from_slice(&seq_b);
        flat.extend_from_slice(&seq_c);
        flat.extend_from_slice(&seq_d);

        let w = compute_ekeberg_sequence_weights(&flat, 6, l);
        assert_eq!(w.len(), 6);
        // 3 identical copies each have m_s = 3 -> weight = 1/3 -> total weight = 1.0 (duplicate-invariant!)
        for &wi in &w[..3] {
            assert!((wi - (1.0 / 3.0)).abs() < 1e-6, "got {wi}");
        }
        assert!((w[0] + w[1] + w[2] - 1.0).abs() < 1e-6);
        assert!((w[3] - 1.0).abs() < 1e-6);
        assert!((w[4] - 1.0).abs() < 1e-6);
        assert!((w[5] - 1.0).abs() < 1e-6);
        assert!((w.iter().sum::<f32>() - 4.0).abs() < 1e-5);

        // Permutation invariance: reverse row order -> identical total weight and reversed per-row weights
        let mut rev_flat = Vec::new();
        for r in (0..6).rev() {
            rev_flat.extend_from_slice(&flat[r * l..(r + 1) * l]);
        }
        let w_rev = compute_ekeberg_sequence_weights(&rev_flat, 6, l);
        for r in 0..6 {
            assert!((w[r] - w_rev[5 - r]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_pooled_epistasis_pools_homologs_respects_tenant_filter_and_4096_cap()
    -> anyhow::Result<()> {
        let base = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        let mut sto =
            format!("# STOCKHOLM 1.0\n#=GF ID PrimaryShallow\n#=GF AC PF80001.1\nP00 {base}\n//\n");
        // Add 6 distinct homologous clusters at ~60-75% identity to `base`, each with 4 members
        let alts = *b"VLIMFY";
        for (c_idx, &alt) in alts.iter().enumerate() {
            let _ = writeln!(
                sto,
                "# STOCKHOLM 1.0\n#=GF ID HomologCluster{c_idx}\n#=GF AC PF8000{}.1",
                c_idx + 2
            );
            for m in 0..4usize {
                let mut seq = base.as_bytes().to_vec();
                let slen = seq.len();
                for pos in (0..slen).step_by(4) {
                    seq[(pos + c_idx) % slen] = alt;
                }
                if m > 0 {
                    seq[(m * 3) % slen] = b'A';
                }
                let s = std::str::from_utf8(&seq)?;
                let _ = writeln!(sto, "H{c_idx}_{m} {s}");
            }
            sto.push_str("//\n");
        }

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("pooled_epistasis.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let anchor = residues_from_str(base);
        let primary_cid = reader.resolve_cluster(
            pvault_storage::reader::ClusterSelector::ByFamily("PF80001.1"),
        )?;
        let primary_first_sid = reader
            .cluster_meta(primary_cid)
            .expect("primary cluster meta")
            .first_seq_id;

        // 1. Unfiltered pooling should pool > 1 cluster and boost Neff above singleton 1.0
        let res = build_pooled_epistasis_table(
            &reader,
            &anchor,
            &PooledEpistasisParams {
                primary_cluster_id: Some(primary_cid),
                ..PooledEpistasisParams::default()
            },
        )?
        .expect("pooled result");
        assert!(
            res.pooled_cluster_count >= 2,
            "expected >= 2 pooled clusters, got {}",
            res.pooled_cluster_count
        );
        assert!(
            res.clade_profile.neff > 2.0,
            "expected pooled Neff > 2.0, got {}",
            res.clade_profile.neff
        );
        assert_eq!(
            res.hoisted.effective_neff.to_bits(),
            res.clade_profile.neff.to_bits()
        );

        // 2. Tenant isolation: restricting candidate_seqs strictly to primary cluster's SeqId must NOT decode other clusters
        let mut tenant_bm = RoaringBitmap::new();
        tenant_bm.insert(primary_first_sid);
        let res_tenant = build_pooled_epistasis_table(
            &reader,
            &anchor,
            &PooledEpistasisParams {
                primary_cluster_id: Some(primary_cid),
                filtered_seqs: Some(&tenant_bm),
                ..PooledEpistasisParams::default()
            },
        )?
        .expect("tenant pooled result");
        assert_eq!(res_tenant.pooled_cluster_count, 1);
        assert!(
            res_tenant.clade_profile.neff <= 1.01,
            "expected singleton tenant Neff <= 1.01, got {}",
            res_tenant.clade_profile.neff
        );

        // 3. Oversized anchor (> 4,096 aa) must abstain cleanly with Ok(None)
        let huge = vec![Residue::A; POOLED_EPISTASIS_MAX_QUERY_LEN + 1];
        assert!(
            build_pooled_epistasis_table(&reader, &huge, &PooledEpistasisParams::default())?
                .is_none()
        );

        Ok(())
    }

    #[test]
    fn test_pooled_epistasis_rejects_low_complexity_repeats_and_admits_single_domain_homolog()
    -> anyhow::Result<()> {
        // 448-aa multi-domain SPG1-like query: 196-aa poly-Ala low-complexity flank + 56-aa GB1 domain + 196-aa flank.
        let flank: String = "A".repeat(196);
        let gb1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE";
        let full_query = format!("{flank}{gb1}{flank}");
        assert_eq!((flank.len(), gb1.len(), full_query.len()), (196, 56, 448));

        // Low-complexity 75%-Ala/25%-Asp decoy: +2.5/col under Disabled (spurious hit), -0.5/col under LocalSlidingWindow20 (rejected).
        let repeat_decoy: String = "AAAD".repeat(70);
        let mut gb1_h1 = gb1.as_bytes().to_vec();
        gb1_h1[5] = b'V';
        gb1_h1[20] = b'I';
        gb1_h1[40] = b'F';
        let mut gb1_h2 = gb1.as_bytes().to_vec();
        gb1_h2[6] = b'V';
        gb1_h2[21] = b'L';
        gb1_h2[41] = b'Y';

        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID Spg1Primary\n#=GF AC PF90001.1\n\
             SPG1_STRSG {full_query}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID LowCompDecoy\n#=GF AC PF90002.1\n\
             DECOY_0 {repeat_decoy}\nDECOY_1 {repeat_decoy}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID Gb1Domain\n#=GF AC PF90003.1\n\
             GB1_0 {gb1}\nGB1_1 {}\nGB1_2 {}\n//\n",
            std::str::from_utf8(&gb1_h1)?,
            std::str::from_utf8(&gb1_h2)?
        );

        let mut writer = VaultWriter::new(TopologyMode::Monolithic)
            .with_entity_kind(VaultEntityKind::FullLengthProtein);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("spg1_domain_pooling.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let anchor = residues_from_str(&full_query);
        let by_fam =
            |ac| reader.resolve_cluster(pvault_storage::reader::ClusterSelector::ByFamily(ac));
        let (primary_cid, decoy_cid, gb1_cid) = (
            by_fam("PF90001.1")?,
            by_fam("PF90002.1")?,
            by_fam("PF90003.1")?,
        );

        // Control check: legacy CompositionBiasMode::Disabled produces a spurious hit on the low-complexity decoy.
        let disabled_hits = reader.search_homologous_clusters_with_params(
            &anchor,
            &HomologSearchParams {
                min_pct_id: POOLED_EPISTASIS_MIN_CENTROID_PCT_ID,
                min_cov: 0,
                max_e_value: EValueThreshold::new(1e-2),
                comp_bias: CompositionBiasMode::Disabled,
                pass_mode: HomologSearchPassMode::TwoPassAdaptive,
                ..HomologSearchParams::default()
            },
        );
        assert!(disabled_hits.iter().any(|h| h.cluster_id == decoy_cid));

        let params = PooledEpistasisParams {
            primary_cluster_id: Some(primary_cid),
            ..PooledEpistasisParams::default()
        };
        let planned_cids: Vec<ClusterId> = collect_pooled_cluster_plans(&reader, &anchor, &params)
            .into_iter()
            .map(|p| p.cluster_id)
            .collect();
        assert!(!planned_cids.contains(&decoy_cid));
        assert!(planned_cids.contains(&gb1_cid));

        let res =
            build_pooled_epistasis_table(&reader, &anchor, &params)?.expect("pooled SPG1 result");
        assert_eq!(res.pooled_cluster_count, 2);
        assert!(res.clade_profile.columns[196].non_gap_count >= 4);
        assert_eq!(res.clade_profile.columns[0].non_gap_count, 2);
        Ok(())
    }

    fn make_test_pooling_hit(cov_q: u8, cov_t: u8, e_val: f64) -> TransitiveClusterHit {
        TransitiveClusterHit {
            cluster_id: ClusterId::new(0).unwrap(),
            centroid_seq_id: SeqId::new(0).unwrap(),
            alignment_score: 100,
            bit_score: 40.0,
            e_value: e_val,
            pct_id_to_query: 12,
            pct_id_aligned: 90,
            core_pct_id: 90,
            cov_query: cov_q,
            cov_target: cov_t,
            query_span: pvault_core::types::ConstructSpan1::from_raw_1based(1, 56).unwrap(),
            centroid_span: pvault_core::types::CentroidColSpan1::from_raw_1based(1, 56).unwrap(),
            centroid_len: 56,
            member_count: 3,
            aln_len: 56,
            matches_1d: 50,
            mismatches_1d: 6,
            gap_opens: 0,
            cigar: String::new(),
            query_to_centroid: SequenceDelta {
                start_pos: 0,
                ops: Vec::new(),
            },
        }
    }

    #[test]
    fn test_pooling_coverage_policy_enforces_cov_mode1_evalue_and_nan_fail_closed() {
        assert!(hit_passes_pooling_coverage(
            &make_test_pooling_hit(12, 100, 1e-10),
            VaultEntityKind::FullLengthProtein,
            448
        ));
        assert!(!hit_passes_pooling_coverage(
            &make_test_pooling_hit(12, 100, 5e-3),
            VaultEntityKind::FullLengthProtein,
            448
        ));
        assert!(!hit_passes_pooling_coverage(
            &make_test_pooling_hit(12, 100, f64::NAN),
            VaultEntityKind::FullLengthProtein,
            448
        ));
        assert!(!hit_passes_pooling_coverage(
            &make_test_pooling_hit(12, 49, 1e-10),
            VaultEntityKind::FullLengthProtein,
            448
        ));

        // Unified E <= 1e-3 gate on cov_query >= 50% (closes 1e-3..1e-2 noise leak)
        assert!(hit_passes_pooling_coverage(
            &make_test_pooling_hit(80, 80, 1e-4),
            VaultEntityKind::FullLengthProtein,
            448
        ));
        assert!(!hit_passes_pooling_coverage(
            &make_test_pooling_hit(80, 80, 5e-3),
            VaultEntityKind::FullLengthProtein,
            448
        ));
    }

    #[test]
    fn test_pooling_paralog_filter_bits_per_col_and_reciprocal_coverage() {
        // Fail-closed on aln_len == 0, non-finite/non-positive bit_score, low bits/col paralog,
        // and chimeric multi-domain low reciprocal target coverage (unless high-confidence >= 0.50 bits/col)
        let mut zero_aln = make_test_pooling_hit(80, 80, 1e-10);
        zero_aln.aln_len = 0;
        assert!(!hit_passes_pooling_coverage(
            &zero_aln,
            VaultEntityKind::FullLengthProtein,
            448
        ));

        let mut nan_bits = make_test_pooling_hit(80, 80, 1e-10);
        nan_bits.bit_score = f32::NAN;
        assert!(!hit_passes_pooling_coverage(
            &nan_bits,
            VaultEntityKind::FullLengthProtein,
            448
        ));

        let mut distant_paralog = make_test_pooling_hit(80, 80, 1e-6);
        distant_paralog.bit_score = 12.0; // 12 / 56 = 0.214 < 0.25 bidir bits/col
        assert!(!hit_passes_pooling_coverage(
            &distant_paralog,
            VaultEntityKind::FullLengthProtein,
            448
        ));

        let mut remote_ortholog = make_test_pooling_hit(80, 80, 1e-6);
        remote_ortholog.bit_score = 15.0; // 15 / 56 = 0.268 >= 0.25 bidir bits/col
        assert!(hit_passes_pooling_coverage(
            &remote_ortholog,
            VaultEntityKind::FullLengthProtein,
            448
        ));

        let mut asym_repeat = make_test_pooling_hit(15, 80, 1e-5);
        asym_repeat.bit_score = 16.0; // 16 / 56 = 0.286 < 0.35 asymmetric bits/col
        assert!(!hit_passes_pooling_coverage(
            &asym_repeat,
            VaultEntityKind::FullLengthProtein,
            448
        ));

        let mut chimeric_paralog = make_test_pooling_hit(80, 10, 1e-8);
        chimeric_paralog.bit_score = 22.0; // 22 / 56 = 0.393 < 0.50, cov_target 10% < 15%
        assert!(!hit_passes_pooling_coverage(
            &chimeric_paralog,
            VaultEntityKind::FullLengthProtein,
            448
        ));

        let mut high_conf_fusion = make_test_pooling_hit(80, 10, 1e-20);
        high_conf_fusion.bit_score = 34.0; // 34 / 56 = 0.607 >= 0.50 bits/col
        assert!(hit_passes_pooling_coverage(
            &high_conf_fusion,
            VaultEntityKind::FullLengthProtein,
            448
        ));
    }

    #[test]
    fn test_pooled_epistasis_scaling_constants_trap_a_insertions_and_trap_b_smoothed_entropy()
    -> anyhow::Result<()> {
        assert_eq!(POOLED_EPISTASIS_MAX_CLUSTERS, 256);
        assert_eq!(POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER, 4);
        assert_eq!(POOLED_EPISTASIS_MATRIX_BUDGET_BYTES, 4 * 1024 * 1024);
        assert!((POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD - 100.0).abs() < 1e-6);

        // Long protein L = 1,500 must preserve full 1,024-row cap under the 4 MiB budget.
        let long_builder = FlatMsaBuilder::new(
            1_500,
            ClusterQuotaPolicy::from_params(POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER),
            VaultEntityKind::FullLengthProtein,
        );
        assert_eq!(long_builder.max_total_rows, MAX_EPISTASIS_SAMPLED_ROWS);

        // Build a 2-cluster vault where Cluster 1 members carry an internal 3-aa insertion after
        // anchor column 19 (Trap A) while column 0 is invariant 'A' (Trap B smoothed entropy > 0).
        let base = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID PrimaryIns\n#=GF AC PF81001.1\n\
             P00 {base}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID LoopInsCluster\n#=GF AC PF81002.1\n\
             H00 ACDEFGHIKLMNPQRSTVWY---ACDEFGHIKLMNPQRSTVWY\n\
             H01 ACDEFGHIKLMNPQRSTVWYGGGACDEFGHIKLMNPQRSTVWY\n\
             H02 ACDEFGHIKLMNPQRSTVWYSSSACDEFGHIKLMNPQRSTVWY\n\
             H03 ACDEFGHIKLMNPQRSTVWYTTTACDEFGHIKLMNPQRSTVWY\n//\n"
        );
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("pooled_traps.pvault");
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let anchor = residues_from_str(base);
        let primary_cid = reader.resolve_cluster(
            pvault_storage::reader::ClusterSelector::ByFamily("PF81001.1"),
        )?;
        let res = build_pooled_epistasis_table(
            &reader,
            &anchor,
            &PooledEpistasisParams {
                primary_cluster_id: Some(primary_cid),
                ..PooledEpistasisParams::default()
            },
        )?
        .expect("pooled traps result");

        // Trap A: empirical column_insertion_counts must be non-empty at junction col 19!
        let ins_counts = res.hoisted.column_insertion_counts();
        assert!(
            !ins_counts.is_empty(),
            "pooled table must attach real empirical col_ins_counts (Trap A)"
        );
        assert!(
            ins_counts[19].ins_open_rows >= 3,
            "expected >= 3 internal insertion rows at col 19, got {:?}",
            ins_counts[19]
        );
        assert!(
            ins_counts[19].ins_total_residues >= 9,
            "expected >= 9 inserted residues at col 19, got {:?}",
            ins_counts[19]
        );
        // Insertion-tolerant loop column 19 must incur strictly less insertion-open penalty than core col 5!
        let prof = res.hoisted.column_indel_profiles();
        assert!(
            prof[19].ins_open_bits > prof[5].ins_open_bits,
            "loop col 19 ({}) must be strictly more insertion-tolerant than core col 5 ({})",
            prof[19].ins_open_bits,
            prof[5].ins_open_bits
        );

        // Trap B: invariant col 0 must have shannon_entropy == 0.0 yet Dirichlet smoothed_entropy > 0.0!
        let col0 = &res.clade_profile.columns[0];
        assert_eq!(col0.shannon_entropy_bits, 0.0);
        assert!(
            col0.smoothed_entropy_bits > 0.05 && col0.smoothed_entropy_bits < 0.5,
            "Trap B: expected alpha=0.10 Dirichlet smoothed_entropy_bits in (0.05, 0.5), got {}",
            col0.smoothed_entropy_bits
        );
        Ok(())
    }
}
