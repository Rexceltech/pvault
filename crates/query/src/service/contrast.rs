//! Two-Group Contrastive Specificity-Determining Position (`SDP`) Discovery & 3D Active-Site
//! Proximity Engine (`pvault_query::service::contrast`, Wave 2, `INV-CONTRAST-SDP-BOUNDED-5`).
//!
//! Computes:
//! - Taxonomy-DFS + soft-termini + `%id`-decile stratified sampling per clade (`INV-STRAT-TAX-DFS-1`,
//!   capped at `MAX_STRATIFY_METADATA_CANDIDATES = 65_536` pre-stratify candidates and `<= 512`
//!   decoded sequences per group).
//! - Within-group Ekeberg et al. (2013) 80%-ID reweighting & clone-inflation-invariant occupancy.
//! - Lin (1991) base-2 Jensen–Shannon divergence (`jsd_bits` in `[0.0, 1.0]`) & balanced-prior
//!   Mutual Information (`mi_bits == jsd_bits` identically under 50/50 clade prior).
//! - Wilks (1938) / Sokal & Rohlf (1995) log-likelihood ratio G-test `p_value` strictly on
//!   $N_{\text{eff}}$-calibrated effective counts + Benjamini–Hochberg (1995) step-up FDR `q_value`.
//! - Optional Moran (1950) / Cliff & Ord (1981) 3D spatial autocorrelation over binary symmetric
//!   $C_\beta$ (Gly $C_\alpha$) $\le 8.0\text{ \AA}$ contacts and `PV3DCOF2` active-site proximity,
//!   with explicit `SKIPPED` abstention whenever 3D or cofactor modalities are absent
//!   (`INV-SCI-EXTERNAL-ORACLE-1`).

use crate::colabfold::{ClonePruneCeiling, ColabFoldFilterMode};
use crate::dsl::TaxonCountDto;
use crate::reader::conservation::compute_ekeberg_weights_and_neff;
use crate::reader::search::{HomologSearchParams, TransitiveClusterHit, VaultSearchExt};
use crate::reader::stratify::{
    MAX_STRATIFY_METADATA_CANDIDATES, StratifyCandidate, StratifyConfig,
    build_cluster_stratify_candidates, collect_bounded_bitmap_ids, select_tax_stratified_indices,
    stratify_cluster_member_ids,
};
use crate::reader::{
    ClusterSelector, ColumnOccupancyThreshold, MsaHeaderFormat, MsaSubsamplingMode,
};
use crate::service::VaultService;
use crate::service::cross_cluster::{
    CrossClusterProjectSpec, CrossClusterQueryContext, MAX_CROSS_CLUSTER_INSPECT_A3M_BYTES,
    parse_a3m_row_to_query_columns, project_cross_cluster_a3m_slab_with_mode,
};
use crate::service::cross_cluster_3di::{
    CrossClusterAnchor3d, CrossClusterUnionAnchorSpec, format_abstention_summary_clause,
    reconcile_clusters_with_3di_gate, resolve_union_anchor_frame,
};
use crate::service::dto::{
    CrossClusterAbstentionSummaryDto, CrossClusterAnchorOrigin, CrossClusterClusterAlignmentDto,
};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_codec::delta_codec::{
    CENTROID_GAP_BYTE, DeltaDecodeContext, decode_record_to_centroid_columns_with_lut_into,
};
use pvault_core::types::{
    CentroidCol, CentroidCol0, ClusterId, ClusterMemberRole, CofactorCode, FrameProjection,
    ModelAtom, NeffBasisKind, P3dChainId, Residue, SeqHash64, SeqId, TaxId,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::metadata::SeqTaxRankCache;
use pvault_storage::p3d::CrossTableJoinKey;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::num::NonZeroU32;

/// Default inline top-$K$ ranked SDP columns returned by contrastive SDP endpoints (`20`).
pub const DEFAULT_CONTRAST_TOP_K: usize = 20;

/// Hard upper bound on inline `top_k` SDP rows (`256`).
pub const MAX_CONTRAST_TOP_K: usize = 256;

/// Default per-group stratified sequence cap (`512` rows per group).
pub const DEFAULT_CONTRAST_MAX_GROUP_ROWS: usize = 512;

/// Hard upper bound on per-group decoded sequences (`1,024` rows per group).
pub const MAX_CONTRAST_GROUP_ROWS: usize = 1_024;

/// Squared 3D $C_\beta$ (Gly $C_\alpha$) contact radius (`8.0 Å` -> `64.0 Å²`) for Moran's $I$.
const MORAN_CONTACT_RADIUS_SQ: f64 = 64.0;

/// Closed 1-byte alignment coordinate-frame discriminator for contrastive SDP analysis
/// (`size_of::<Option<ContrastAlignmentFrame>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ContrastAlignmentFrame {
    /// Two clades within a single `.pvault` cluster evaluated in 1-based centroid column space.
    #[default]
    SingleClusterCentroid = 1,
    /// Two provenance-backed handles evaluated in 1-based originating query column space.
    CrossClusterQuery = 2,
    /// Two groups anchored onto a unified multi-cluster structural/centroid frame (`E64`).
    CrossClusterUnionAnchor = 3,
}

impl ContrastAlignmentFrame {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleClusterCentroid => "single_cluster_centroid",
            Self::CrossClusterQuery => "cross_cluster_query",
            Self::CrossClusterUnionAnchor => "cross_cluster_union_anchor",
        }
    }
}

/// Closed 1-byte abstention/status discriminator for 3D Moran's $I$ spatial clustering
/// (`INV-SCI-EXTERNAL-ORACLE-1`, `size_of::<Option<Contrast3dSpatialStatus>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Contrast3dSpatialStatus {
    Computed = 1,
    #[default]
    SkippedNoStructure = 2,
    SkippedInsufficientMappedColumns = 3,
    SkippedDegenerateVariance = 4,
}

impl Contrast3dSpatialStatus {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Computed => "computed",
            Self::SkippedNoStructure => "skipped_no_structure",
            Self::SkippedInsufficientMappedColumns => "skipped_insufficient_mapped_columns",
            Self::SkippedDegenerateVariance => "skipped_degenerate_variance",
        }
    }
}

/// Closed 1-byte abstention/status discriminator for `PV3DCOF2` cofactor/active-site proximity
/// (`INV-SCI-EXTERNAL-ORACLE-1`, `size_of::<Option<ContrastCofactorStatus>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ContrastCofactorStatus {
    Computed = 1,
    #[default]
    SkippedNoStructure = 2,
    SkippedNoCofactorContacts = 3,
}

impl ContrastCofactorStatus {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Computed => "computed",
            Self::SkippedNoStructure => "skipped_no_structure",
            Self::SkippedNoCofactorContacts => "skipped_no_cofactor_contacts",
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<Option<ContrastAlignmentFrame>>() == 1);
    assert!(core::mem::size_of::<Option<Contrast3dSpatialStatus>>() == 1);
    assert!(core::mem::size_of::<Option<ContrastCofactorStatus>>() == 1);
};

/// Cohesive statistical parameters for contrastive SDP analysis.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ContrastCladesParams {
    pub top_k: usize,
    pub min_occupancy: ColumnOccupancyThreshold,
    pub max_group_rows: usize,
}

impl Default for ContrastCladesParams {
    #[inline]
    fn default() -> Self {
        Self {
            top_k: DEFAULT_CONTRAST_TOP_K,
            min_occupancy: ColumnOccupancyThreshold::DEFAULT_0_50,
            max_group_rows: DEFAULT_CONTRAST_MAX_GROUP_ROWS,
        }
    }
}

impl ContrastCladesParams {
    #[inline]
    #[must_use]
    pub fn normalized(self) -> Self {
        Self {
            top_k: self.top_k.clamp(1, MAX_CONTRAST_TOP_K),
            min_occupancy: self.min_occupancy,
            max_group_rows: self.max_group_rows.clamp(2, MAX_CONTRAST_GROUP_ROWS),
        }
    }
}

/// Request specification for single-cluster two-group contrastive SDP discovery.
#[derive(Clone, Debug)]
pub struct SingleClusterContrastRequest<'a> {
    pub selector: ClusterSelector<'a>,
    pub group_a_seqs: &'a RoaringBitmap,
    pub group_b_seqs: &'a RoaringBitmap,
    pub group_a_label: &'a str,
    pub group_b_label: &'a str,
    pub params: ContrastCladesParams,
}

/// Request specification for provenance-backed or union-anchored cross-cluster contrastive SDP discovery.
#[derive(Clone, Debug)]
pub struct CrossClusterContrastRequest<'a> {
    pub query_residues: &'a [Residue],
    pub query_label: &'a str,
    pub matched_clusters: &'a [TransitiveClusterHit],
    pub group_a_seqs: &'a RoaringBitmap,
    pub group_b_seqs: &'a RoaringBitmap,
    pub group_a_label: &'a str,
    pub group_b_label: &'a str,
    pub params: ContrastCladesParams,
    pub anchor_cluster_id: Option<ClusterId>,
    pub anchor_origin: CrossClusterAnchorOrigin,
    pub anchor_3d: Option<CrossClusterAnchor3d<'a>>,
}

/// Request specification for symmetric union-anchored multi-cluster contrastive SDP discovery (`E64`).
#[derive(Clone, Debug)]
pub struct UnionClusterContrastRequest<'a> {
    pub group_a_seqs: &'a RoaringBitmap,
    pub group_b_seqs: &'a RoaringBitmap,
    pub group_a_label: &'a str,
    pub group_b_label: &'a str,
    pub explicit_anchor: Option<ClusterId>,
    pub params: ContrastCladesParams,
}

/// Summary statistics for one contrasted clade/group.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ContrastGroupSummaryDto {
    pub label: String,
    pub raw_count: u32,
    pub stratified_count: u32,
    pub neff: f32,
    pub neff_basis: NeffBasisKind,
    pub top_taxa: Vec<TaxonCountDto>,
}

/// 3D spatial clustering (Moran 1950; Cliff & Ord 1981) and `PV3DCOF2` active-site summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ContrastSpatial3dSummaryDto {
    pub status: Contrast3dSpatialStatus,
    pub cofactor_status: ContrastCofactorStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structure_accession: Option<String>,
    pub mapped_column_count: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morans_i_8a: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morans_expected_i: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morans_z_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_cofactors: Vec<String>,
    pub cofactor_contact_count: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Per-column contrastive specificity-determining position (`SDP`) metrics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ContrastiveSdpColumnDto {
    pub col_1based: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_residue: Option<Residue>,
    pub jsd_bits: f32,
    pub mi_bits: f32,
    pub g_statistic: f32,
    pub p_value: f64,
    pub q_value: f64,
    pub dominant_a: Residue,
    pub freq_a: f32,
    pub dominant_b: Residue,
    pub freq_b: f32,
    pub occupancy_a: f32,
    pub occupancy_b: f32,
    pub neff_a_col: f32,
    pub neff_b_col: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest_cofactor_dist_a: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest_cofactor_code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest_cofactor_contact_col: Option<u16>,
}

/// Canonical 4-surface JSON response for contrastive SDP discovery (`POST /api/v1/cluster/{id}/contrast`,
/// CLI `pvault contrast`, MCP `pvault_inspect_cluster(contrast_with=...)`, Python SDK `contrast_clades`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CladeContrastReportDto {
    pub alignment_frame: ContrastAlignmentFrame,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_accession: Option<String>,
    pub reference_len: u16,
    pub min_occupancy: f32,
    pub overlap_seq_count: u32,
    pub tested_column_count: u16,
    pub significant_fdr_05_count: u16,
    pub group_a: ContrastGroupSummaryDto,
    pub group_b: ContrastGroupSummaryDto,
    pub spatial_3d: ContrastSpatial3dSummaryDto,
    pub top_sdps: Vec<ContrastiveSdpColumnDto>,
    pub total_ranked_sdps: u16,
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_cluster_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_origin: Option<CrossClusterAnchorOrigin>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cluster_alignments: Vec<CrossClusterClusterAlignmentDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abstained_clusters: Option<CrossClusterAbstentionSummaryDto>,
}

/// Full outcome returned by `VaultService::contrast_*_with_full_sdps` so MCP can emit a bounded
/// `< 16,384 B` inline summary while spilling the complete ranked SDP table to `artifact_uri`.
#[derive(Clone, Debug)]
pub struct CladeContrastOutcome {
    pub report: CladeContrastReportDto,
    pub all_ranked_sdps: Vec<ContrastiveSdpColumnDto>,
}

/// REST POST request body for `POST /api/v1/cluster/{id}/contrast` and `/api/v1/cluster/union/contrast`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ClusterContrastRequestDto {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub where_a: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub where_b: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_cluster: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_occupancy: Option<f32>,
}

struct GroupWeightedProfile {
    neff: f64,
    col_weights: Vec<[f64; 20]>,
    col_neff: Vec<f64>,
}

struct ResolvedContrast3dContext {
    structure_accession: Option<String>,
    atoms0: Vec<BackboneResidueAtoms>,
    active_residues: Vec<Residue>,
    atom_to_col_1based: Vec<Option<u16>>,
    cofactor_contacts: Vec<RetainedCofactorContact>,
    bound_cofactors: Vec<String>,
}

struct RetainedCofactorContact {
    atom_idx: usize,
    coord: [f64; 3],
    code: String,
    contact_col_1based: Option<u16>,
}

/// Computes Ekeberg (2013) 80%-ID reweighted per-column 20-AA masses and total `Neff`.
fn compute_group_weighted_profile(
    flat_matrix: &[u8],
    n_rows: usize,
    l_cols: usize,
) -> GroupWeightedProfile {
    if n_rows == 0 || l_cols == 0 {
        return GroupWeightedProfile {
            neff: 0.0,
            col_weights: vec![[0.0; 20]; l_cols],
            col_neff: vec![0.0; l_cols],
        };
    }
    let ekeberg = compute_ekeberg_weights_and_neff(flat_matrix, n_rows, l_cols);
    let mut neff = 0.0_f64;
    let mut col_weights = vec![[0.0_f64; 20]; l_cols];
    let mut col_neff = vec![0.0_f64; l_cols];

    for (r, &w_f32) in ekeberg.weights.iter().enumerate().take(n_rows) {
        let w = f64::from(w_f32);
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        neff += w;
        let row = &flat_matrix[r * l_cols..(r + 1) * l_cols];
        for (c, &aa) in row.iter().enumerate() {
            if aa < 20 {
                let idx = usize::from(aa);
                col_weights[c][idx] += w;
                col_neff[c] += w;
            }
        }
    }

    GroupWeightedProfile {
        neff,
        col_weights,
        col_neff,
    }
}

#[inline]
fn shannon_entropy_bits_20(probs: &[f64; 20]) -> f64 {
    let mut h = 0.0_f64;
    for &p in probs {
        if p > 0.0 {
            h -= p * p.log2();
        }
    }
    h
}

/// Lin (1991) base-2 Jensen–Shannon divergence (`JSD_2 in [0.0, 1.0]`). Under a balanced 50/50
/// clade prior `P(Y=A) = P(Y=B) = 0.5`, binary Mutual Information `I_2(X; Y)` equals
/// `JSD_2(P_A || P_B)` identically (Lin 1991 Theorem 1).
#[inline]
fn compute_jsd_and_balanced_mi_bits(p_a: &[f64; 20], p_b: &[f64; 20]) -> (f64, f64) {
    let mut m = [0.0_f64; 20];
    for a in 0..20 {
        m[a] = f64::midpoint(p_a[a], p_b[a]);
    }
    let jsd = (shannon_entropy_bits_20(&m)
        - 0.5 * shannon_entropy_bits_20(p_a)
        - 0.5 * shannon_entropy_bits_20(p_b))
    .clamp(0.0, 1.0);
    (jsd, jsd)
}

/// Exact Lanczos approximation to $\ln\Gamma(z)$ for $z > 0$ (`g = 7`, accurate to `< 1e-13`).
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        #[expect(clippy::cast_precision_loss, reason = "i <= 8 is exact in f64")]
        let denom = z + (i as f64);
        x += c / denom;
    }
    let t = z + 7.5;
    0.5 * (2.0 * core::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Regularized upper incomplete gamma function $Q(a, x) = \Gamma(a, x) / \Gamma(a)$ in `f64`
/// for $a > 0, x \ge 0$ (series expansion for $x < a + 1$, modified Lentz continued fraction
/// for $x \ge a + 1$).
fn regularized_gamma_q(shape_a: f64, arg_x: f64) -> f64 {
    if !shape_a.is_finite() || !arg_x.is_finite() || shape_a <= 0.0 || arg_x <= 0.0 {
        return 1.0;
    }
    let log_gamma_a = ln_gamma(shape_a);
    let log_prefactor = -arg_x + shape_a * arg_x.ln() - log_gamma_a;

    if arg_x < shape_a + 1.0 {
        // Compute P(shape_a, arg_x) via series and return 1 - P.
        let mut ap = shape_a;
        let mut term = 1.0 / shape_a;
        let mut sum = term;
        for _ in 0..400 {
            ap += 1.0;
            term *= arg_x / ap;
            sum += term;
            if term.abs() <= sum.abs() * 1e-14 {
                break;
            }
        }
        let p_val = (sum * log_prefactor.exp()).clamp(0.0, 1.0);
        (1.0 - p_val).clamp(0.0, 1.0)
    } else {
        // Modified Lentz continued fraction for Q(shape_a, arg_x).
        const FP_MIN: f64 = 1e-300;
        let mut cf_b = arg_x + 1.0 - shape_a;
        let mut cf_c = 1.0 / FP_MIN;
        let mut cf_d = 1.0 / cf_b;
        let mut cf_h = cf_d;
        for idx in 1..=400_u32 {
            let idx_f = f64::from(idx);
            let an = -idx_f * (idx_f - shape_a);
            cf_b += 2.0;
            cf_d = an * cf_d + cf_b;
            if cf_d.abs() < FP_MIN {
                cf_d = FP_MIN;
            }
            cf_c = cf_b + an / cf_c;
            if cf_c.abs() < FP_MIN {
                cf_c = FP_MIN;
            }
            cf_d = 1.0 / cf_d;
            let del = cf_d * cf_c;
            cf_h *= del;
            if (del - 1.0).abs() <= 1e-14 {
                break;
            }
        }
        (cf_h * log_prefactor.exp()).clamp(0.0, 1.0)
    }
}

/// Wilks (1938) / Sokal & Rohlf (1995) log-likelihood ratio G-test evaluated strictly on
/// $N_{\text{eff}}$-calibrated effective counts $O_{A,a}, O_{B,a}$, returning `(G, p_value)`.
fn compute_gtest_statistic_and_pvalue(
    o_a: &[f64; 20],
    o_b: &[f64; 20],
    n_a: f64,
    n_b: f64,
) -> (f64, f64) {
    let total = n_a + n_b;
    if !total.is_finite() || n_a <= 0.0 || n_b <= 0.0 || total <= 0.0 {
        return (0.0, 1.0);
    }
    let mut g = 0.0_f64;
    let mut active_states = 0u32;
    for a in 0..20 {
        let ca = o_a[a] + o_b[a];
        if ca <= 0.0 {
            continue;
        }
        active_states += 1;
        let ea = (n_a * ca) / total;
        let eb = (n_b * ca) / total;
        if o_a[a] > 0.0 && ea > 0.0 {
            g += o_a[a] * (o_a[a] / ea).ln();
        }
        if o_b[a] > 0.0 && eb > 0.0 {
            g += o_b[a] * (o_b[a] / eb).ln();
        }
    }
    let g_stat = (2.0 * g).max(0.0);
    let df = active_states.saturating_sub(1);
    if df == 0 || g_stat <= 0.0 {
        return (0.0, 1.0);
    }
    let p_val = regularized_gamma_q(0.5 * f64::from(df), 0.5 * g_stat);
    (g_stat, p_val)
}

/// Applies Benjamini & Hochberg (1995) step-up FDR adjustment in-place across all tested columns,
/// preserving exact monotonicity $0 \le p \le q \le 1$ and column-order permutation invariance.
fn apply_benjamini_hochberg_fdr(cols: &mut [ContrastiveSdpColumnDto]) {
    let m = cols.len();
    if m == 0 {
        return;
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_unstable_by(|&a, &b| {
        cols[a]
            .p_value
            .total_cmp(&cols[b].p_value)
            .then_with(|| cols[a].col_1based.cmp(&cols[b].col_1based))
    });

    #[expect(
        clippy::cast_precision_loss,
        reason = "m <= MAX_SEQ_LEN (65535) fits exactly in f64"
    )]
    let m_f = m as f64;
    let mut running_min = 1.0_f64;
    for rev_rank in (0..m).rev() {
        let idx = order[rev_rank];
        #[expect(
            clippy::cast_precision_loss,
            reason = "rank <= 65535 fits exactly in f64"
        )]
        let rank_f = (rev_rank + 1) as f64;
        let adj = (cols[idx].p_value * m_f / rank_f).clamp(0.0, 1.0);
        running_min = running_min.min(adj);
        cols[idx].q_value = running_min.max(cols[idx].p_value).clamp(0.0, 1.0);
    }
}

/// Representative 3D coordinate for atom `i`: `atom.ca` for Gly or zero-length `cb-ca` fallback,
/// otherwise `atom.cb`. Returns `None` if any coordinate component is non-finite.
#[inline]
fn representative_cb_coord(atom: &BackboneResidueAtoms, residue: Residue) -> Option<[f64; 3]> {
    let ca = [
        f64::from(atom.ca[0]),
        f64::from(atom.ca[1]),
        f64::from(atom.ca[2]),
    ];
    let cb = [
        f64::from(atom.cb[0]),
        f64::from(atom.cb[1]),
        f64::from(atom.cb[2]),
    ];
    if !ca.iter().all(|v| v.is_finite()) || !cb.iter().all(|v| v.is_finite()) {
        return None;
    }
    let dx = cb[0] - ca[0];
    let dy = cb[1] - ca[1];
    let dz = cb[2] - ca[2];
    if residue == Residue::G || (dx * dx + dy * dy + dz * dz) <= 1e-6 {
        Some(ca)
    } else {
        Some(cb)
    }
}

#[inline]
fn dist_sq_3d(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

struct MoransIResult {
    status: Contrast3dSpatialStatus,
    morans_i: Option<f32>,
    expected_i: Option<f32>,
    z_score: Option<f32>,
    detail: Option<String>,
}

/// Moran (1950) spatial autocorrelation + Cliff & Ord (1981) permutation-free analytical
/// randomization expectation & variance over binary symmetric 8.0 Å `C_beta`/`Gly-C_alpha`
/// contacts (`w_ij in {0, 1}`, `w_ii = 0`). Uses unclamped raw `I` for exact algebraic
/// consistency with `E[I]` and `z_I`.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "n <= 65535 is exact in f64; finite summary statistics narrow cleanly to f32"
)]
fn compute_morans_i_8a_binary(points: &[([f64; 3], f64)]) -> MoransIResult {
    let n = points.len();
    if n < 4 {
        return MoransIResult {
            status: Contrast3dSpatialStatus::SkippedInsufficientMappedColumns,
            morans_i: None,
            expected_i: None,
            z_score: None,
            detail: Some(format!(
                "Skipped 3D Moran's I: requires >= 4 mapped evaluated columns (got {n})"
            )),
        };
    }
    let n_f = n as f64;
    let mean = points.iter().map(|&(_, x)| x).sum::<f64>() / n_f;
    let mut dev = Vec::with_capacity(n);
    let mut m2 = 0.0_f64;
    let mut m4 = 0.0_f64;
    for &(_, x) in points {
        let d = x - mean;
        let d2 = d * d;
        dev.push(d);
        m2 += d2;
        m4 += d2 * d2;
    }
    if !m2.is_finite() || m2 <= 1e-12 {
        return MoransIResult {
            status: Contrast3dSpatialStatus::SkippedDegenerateVariance,
            morans_i: None,
            expected_i: None,
            z_score: None,
            detail: Some(
                "Skipped 3D Moran's I: zero JSD variance across mapped columns".to_owned(),
            ),
        };
    }

    let mut degrees = vec![0u32; n];
    let mut cross_sum = 0.0_f64;
    let mut edge_count = 0u64;
    for i in 0..n {
        let ci = points[i].0;
        let di = dev[i];
        for j in (i + 1)..n {
            let d_sq = dist_sq_3d(ci, points[j].0);
            if d_sq > 0.0 && d_sq <= MORAN_CONTACT_RADIUS_SQ {
                degrees[i] += 1;
                degrees[j] += 1;
                cross_sum += 2.0 * di * dev[j];
                edge_count += 1;
            }
        }
    }
    if edge_count == 0 {
        return MoransIResult {
            status: Contrast3dSpatialStatus::SkippedInsufficientMappedColumns,
            morans_i: None,
            expected_i: None,
            z_score: None,
            detail: Some(
                "Skipped 3D Moran's I: zero <= 8.0 A residue pairs among mapped columns".to_owned(),
            ),
        };
    }

    // Binary symmetric weights w_{ij} in {0, 1}: S_0 = 2 * |E|, S_1 = 2 * S_0, S_2 = 4 * sum(k_i^2).
    let s0 = (2 * edge_count) as f64;
    let s1 = 2.0 * s0;
    let s2 = 4.0
        * degrees
            .iter()
            .map(|&k| f64::from(k) * f64::from(k))
            .sum::<f64>();
    let raw_i = (n_f / s0) * (cross_sum / m2);
    let expected_i = -1.0 / (n_f - 1.0);
    let b2 = (n_f * m4) / (m2 * m2);

    let term1 = n_f * ((n_f * n_f - 3.0 * n_f + 3.0) * s1 - n_f * s2 + 3.0 * s0 * s0);
    let term2 = b2 * ((n_f * n_f - n_f) * s1 - 2.0 * n_f * s2 + 6.0 * s0 * s0);
    let denom = (n_f - 1.0) * (n_f - 2.0) * (n_f - 3.0) * s0 * s0;
    let var_r = if denom > 0.0 {
        (term1 - term2) / denom - expected_i * expected_i
    } else {
        0.0
    };

    if !raw_i.is_finite() || !var_r.is_finite() || var_r <= 1e-12 {
        return MoransIResult {
            status: Contrast3dSpatialStatus::SkippedDegenerateVariance,
            morans_i: raw_i.is_finite().then_some(raw_i as f32),
            expected_i: Some(expected_i as f32),
            z_score: None,
            detail: Some(
                "Skipped 3D Moran's I z-score: degenerate randomization variance".to_owned(),
            ),
        };
    }
    let z = (raw_i - expected_i) / var_r.sqrt();
    MoransIResult {
        status: Contrast3dSpatialStatus::Computed,
        morans_i: Some(raw_i as f32),
        expected_i: Some(expected_i as f32),
        z_score: z.is_finite().then_some(z as f32),
        detail: None,
    }
}

/// Fail-closed descending `f32` comparator: finite values compare descending, while any
/// non-finite value (`NaN` / `±Inf`) sorts strictly after all finite values.
#[inline]
fn cmp_f32_desc_finite_first(a: f32, b: f32) -> core::cmp::Ordering {
    match (a.is_finite(), b.is_finite()) {
        (true, true) => b.total_cmp(&a),
        (true, false) => core::cmp::Ordering::Less,
        (false, true) => core::cmp::Ordering::Greater,
        (false, false) => core::cmp::Ordering::Equal,
    }
}

/// Fail-closed ascending `f64` comparator: finite values compare ascending, while any
/// non-finite value (`NaN` / `±Inf`) sorts strictly after all finite values.
#[inline]
fn cmp_f64_asc_finite_first(a: f64, b: f64) -> core::cmp::Ordering {
    match (a.is_finite(), b.is_finite()) {
        (true, true) => a.total_cmp(&b),
        (true, false) => core::cmp::Ordering::Less,
        (false, true) => core::cmp::Ordering::Greater,
        (false, false) => core::cmp::Ordering::Equal,
    }
}

/// Evaluates all columns passing Ekeberg-weighted occupancy & non-zero effective depth guards,
/// applying Lin (1991) JSD / balanced MI, $N_{\text{eff}}$-calibrated Wilks G-test, and
/// Benjamini–Hochberg (1995) step-up FDR, then ranks deterministically by
/// `(jsd_bits DESC, g_statistic DESC, q_value ASC, col_1based ASC)` with fail-closed non-finite
/// ordering (`INV-SDP-TIEBREAK-WILKS-1`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "col_1based <= MAX_SEQ_LEN (65535); finite probabilities and scores narrow safely to f32"
)]
fn evaluate_contrast_columns(
    prof_a: &GroupWeightedProfile,
    prof_b: &GroupWeightedProfile,
    reference_residues: &[Residue],
    min_occupancy: f32,
) -> Vec<ContrastiveSdpColumnDto> {
    let l_cols = reference_residues.len();
    let min_occ_f64 = f64::from(min_occupancy);
    let mut cols = Vec::with_capacity(l_cols);

    for c in 0..l_cols {
        let na_c = prof_a.col_neff[c];
        let nb_c = prof_b.col_neff[c];
        let occ_a = if prof_a.neff > 0.0 {
            (na_c / prof_a.neff).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let occ_b = if prof_b.neff > 0.0 {
            (nb_c / prof_b.neff).clamp(0.0, 1.0)
        } else {
            0.0
        };
        // Mandatory zero-mass guard prevents 0.0/0.0 = NaN even when min_occupancy == 0.0.
        if prof_a.neff <= 0.0
            || prof_b.neff <= 0.0
            || na_c <= 0.0
            || nb_c <= 0.0
            || occ_a < min_occ_f64
            || occ_b < min_occ_f64
        {
            continue;
        }

        let mut p_a = [0.0_f64; 20];
        let mut p_b = [0.0_f64; 20];
        let mut best_a = 0usize;
        let mut best_pa = -1.0_f64;
        let mut best_b = 0usize;
        let mut best_pb = -1.0_f64;
        let inv_na = 1.0 / na_c;
        let inv_nb = 1.0 / nb_c;
        for aa in 0..20 {
            let pa = prof_a.col_weights[c][aa] * inv_na;
            let pb = prof_b.col_weights[c][aa] * inv_nb;
            p_a[aa] = pa;
            p_b[aa] = pb;
            if pa > best_pa {
                best_pa = pa;
                best_a = aa;
            }
            if pb > best_pb {
                best_pb = pb;
                best_b = aa;
            }
        }

        let (jsd, mi) = compute_jsd_and_balanced_mi_bits(&p_a, &p_b);
        let (g_stat, p_val) = compute_gtest_statistic_and_pvalue(
            &prof_a.col_weights[c],
            &prof_b.col_weights[c],
            na_c,
            nb_c,
        );
        cols.push(ContrastiveSdpColumnDto {
            col_1based: (c + 1) as u16,
            reference_residue: reference_residues.get(c).copied(),
            jsd_bits: jsd as f32,
            mi_bits: mi as f32,
            g_statistic: g_stat as f32,
            p_value: p_val,
            q_value: p_val,
            dominant_a: Residue::ALL[best_a],
            freq_a: best_pa.clamp(0.0, 1.0) as f32,
            dominant_b: Residue::ALL[best_b],
            freq_b: best_pb.clamp(0.0, 1.0) as f32,
            occupancy_a: occ_a as f32,
            occupancy_b: occ_b as f32,
            neff_a_col: na_c as f32,
            neff_b_col: nb_c as f32,
            nearest_cofactor_dist_a: None,
            nearest_cofactor_code: None,
            nearest_cofactor_contact_col: None,
        });
    }

    apply_benjamini_hochberg_fdr(&mut cols);
    cols.sort_unstable_by(|a, b| {
        cmp_f32_desc_finite_first(a.jsd_bits, b.jsd_bits)
            .then_with(|| cmp_f32_desc_finite_first(a.g_statistic, b.g_statistic))
            .then_with(|| cmp_f64_asc_finite_first(a.q_value, b.q_value))
            .then_with(|| a.col_1based.cmp(&b.col_1based))
    });
    cols
}

/// Annotates `ranked_cols` with optional 3D `PV3DCOF2` active-site proximity and evaluates binary
/// $8.0\text{ \AA}$ Moran's $I$ across all 3D-mapped evaluated columns.
#[expect(
    clippy::cast_possible_truncation,
    reason = "mapped_column_count and cofactor_contact_count <= 65535; distances narrow cleanly to f32"
)]
fn apply_3d_spatial_and_cofactor_analysis(
    ctx_opt: Option<&ResolvedContrast3dContext>,
    ranked_cols: &mut [ContrastiveSdpColumnDto],
) -> ContrastSpatial3dSummaryDto {
    let Some(ctx) = ctx_opt else {
        return ContrastSpatial3dSummaryDto {
            status: Contrast3dSpatialStatus::SkippedNoStructure,
            cofactor_status: ContrastCofactorStatus::SkippedNoStructure,
            structure_accession: None,
            mapped_column_count: 0,
            morans_i_8a: None,
            morans_expected_i: None,
            morans_z_score: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_count: 0,
            detail: Some("No linked 3D structure available in structures.p3d".to_owned()),
        };
    };

    // Map 1-based column -> representative 3D coordinate (first valid atom mapped to column).
    let mut col_to_coord: HashMap<u16, [f64; 3]> = HashMap::with_capacity(ctx.atoms0.len());
    for (atom_idx, &col_opt) in ctx.atom_to_col_1based.iter().enumerate() {
        let Some(col1) = col_opt else {
            continue;
        };
        if col_to_coord.contains_key(&col1) {
            continue;
        }
        let (Some(atom), Some(&res)) =
            (ctx.atoms0.get(atom_idx), ctx.active_residues.get(atom_idx))
        else {
            continue;
        };
        if let Some(coord) = representative_cb_coord(atom, res) {
            col_to_coord.insert(col1, coord);
        }
    }

    let mut moran_points: Vec<([f64; 3], f64)> = Vec::with_capacity(ranked_cols.len());
    let has_cofactors = !ctx.cofactor_contacts.is_empty();

    for col in ranked_cols.iter_mut() {
        let Some(&coord) = col_to_coord.get(&col.col_1based) else {
            continue;
        };
        moran_points.push((coord, f64::from(col.jsd_bits)));
        if has_cofactors {
            let mut best: Option<(f32, &RetainedCofactorContact)> = None;
            for contact in &ctx.cofactor_contacts {
                let d_a = dist_sq_3d(coord, contact.coord).sqrt() as f32;
                if !d_a.is_finite() {
                    continue;
                }
                let is_better = match best {
                    None => true,
                    Some((prev_d, prev_c)) => d_a
                        .total_cmp(&prev_d)
                        .then_with(|| contact.code.cmp(&prev_c.code))
                        .then_with(|| {
                            let c_ord = contact.contact_col_1based.unwrap_or(u16::MAX);
                            let p_ord = prev_c.contact_col_1based.unwrap_or(u16::MAX);
                            c_ord.cmp(&p_ord)
                        })
                        .then_with(|| contact.atom_idx.cmp(&prev_c.atom_idx))
                        .is_lt(),
                };
                if is_better {
                    best = Some((d_a, contact));
                }
            }
            if let Some((dist_a, contact)) = best {
                col.nearest_cofactor_dist_a = Some((dist_a * 100.0).round() / 100.0);
                col.nearest_cofactor_code = Some(contact.code.clone());
                col.nearest_cofactor_contact_col = contact.contact_col_1based;
            }
        }
    }

    let moran = compute_morans_i_8a_binary(&moran_points);
    let cofactor_status = if has_cofactors {
        ContrastCofactorStatus::Computed
    } else {
        ContrastCofactorStatus::SkippedNoCofactorContacts
    };
    ContrastSpatial3dSummaryDto {
        status: moran.status,
        cofactor_status,
        structure_accession: ctx.structure_accession.clone(),
        mapped_column_count: u16::try_from(moran_points.len()).unwrap_or(u16::MAX),
        morans_i_8a: moran.morans_i,
        morans_expected_i: moran.expected_i,
        morans_z_score: moran.z_score,
        bound_cofactors: ctx.bound_cofactors.clone(),
        cofactor_contact_count: u16::try_from(ctx.cofactor_contacts.len()).unwrap_or(u16::MAX),
        detail: moran.detail,
    }
}

/// Extracts retained active-site/cofactor `PV3DCOF2` contacts (`classify_cofactor().is_some()`,
/// excluding 463 `BioLiP2` crystallization artifacts/solvents/buffers/caps/monomer AAs) with strict
/// `pos < atoms0.len()` bounds guarding against truncated/corrupt sections.
fn extract_retained_cofactor_contacts<'a, I>(
    entries: I,
    atoms0: &[BackboneResidueAtoms],
    active_residues: &[Residue],
    atom_to_col_1based: &[Option<u16>],
) -> (Vec<RetainedCofactorContact>, Vec<String>)
where
    I: IntoIterator<Item = (CofactorCode, &'a [u16])>,
{
    let mut contacts = Vec::new();
    let mut bound_codes = Vec::new();

    for (code, positions) in entries {
        if code.classify_cofactor().is_none() {
            continue;
        }
        let code_str = code.as_str().to_owned();
        let mut added_any = false;
        for &raw_pos in positions {
            let atom_idx = usize::from(raw_pos);
            let (Some(atom), Some(&res)) = (atoms0.get(atom_idx), active_residues.get(atom_idx))
            else {
                continue;
            };
            let Some(coord) = representative_cb_coord(atom, res) else {
                continue;
            };
            let contact_col_1based = atom_to_col_1based.get(atom_idx).copied().flatten();
            contacts.push(RetainedCofactorContact {
                atom_idx,
                coord,
                code: code_str.clone(),
                contact_col_1based,
            });
            added_any = true;
        }
        if added_any && !bound_codes.contains(&code_str) {
            bound_codes.push(code_str);
        }
    }
    bound_codes.sort_unstable();
    (contacts, bound_codes)
}

fn collect_top_taxa_for_seq_ids<S: VaultStorage>(
    svc: &VaultService<S>,
    seq_ids: &[u32],
    limit: usize,
) -> Vec<TaxonCountDto> {
    let meta_idx = svc.reader().metadata();
    let mut tax_cache = SeqTaxRankCache::default();
    let mut counts: BTreeMap<u32, u64> = BTreeMap::new();
    for &raw_id in seq_ids {
        if let Some(sid) = SeqId::new(raw_id)
            && let Some(tid) = meta_idx.seq_tax_id_cached(sid, &mut tax_cache)
            && tid.get() > 0
        {
            *counts.entry(tid.get()).or_insert(0) += 1;
        }
    }
    let mut pairs: Vec<(u32, u64)> = counts.into_iter().collect();
    pairs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(limit);
    pairs
        .into_iter()
        .filter_map(|(raw_tid, count)| {
            let tax_id = TaxId::new(raw_tid)?;
            let taxon_label = meta_idx.taxon_display_label(tax_id);
            Some(TaxonCountDto {
                tax_id,
                taxon_label,
                count,
            })
        })
        .collect()
}

fn decode_single_cluster_rows_to_matrix<S: VaultStorage>(
    svc: &VaultService<S>,
    cluster_id: ClusterId,
    meta: &pvault_core::types::RawClusterMeta,
    profile: &crate::reader::CentroidProfile,
    seq_ids: &[u32],
) -> anyhow::Result<Vec<u8>> {
    let reader = svc.reader();
    let view = reader.index_view();
    let c_len = profile.residues.len();
    let mut matrix = vec![CENTROID_GAP_BYTE; seq_ids.len().saturating_mul(c_len)];
    let needs_block = seq_ids.iter().any(|&raw_id| raw_id != meta.first_seq_id);
    let block_bytes = if needs_block {
        let extent = meta
            .delta_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
        reader.storage().fetch_extent(extent)?
    } else {
        bytes::Bytes::new()
    };
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();
    let centroid_u8 = pvault_core::simd::residue_slice_as_u8(&profile.residues);

    for (row_idx, &raw_id) in seq_ids.iter().enumerate() {
        let row_slice = &mut matrix[row_idx * c_len..(row_idx + 1) * c_len];
        let Some(sid) = SeqId::new(raw_id) else {
            continue;
        };
        let Some((entry, role)) = view.resolve_cluster_member(cluster_id, meta, sid) else {
            continue;
        };
        match role {
            ClusterMemberRole::Centroid => row_slice.copy_from_slice(centroid_u8),
            ClusterMemberRole::DeltaRecord { .. } => {
                if let Some(rec) = role.slice_from_block(&block_bytes) {
                    let ctx = DeltaDecodeContext {
                        tables,
                        luts,
                        centroid: &profile.residues,
                        col_entropy_bins: &profile.entropy_bins,
                        pct_id_to_centroid: entry.pct_id_to_centroid,
                    };
                    decode_record_to_centroid_columns_with_lut_into(&ctx, rec, row_slice)?;
                }
            }
        }
    }
    Ok(matrix)
}

struct ContrastBuildMeta<'a> {
    alignment_frame: ContrastAlignmentFrame,
    cluster_id: Option<u32>,
    family_name: Option<String>,
    reference_accession: Option<String>,
    reference_residues: &'a [Residue],
    group_a_label: &'a str,
    group_b_label: &'a str,
    raw_count_a: u32,
    raw_count_b: u32,
    overlap_seq_count: u32,
    params: ContrastCladesParams,
    anchor_cluster_id: Option<u32>,
    anchor_origin: Option<CrossClusterAnchorOrigin>,
    cluster_alignments: Vec<CrossClusterClusterAlignmentDto>,
    abstained_clusters: Option<CrossClusterAbstentionSummaryDto>,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "neff narrows safely to f32; tested/ranked counts <= MAX_SEQ_LEN (65535)"
)]
fn assemble_contrast_outcome<S: VaultStorage>(
    svc: &VaultService<S>,
    meta: &ContrastBuildMeta<'_>,
    stratified_a_ids: &[u32],
    stratified_b_ids: &[u32],
    matrix_a: &[u8],
    matrix_b: &[u8],
    ctx_3d: Option<&ResolvedContrast3dContext>,
) -> CladeContrastOutcome {
    let ref_len = meta.reference_residues.len();
    let prof_a = compute_group_weighted_profile(matrix_a, stratified_a_ids.len(), ref_len);
    let prof_b = compute_group_weighted_profile(matrix_b, stratified_b_ids.len(), ref_len);

    let mut all_ranked = evaluate_contrast_columns(
        &prof_a,
        &prof_b,
        meta.reference_residues,
        meta.params.min_occupancy.get(),
    );
    let spatial_3d = apply_3d_spatial_and_cofactor_analysis(ctx_3d, &mut all_ranked);
    let significant_fdr_05_count =
        u16::try_from(all_ranked.iter().filter(|c| c.q_value <= 0.05).count()).unwrap_or(u16::MAX);
    let total_ranked_sdps = u16::try_from(all_ranked.len()).unwrap_or(u16::MAX);
    let truncated = all_ranked.len() > meta.params.top_k;
    let top_sdps: Vec<ContrastiveSdpColumnDto> =
        all_ranked.iter().take(meta.params.top_k).cloned().collect();

    let report = CladeContrastReportDto {
        alignment_frame: meta.alignment_frame,
        cluster_id: meta.cluster_id,
        family_name: meta.family_name.clone(),
        reference_accession: meta.reference_accession.clone(),
        reference_len: u16::try_from(ref_len).unwrap_or(u16::MAX),
        min_occupancy: meta.params.min_occupancy.get(),
        overlap_seq_count: meta.overlap_seq_count,
        tested_column_count: total_ranked_sdps,
        significant_fdr_05_count,
        group_a: ContrastGroupSummaryDto {
            label: meta.group_a_label.to_owned(),
            raw_count: meta.raw_count_a,
            stratified_count: u32::try_from(stratified_a_ids.len()).unwrap_or(u32::MAX),
            neff: prof_a.neff as f32,
            neff_basis: NeffBasisKind::RawSampleEkebergPool,
            top_taxa: collect_top_taxa_for_seq_ids(svc, stratified_a_ids, 5),
        },
        group_b: ContrastGroupSummaryDto {
            label: meta.group_b_label.to_owned(),
            raw_count: meta.raw_count_b,
            stratified_count: u32::try_from(stratified_b_ids.len()).unwrap_or(u32::MAX),
            neff: prof_b.neff as f32,
            neff_basis: NeffBasisKind::RawSampleEkebergPool,
            top_taxa: collect_top_taxa_for_seq_ids(svc, stratified_b_ids, 5),
        },
        spatial_3d,
        top_sdps,
        total_ranked_sdps,
        truncated,
        anchor_cluster_id: meta.anchor_cluster_id,
        anchor_origin: meta.anchor_origin,
        cluster_alignments: meta.cluster_alignments.clone(),
        abstained_clusters: meta.abstained_clusters.clone(),
    };
    CladeContrastOutcome {
        report,
        all_ranked_sdps: all_ranked,
    }
}

/// Exact non-starving closed-form proportional floor for bounding per-cluster pre-stratification
/// candidates across `n_clusters` reconciled clusters under `MAX_STRATIFY_METADATA_CANDIDATES`:
/// `q_i = min(c_i, 1 + floor(c_i * (M - K) / T))` guarantees `1 <= q_i <= c_i` for every cluster
/// and `sum(q_i) <= M` (zero tail starvation on skewed mega-handles).
#[inline]
fn compute_cross_cluster_candidate_cap(cnt: u64, total_surviving: u64, n_clusters: usize) -> usize {
    let cnt_usize = usize::try_from(cnt).unwrap_or(MAX_STRATIFY_METADATA_CANDIDATES);
    if total_surviving <= MAX_STRATIFY_METADATA_CANDIDATES as u64 {
        return cnt_usize;
    }
    let k = n_clusters.max(1);
    if k >= MAX_STRATIFY_METADATA_CANDIDATES {
        return cnt_usize.min(1);
    }
    let surplus = MAX_STRATIFY_METADATA_CANDIDATES.saturating_sub(k);
    let prop = u128::from(cnt).saturating_mul(surplus as u128) / u128::from(total_surviving.max(1));
    usize::try_from(prop)
        .unwrap_or(0)
        .saturating_add(1)
        .min(cnt_usize)
}

/// Pre-stratifies a contrast group strictly over the already-admitted clusters from the single
/// shared 3Di-gated reconciliation pass (`INV-CONTRAST-SDP-BOUNDED-5`,
/// `INV-E64-UNION-AUTO-ANCHOR-4`).
fn prestratify_admitted_cross_cluster_group<S: VaultStorage>(
    svc: &VaultService<S>,
    admitted_hits: &[TransitiveClusterHit],
    group_bm: &RoaringBitmap,
    max_group_rows: usize,
) -> (Vec<TransitiveClusterHit>, Vec<u32>) {
    let reader = svc.reader();
    let mut group_hits = Vec::new();
    let mut cluster_counts: Vec<(ClusterId, u64)> = Vec::new();
    let mut total_surviving = 0u64;

    for hit in admitted_hits {
        let Some(meta) = reader.cluster_meta(hit.cluster_id) else {
            continue;
        };
        let cnt = group_bm.range_cardinality(meta.seq_id_range());
        if cnt > 0 {
            group_hits.push(hit.clone());
            cluster_counts.push((hit.cluster_id, cnt));
            total_surviving = total_surviving.saturating_add(cnt);
        }
    }
    if group_hits.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut all_candidates: Vec<StratifyCandidate> = Vec::with_capacity(
        usize::try_from(total_surviving)
            .unwrap_or(MAX_STRATIFY_METADATA_CANDIDATES)
            .min(MAX_STRATIFY_METADATA_CANDIDATES),
    );
    let n_clusters = cluster_counts.len().max(1);
    for (cid, cnt) in &cluster_counts {
        let Some(meta) = reader.cluster_meta(*cid) else {
            continue;
        };
        let cluster_bm: RoaringBitmap = group_bm.range(meta.seq_id_range()).collect();
        let cluster_cap = compute_cross_cluster_candidate_cap(*cnt, total_surviving, n_clusters);
        let rem = MAX_STRATIFY_METADATA_CANDIDATES.saturating_sub(all_candidates.len());
        if rem == 0 {
            break;
        }
        let ids =
            collect_bounded_bitmap_ids(&cluster_bm, Some(meta.first_seq_id), cluster_cap.min(rem));
        all_candidates.extend(build_cluster_stratify_candidates(
            reader,
            *cid,
            &meta,
            &ids,
            cid.get(),
        ));
    }

    let picked =
        select_tax_stratified_indices(&all_candidates, StratifyConfig::new(max_group_rows, None));
    let mut selected_ids: Vec<u32> = picked
        .into_iter()
        .map(|idx| all_candidates[idx].raw_seq_id)
        .collect();
    selected_ids.sort_unstable();
    selected_ids.dedup();
    (group_hits, selected_ids)
}

struct ContrastProjectionInput<'a> {
    query_residues: &'a [Residue],
    query_label: &'a str,
    anchor_cluster_id: Option<ClusterId>,
    anchor_origin: CrossClusterAnchorOrigin,
    hits: &'a [TransitiveClusterHit],
    selected_ids: &'a [u32],
    disable_1d_pssm_realign: bool,
}

struct PrestratifiedContrastGroups<'a> {
    hits_a: &'a [TransitiveClusterHit],
    selected_a: &'a [u32],
    hits_b: &'a [TransitiveClusterHit],
    selected_b: &'a [u32],
}

fn project_selected_cross_cluster_group<S: VaultStorage>(
    svc: &VaultService<S>,
    input: &ContrastProjectionInput<'_>,
) -> anyhow::Result<(Vec<u32>, Vec<u8>)> {
    let selected_bm =
        RoaringBitmap::from_sorted_iter(input.selected_ids.iter().copied()).unwrap_or_default();
    let q_len = input.query_residues.len();
    let max_rows_by_mem = (MAX_CROSS_CLUSTER_INSPECT_A3M_BYTES / q_len.saturating_add(96).max(128))
        .clamp(1, input.selected_ids.len().max(1));
    let max_total_rows =
        NonZeroU32::new(u32::try_from(max_rows_by_mem).unwrap_or(1)).unwrap_or(NonZeroU32::MIN);
    let ctx = CrossClusterQueryContext {
        query_residues: input.query_residues,
        query_label: input.query_label,
        matched_clusters: input.hits,
        candidate_seqs: Some(&selected_bm),
        anchor_cluster_id: input.anchor_cluster_id,
        anchor_origin: input.anchor_origin,
        anchor_3d: None,
    };
    let slab = project_cross_cluster_a3m_slab_with_mode(
        svc,
        &ctx,
        input.hits,
        CrossClusterProjectSpec {
            max_total_rows,
            subsampling: MsaSubsamplingMode::TopIdentity,
            clone_prune_ceiling: ClonePruneCeiling::Disabled,
            header_format: MsaHeaderFormat::AccessionOnly,
            filter_mode: ColabFoldFilterMode::NoFilter,
            disable_1d_pssm_realign: input.disable_1d_pssm_realign,
        },
    )?;

    let mut projected_ids = Vec::with_capacity(slab.len());
    let mut flat_matrix = Vec::with_capacity(slab.len().saturating_mul(q_len));
    let mut scratch_row = vec![CENTROID_GAP_BYTE; q_len];
    let mut seen = RoaringBitmap::new();

    for (span, _hdr, seq) in slab.iter_rows() {
        let Some(sid) = span.seq_id else {
            continue;
        };
        if !seen.insert(sid.get()) {
            continue;
        }
        parse_a3m_row_to_query_columns(seq, &mut scratch_row, None);
        projected_ids.push(sid.get());
        flat_matrix.extend_from_slice(&scratch_row);
    }
    Ok((projected_ids, flat_matrix))
}

impl<S: VaultStorage> VaultService<S> {
    fn resolve_single_cluster_contrast_3d(
        &self,
        cluster_id: ClusterId,
        preferred_seqs: Option<&RoaringBitmap>,
    ) -> Option<ResolvedContrast3dContext> {
        let selected = self.select_best_cluster_3d_candidate(cluster_id, preferred_seqs)?;
        let sid = selected.seq_id;
        let residues = self.reader.decode_sequence(sid).ok()?;
        let resolved_3d = self
            .resolve_selected_cluster_3d_ensemble(selected, &residues)
            .ok()?;
        let active_residues: &[Residue] =
            if resolved_3d.chain_residues.len() == resolved_3d.ensemble.state0.len() {
                &resolved_3d.chain_residues
            } else {
                &residues
            };
        let atoms0 = resolved_3d
            .ensemble
            .state0
            .reconstruct_full(active_residues)
            .ok()?;
        let active_slice = &active_residues[..atoms0.len().min(active_residues.len())];
        let atom_to_c1 =
            self.project_cluster_atoms_to_centroid_cols(cluster_id, sid, &residues, active_slice)?;
        let atom_to_col_1based: Vec<Option<u16>> = atom_to_c1
            .into_iter()
            .map(|opt| opt.map(pvault_core::types::Pos1::get))
            .collect();
        let (cofactor_contacts, bound_cofactors) = extract_retained_cofactor_contacts(
            resolved_3d
                .ligand_contacts
                .iter()
                .map(|lig| (lig.code, lig.contact_positions.as_slice())),
            &atoms0,
            active_slice,
            &atom_to_col_1based,
        );
        let structure_accession = resolved_3d
            .primary_accession
            .clone()
            .or_else(|| self.reader.metadata().get_accession(sid).ok());
        Some(ResolvedContrast3dContext {
            structure_accession,
            atoms0,
            active_residues: active_slice.to_vec(),
            atom_to_col_1based,
            cofactor_contacts,
            bound_cofactors,
        })
    }

    fn resolve_cross_cluster_contrast_3d(
        &self,
        query_residues: &[Residue],
    ) -> Option<ResolvedContrast3dContext> {
        let p3d = self.structure_vault.as_ref()?;
        if query_residues.is_empty() {
            return None;
        }
        let target_len = u16::try_from(query_residues.len()).ok();
        let mut candidate_cids: Vec<P3dChainId> = p3d.resolve_join(CrossTableJoinKey::BySeqHash(
            SeqHash64::compute(query_residues),
        ));
        // Ascending `chain_priority_key` is best-first (`FullOrNearFull < FoldedDomain < PeptideFragment`).
        candidate_cids.sort_by_key(|&cid| p3d.chain_priority_key(cid, target_len));
        candidate_cids.truncate(4);

        if candidate_cids.is_empty() {
            let mut hits = p3d
                .companion_p1d()
                .search_homologous_clusters(query_residues, 40, None);
            hits.retain(|h| h.cov_query >= 40 || h.aln_len >= 30);
            if hits.is_empty()
                && let Some(host_bounds) =
                    crate::reader::excised_domain_host_bounds(query_residues.len())
            {
                let params = HomologSearchParams {
                    min_pct_id: 40,
                    centroid_len_policy: crate::reader::CentroidLengthPolicy::ExplicitBounds {
                        min_len: host_bounds.min_len,
                        max_len: host_bounds.max_len,
                    },
                    ..HomologSearchParams::default()
                };
                hits = p3d
                    .companion_p1d()
                    .search_homologous_clusters_with_params(query_residues, &params);
                hits.retain(|h| {
                    h.cov_query >= crate::reader::POOLED_EPISTASIS_CONTAINED_MIN_QUERY_COV_PCT
                });
            }
            hits.sort_by(|a, b| {
                b.pct_id_to_query
                    .cmp(&a.pct_id_to_query)
                    .then_with(|| b.cov_query.cmp(&a.cov_query))
                    .then_with(|| b.alignment_score.cmp(&a.alignment_score))
            });
            for hit in hits.into_iter().take(4) {
                if let Some(cid) = P3dChainId::new(hit.cluster_id.get()) {
                    candidate_cids.push(cid);
                }
            }
        }

        for cid in candidate_cids {
            // INV-P3D-STATE0-HINGE-6: load state-0 only (zero conformation 1..M decode).
            let Ok(chain) = p3d.load_chain_state0(cid) else {
                continue;
            };
            let Ok(atoms0) = chain.ensemble.state0.reconstruct_full(&chain.residues) else {
                continue;
            };
            let active_slice = &chain.residues[..atoms0.len().min(chain.residues.len())];
            let proj =
                FrameProjection::<ModelAtom, CentroidCol>::build(active_slice, query_residues);
            if proj.aligned_pair_count() < 12.min(query_residues.len()) {
                continue;
            }
            let mut atom_to_col_1based = Vec::with_capacity(active_slice.len());
            for a_idx in 0..active_slice.len() {
                let col1 = pvault_core::types::ModelAtomIdx0::try_from_usize(a_idx)
                    .and_then(|a0| proj.project_0based(a0))
                    .map(|c0: CentroidCol0| c0.to_1based().get());
                atom_to_col_1based.push(col1);
            }
            let entries = p3d.chain_ligand_entries(cid);
            let (cofactor_contacts, bound_cofactors) = extract_retained_cofactor_contacts(
                entries.iter().map(|e| (e.code, e.contact_positions)),
                &atoms0,
                active_slice,
                &atom_to_col_1based,
            );
            let structure_accession =
                (!chain.accession.is_empty()).then(|| chain.accession.clone());
            return Some(ResolvedContrast3dContext {
                structure_accession,
                atoms0,
                active_residues: active_slice.to_vec(),
                atom_to_col_1based,
                cofactor_contacts,
                bound_cofactors,
            });
        }
        None
    }

    /// Executes single-cluster two-group contrastive SDP discovery in centroid column space,
    /// returning both the top-$K$ report DTO and the full ranked column vector.
    pub fn contrast_single_cluster_with_full_sdps(
        &self,
        req: &SingleClusterContrastRequest<'_>,
    ) -> anyhow::Result<CladeContrastOutcome> {
        let params = req.params.normalized();
        let cluster_id = self.reader.resolve_cluster(req.selector)?;
        let meta = self
            .reader
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} not found", cluster_id.get()))?;

        let seq_range = meta.seq_id_range();
        let bm_a: RoaringBitmap = req.group_a_seqs.range(seq_range.clone()).collect();
        let bm_b: RoaringBitmap = req.group_b_seqs.range(seq_range).collect();
        if bm_a.is_empty() {
            let hint = self
                .internal_taxon_node_clade_hint_from_where(req.group_a_label)
                .map_or_default(|h| h.format_error_suffix());
            anyhow::bail!(
                "Contrast Group A ('{}') matched 0 sequences in cluster {}{}",
                req.group_a_label,
                cluster_id.get(),
                hint
            );
        }
        if bm_b.is_empty() {
            let hint = self
                .internal_taxon_node_clade_hint_from_where(req.group_b_label)
                .map_or_default(|h| h.format_error_suffix());
            anyhow::bail!(
                "Contrast Group B ('{}') matched 0 sequences in cluster {}{}",
                req.group_b_label,
                cluster_id.get(),
                hint
            );
        }

        let overlap_seq_count = u32::try_from((&bm_a & &bm_b).len()).unwrap_or(u32::MAX);
        let raw_count_a = u32::try_from(bm_a.len()).unwrap_or(u32::MAX);
        let raw_count_b = u32::try_from(bm_b.len()).unwrap_or(u32::MAX);

        let strat_a = stratify_cluster_member_ids(
            &self.reader,
            cluster_id,
            &meta,
            Some(&bm_a),
            params.max_group_rows,
            false,
        );
        let strat_b = stratify_cluster_member_ids(
            &self.reader,
            cluster_id,
            &meta,
            Some(&bm_b),
            params.max_group_rows,
            false,
        );
        let profile = self.reader.unpack_centroid_profile(cluster_id)?;
        let matrix_a =
            decode_single_cluster_rows_to_matrix(self, cluster_id, &meta, &profile, &strat_a)?;
        let matrix_b =
            decode_single_cluster_rows_to_matrix(self, cluster_id, &meta, &profile, &strat_b)?;

        let family_name = self
            .reader
            .explicit_family_for_cluster(cluster_id)
            .map(|(_, fname)| fname.into_owned());
        let reference_accession = SeqId::new(meta.first_seq_id)
            .and_then(|sid| self.reader.metadata().get_accession(sid).ok())
            .filter(|a| !a.is_empty());
        let union_bm = &bm_a | &bm_b;
        let ctx_3d = self.resolve_single_cluster_contrast_3d(cluster_id, Some(&union_bm));

        Ok(assemble_contrast_outcome(
            self,
            &ContrastBuildMeta {
                alignment_frame: ContrastAlignmentFrame::SingleClusterCentroid,
                cluster_id: Some(cluster_id.get()),
                family_name,
                reference_accession,
                reference_residues: &profile.residues,
                group_a_label: req.group_a_label,
                group_b_label: req.group_b_label,
                raw_count_a,
                raw_count_b,
                overlap_seq_count,
                params,
                anchor_cluster_id: None,
                anchor_origin: None,
                cluster_alignments: Vec::new(),
                abstained_clusters: None,
            },
            &strat_a,
            &strat_b,
            &matrix_a,
            &matrix_b,
            ctx_3d.as_ref(),
        ))
    }

    /// Convenience wrapper returning only [`CladeContrastReportDto`] for single-cluster contrast.
    pub fn contrast_single_cluster(
        &self,
        req: &SingleClusterContrastRequest<'_>,
    ) -> anyhow::Result<CladeContrastReportDto> {
        Ok(self.contrast_single_cluster_with_full_sdps(req)?.report)
    }

    /// Executes symmetric union-anchored multi-cluster contrastive SDP discovery over
    /// `group_a_seqs | group_b_seqs` (auto-anchoring on the largest surviving cluster in the
    /// symmetric union, or pinning via `req.explicit_anchor`, `INV-E64-UNION-AUTO-ANCHOR-4`).
    pub fn contrast_union_clusters_with_full_sdps(
        &self,
        req: &UnionClusterContrastRequest<'_>,
    ) -> anyhow::Result<CladeContrastOutcome> {
        if req.group_a_seqs.is_empty() {
            anyhow::bail!(
                "Contrast Group A ('{}') matched 0 sequences",
                req.group_a_label
            );
        }
        if req.group_b_seqs.is_empty() {
            anyhow::bail!(
                "Contrast Group B ('{}') matched 0 sequences",
                req.group_b_label
            );
        }
        let union_bm = req.group_a_seqs | req.group_b_seqs;
        let anchor = resolve_union_anchor_frame(
            self,
            &CrossClusterUnionAnchorSpec {
                candidate_seqs: &union_bm,
                explicit_anchor: req.explicit_anchor,
            },
        )?;
        self.contrast_cross_cluster_with_full_sdps(&CrossClusterContrastRequest {
            query_residues: &anchor.residues,
            query_label: &anchor.label,
            matched_clusters: &[],
            group_a_seqs: req.group_a_seqs,
            group_b_seqs: req.group_b_seqs,
            group_a_label: req.group_a_label,
            group_b_label: req.group_b_label,
            params: req.params,
            anchor_cluster_id: Some(anchor.anchor_cluster_id),
            anchor_origin: anchor.anchor_origin,
            anchor_3d: anchor.rep_3d.as_ref().map(|r| r.as_anchor_3d()),
        })
    }

    /// Executes provenance-backed or union-anchored cross-cluster contrastive SDP discovery using
    /// a single shared 3Di-gated reconciliation pass over `group_a_seqs | group_b_seqs`
    /// (`INV-CONTRAST-SDP-BOUNDED-5`, `INV-E64-TWILIGHT-3DI-FOLD-GATE-3`,
    /// `INV-E64-UNION-AUTO-ANCHOR-4`).
    pub fn contrast_cross_cluster_with_full_sdps(
        &self,
        req: &CrossClusterContrastRequest<'_>,
    ) -> anyhow::Result<CladeContrastOutcome> {
        let params = req.params.normalized();
        anyhow::ensure!(
            !req.query_residues.is_empty(),
            "Originating query sequence cannot be empty for cross-cluster contrast"
        );
        anyhow::ensure!(
            !req.group_a_seqs.is_empty(),
            "Contrast Group A ('{}') matched 0 sequences across query-anchored clusters",
            req.group_a_label
        );
        anyhow::ensure!(
            !req.group_b_seqs.is_empty(),
            "Contrast Group B ('{}') matched 0 sequences across query-anchored clusters",
            req.group_b_label
        );

        let union_bm = req.group_a_seqs | req.group_b_seqs;
        let union_ctx = CrossClusterQueryContext {
            query_residues: req.query_residues,
            query_label: req.query_label,
            matched_clusters: req.matched_clusters,
            candidate_seqs: Some(&union_bm),
            anchor_cluster_id: req.anchor_cluster_id,
            anchor_origin: req.anchor_origin,
            anchor_3d: req.anchor_3d,
        };
        let reconciled = reconcile_clusters_with_3di_gate(self, &union_ctx)?;
        let (hits_a, selected_a) = prestratify_admitted_cross_cluster_group(
            self,
            &reconciled.hits,
            req.group_a_seqs,
            params.max_group_rows,
        );
        let (hits_b, selected_b) = prestratify_admitted_cross_cluster_group(
            self,
            &reconciled.hits,
            req.group_b_seqs,
            params.max_group_rows,
        );
        anyhow::ensure!(
            !selected_a.is_empty(),
            "Contrast Group A ('{}') has 0 surviving aligned sequences after twilight-zone 3Di fold gating ({})",
            req.group_a_label,
            format_abstention_summary_clause(reconciled.abstained_clusters.as_ref())
        );
        anyhow::ensure!(
            !selected_b.is_empty(),
            "Contrast Group B ('{}') has 0 surviving aligned sequences after twilight-zone 3Di fold gating ({})",
            req.group_b_label,
            format_abstention_summary_clause(reconciled.abstained_clusters.as_ref())
        );
        self.project_and_assemble_cross_cluster_contrast(
            req,
            params,
            reconciled,
            &PrestratifiedContrastGroups {
                hits_a: &hits_a,
                selected_a: &selected_a,
                hits_b: &hits_b,
                selected_b: &selected_b,
            },
        )
    }

    fn project_and_assemble_cross_cluster_contrast(
        &self,
        req: &CrossClusterContrastRequest<'_>,
        params: ContrastCladesParams,
        reconciled: crate::service::cross_cluster_3di::ReconciledClusters,
        groups: &PrestratifiedContrastGroups<'_>,
    ) -> anyhow::Result<CladeContrastOutcome> {
        let overlap_seq_count =
            u32::try_from((req.group_a_seqs & req.group_b_seqs).len()).unwrap_or(u32::MAX);
        let raw_count_a = u32::try_from(req.group_a_seqs.len()).unwrap_or(u32::MAX);
        let raw_count_b = u32::try_from(req.group_b_seqs.len()).unwrap_or(u32::MAX);

        let (proj_a_ids, matrix_a) = project_selected_cross_cluster_group(
            self,
            &ContrastProjectionInput {
                query_residues: req.query_residues,
                query_label: req.query_label,
                anchor_cluster_id: req.anchor_cluster_id,
                anchor_origin: req.anchor_origin,
                hits: groups.hits_a,
                selected_ids: groups.selected_a,
                disable_1d_pssm_realign: reconciled.has_joint_3di,
            },
        )?;
        let (proj_b_ids, matrix_b) = project_selected_cross_cluster_group(
            self,
            &ContrastProjectionInput {
                query_residues: req.query_residues,
                query_label: req.query_label,
                anchor_cluster_id: req.anchor_cluster_id,
                anchor_origin: req.anchor_origin,
                hits: groups.hits_b,
                selected_ids: groups.selected_b,
                disable_1d_pssm_realign: reconciled.has_joint_3di,
            },
        )?;
        anyhow::ensure!(
            !proj_a_ids.is_empty(),
            "Zero Group A sequences projected onto the cross-cluster alignment frame"
        );
        anyhow::ensure!(
            !proj_b_ids.is_empty(),
            "Zero Group B sequences projected onto the cross-cluster alignment frame"
        );

        let ref_acc =
            (!req.query_label.trim().is_empty()).then(|| req.query_label.trim().to_owned());
        let ctx_3d = req
            .anchor_cluster_id
            .and_then(|cid| {
                let union_bm = req.group_a_seqs | req.group_b_seqs;
                self.resolve_single_cluster_contrast_3d(cid, Some(&union_bm))
            })
            .or_else(|| self.resolve_cross_cluster_contrast_3d(req.query_residues));
        let alignment_frame = match req.anchor_origin {
            CrossClusterAnchorOrigin::ProvenanceQuery => ContrastAlignmentFrame::CrossClusterQuery,
            CrossClusterAnchorOrigin::AutoLargestCluster
            | CrossClusterAnchorOrigin::ExplicitAnchorCluster => {
                ContrastAlignmentFrame::CrossClusterUnionAnchor
            }
        };

        Ok(assemble_contrast_outcome(
            self,
            &ContrastBuildMeta {
                alignment_frame,
                cluster_id: req
                    .anchor_cluster_id
                    .or_else(|| groups.hits_a.first().map(|h| h.cluster_id))
                    .map(ClusterId::get),
                family_name: None,
                reference_accession: ref_acc,
                reference_residues: req.query_residues,
                group_a_label: req.group_a_label,
                group_b_label: req.group_b_label,
                raw_count_a,
                raw_count_b,
                overlap_seq_count,
                params,
                anchor_cluster_id: req.anchor_cluster_id.map(ClusterId::get),
                anchor_origin: Some(req.anchor_origin),
                cluster_alignments: reconciled.cluster_alignments,
                abstained_clusters: reconciled.abstained_clusters,
            },
            &proj_a_ids,
            &proj_b_ids,
            &matrix_a,
            &matrix_b,
            ctx_3d.as_ref(),
        ))
    }
}

/// Formats a complete ranked SDP column table as deterministic TSV (shared across CLI `--format tsv`
/// and MCP `artifact_uri` / `output_path` spill).
#[must_use]
pub fn format_clade_contrast_tsv(columns: &[ContrastiveSdpColumnDto]) -> String {
    let mut out = String::with_capacity(columns.len().saturating_mul(96).saturating_add(160));
    out.push_str(
        "col_1based\tref_aa\tjsd_bits\tmi_bits\tg_stat\tp_value\tq_value\tdom_a\tfreq_a\tdom_b\tfreq_b\tocc_a\tocc_b\tneff_a_col\tneff_b_col\tnearest_cofactor_dist_a\tnearest_cofactor_code\tnearest_cofactor_contact_col\n",
    );
    for c in columns {
        let ref_ch = c.reference_residue.map_or('-', Residue::to_char);
        let dist_str = c
            .nearest_cofactor_dist_a
            .map_or_else(|| "-".to_owned(), |d| format!("{d:.2}"));
        let code_str = c.nearest_cofactor_code.as_deref().unwrap_or("-");
        let ccol_str = c
            .nearest_cofactor_contact_col
            .map_or_else(|| "-".to_owned(), |v| v.to_string());
        let _ = writeln!(
            out,
            "{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4e}\t{:.4e}\t{}\t{:.4}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.2}\t{:.2}\t{}\t{}\t{}",
            c.col_1based,
            ref_ch,
            c.jsd_bits,
            c.mi_bits,
            c.g_statistic,
            c.p_value,
            c.q_value,
            c.dominant_a.to_char(),
            c.freq_a,
            c.dominant_b.to_char(),
            c.freq_b,
            c.occupancy_a,
            c.occupancy_b,
            c.neff_a_col,
            c.neff_b_col,
            dist_str,
            code_str,
            ccol_str
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    fn mk_atom(ca: [f32; 3], cb: [f32; 3]) -> BackboneResidueAtoms {
        BackboneResidueAtoms {
            n: ca,
            ca,
            c: ca,
            o: ca,
            cb,
        }
    }

    #[test]
    fn lin_1991_jsd_and_balanced_mi_exact_oracles() {
        let mut p_a = [0.0_f64; 20];
        let mut p_b = [0.0_f64; 20];
        p_a[0] = 1.0;
        p_b[0] = 1.0;
        let (jsd_same, mi_same) = compute_jsd_and_balanced_mi_bits(&p_a, &p_b);
        assert!(jsd_same.abs() < 1e-12 && mi_same.abs() < 1e-12);

        p_b = [0.0_f64; 20];
        p_b[1] = 1.0;
        let (jsd_disjoint, mi_disjoint) = compute_jsd_and_balanced_mi_bits(&p_a, &p_b);
        assert!((jsd_disjoint - 1.0).abs() < 1e-12);
        assert!((mi_disjoint - 1.0).abs() < 1e-12);

        // Known half-overlap oracle: P_A = (1, 0), P_B = (0.5, 0.5) => M = (0.75, 0.25)
        // H(M) = -0.75 log2(0.75) - 0.25 log2(0.25) = 0.8112781244591328
        // JSD = H(M) - 0.5*0 - 0.5*1 = 0.3112781244591328
        p_b[0] = 0.5;
        p_b[1] = 0.5;
        let (jsd_half, mi_half) = compute_jsd_and_balanced_mi_bits(&p_a, &p_b);
        let expected = 0.811_278_124_459_132_8 - 0.5;
        assert!((jsd_half - expected).abs() < 1e-12);
        assert!((mi_half - expected).abs() < 1e-12);
    }

    #[test]
    fn regularized_gamma_q_matches_chi2_critical_values() {
        // Canonical chi-square upper-tail critical values at alpha = 0.05:
        // df=1: 3.841458820694124, df=2: 5.99146454710798, df=5: 11.070497693516351, df=19: 30.14352720564616
        for (df, x_crit) in [
            (1.0, 3.841_458_820_694_124),
            (2.0, 5.991_464_547_107_98),
            (5.0, 11.070_497_693_516_351),
            (19.0, 30.143_527_205_646_16),
        ] {
            let p = regularized_gamma_q(0.5 * df, 0.5 * x_crit);
            assert!(
                (p - 0.05).abs() < 1e-9,
                "Q({df}/2, {x_crit}/2) = {p}, expected 0.05"
            );
        }
        // Extreme tail test (df = 1, x = 25.0 -> erfc(5 / sqrt(2)) ~ 5.7330314e-7)
        let p_tail = regularized_gamma_q(0.5, 12.5);
        assert!((p_tail - 5.733_031_437_583_866e-7).abs() < 1e-11);
    }

    #[test]
    fn clone_inflation_immunity_and_zero_mass_min_occupancy_guard() {
        // 4 diverse sequences in Group A (col 0 = A, col 1 = gap) and 4 diverse in Group B (col 0 = W, col 1 = gap)
        let ref_res = [
            Residue::A,
            Residue::C,
            Residue::D,
            Residue::E,
            Residue::F,
            Residue::G,
            Residue::H,
            Residue::I,
            Residue::K,
            Residue::L,
        ];
        let mut mat_a = Vec::new();
        let mut mat_b = Vec::new();
        // 4 divergent backgrounds (<80% ID pairwise) all sharing A at col 0 and gap at col 1
        let rows_a: [[u8; 10]; 4] = [
            [0, CENTROID_GAP_BYTE, 1, 2, 3, 4, 5, 6, 7, 8],
            [0, CENTROID_GAP_BYTE, 9, 10, 11, 12, 13, 14, 15, 16],
            [0, CENTROID_GAP_BYTE, 17, 18, 19, 1, 2, 3, 4, 5],
            [0, CENTROID_GAP_BYTE, 6, 7, 8, 9, 10, 11, 12, 13],
        ];
        let rows_b: [[u8; 10]; 4] = [
            [18, CENTROID_GAP_BYTE, 1, 2, 3, 4, 5, 6, 7, 8],
            [18, CENTROID_GAP_BYTE, 9, 10, 11, 12, 13, 14, 15, 16],
            [18, CENTROID_GAP_BYTE, 17, 18, 19, 1, 2, 3, 4, 5],
            [18, CENTROID_GAP_BYTE, 6, 7, 8, 9, 10, 11, 12, 13],
        ];
        for r in &rows_a {
            mat_a.extend_from_slice(r);
        }
        for r in &rows_b {
            mat_b.extend_from_slice(r);
        }

        let prof_a1 = compute_group_weighted_profile(&mat_a, 4, 10);
        let prof_b1 = compute_group_weighted_profile(&mat_b, 4, 10);
        // Even with min_occupancy = 0.0, all-gap col 1 must be excluded cleanly with zero NaN.
        let cols1 = evaluate_contrast_columns(&prof_a1, &prof_b1, &ref_res, 0.0);
        assert!(cols1.iter().all(|c| c.col_1based != 2));
        assert!(
            cols1
                .iter()
                .all(|c| c.jsd_bits.is_finite() && c.p_value.is_finite() && c.q_value.is_finite())
        );
        let col0_base = cols1.iter().find(|c| c.col_1based == 1).expect("col 1");
        assert!((col0_base.jsd_bits - 1.0).abs() < 1e-5);

        // Now duplicate row 0 of Group A 50x (clone inflation!) — Ekeberg reweighting must keep
        // Neff, occupancy, JSD, G-statistic, and p-value invariant!
        let mut inflated_a = mat_a.clone();
        for _ in 0..50 {
            inflated_a.extend_from_slice(&rows_a[0]);
        }
        let prof_a2 = compute_group_weighted_profile(&inflated_a, 54, 10);
        assert!((prof_a2.neff - prof_a1.neff).abs() < 1e-3);
        let cols2 = evaluate_contrast_columns(&prof_a2, &prof_b1, &ref_res, 0.0);
        let col0_inf = cols2.iter().find(|c| c.col_1based == 1).expect("col 1");
        assert!((col0_inf.p_value - col0_base.p_value).abs() < 1e-4);
        assert!((col0_inf.g_statistic - col0_base.g_statistic).abs() < 1e-3);

        // All-gap group (neff == 0.0) must never produce NaN.
        let all_gap = vec![CENTROID_GAP_BYTE; 20];
        let prof_gap = compute_group_weighted_profile(&all_gap, 2, 10);
        assert_eq!(prof_gap.neff, 0.0);
        let cols_gap = evaluate_contrast_columns(&prof_gap, &prof_b1, &ref_res, 0.0);
        assert!(cols_gap.is_empty());
    }

    #[test]
    fn morans_i_8a_distinguishes_clustered_pocket_from_checkerboard_and_abstains_on_small_n() {
        // 8 residues in two tight 3D clusters (4 high-JSD near origin, 4 zero-JSD 25 A away)
        let clustered = vec![
            ([0.0, 0.0, 0.0], 0.95),
            ([3.5, 0.0, 0.0], 0.90),
            ([0.0, 3.5, 0.0], 0.92),
            ([3.5, 3.5, 0.0], 0.88),
            ([25.0, 0.0, 0.0], 0.02),
            ([28.5, 0.0, 0.0], 0.01),
            ([25.0, 3.5, 0.0], 0.03),
            ([28.5, 3.5, 0.0], 0.00),
        ];
        let res_c = compute_morans_i_8a_binary(&clustered);
        assert_eq!(res_c.status, Contrast3dSpatialStatus::Computed);
        assert!(res_c.morans_i.expect("I") > 0.85);
        assert!(res_c.z_score.expect("z") > 2.0);
        assert!((res_c.expected_i.expect("E[I]") - (-1.0 / 7.0)).abs() < 1e-5);

        // Alternating checkerboard along 1D chain spaced at 5 A -> negative spatial autocorrelation
        let dispersed: Vec<([f64; 3], f64)> = (0..8)
            .map(|i| {
                (
                    [f64::from(i) * 5.0, 0.0, 0.0],
                    if i % 2 == 0 { 1.0 } else { 0.0 },
                )
            })
            .collect();
        let res_d = compute_morans_i_8a_binary(&dispersed);
        assert_eq!(res_d.status, Contrast3dSpatialStatus::Computed);
        assert!(res_d.morans_i.expect("I") < -0.5);

        // < 4 mapped columns abstains cleanly
        let tiny = &clustered[..3];
        let res_t = compute_morans_i_8a_binary(tiny);
        assert_eq!(
            res_t.status,
            Contrast3dSpatialStatus::SkippedInsufficientMappedColumns
        );
        assert!(res_t.morans_i.is_none());
    }

    #[test]
    fn cofactor_proximity_filters_artifacts_guards_corrupt_indices_and_breaks_ties_deterministically()
     {
        let atoms = vec![
            mk_atom([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            mk_atom([4.0, 0.0, 0.0], [4.0, 0.0, 0.0]),
            mk_atom([0.0, 4.0, 0.0], [0.0, 4.0, 0.0]),
        ];
        let residues = vec![Residue::G, Residue::A, Residue::D];
        let atom_to_col = vec![Some(1), Some(2), Some(3)];
        // EDO is a BioLiP2 crystallization artifact (must be excluded); ZN and MG are retained cofactors.
        // Atom 999 is an out-of-bounds corrupt index (must be skipped without panicking).
        let edo = CofactorCode::from_ascii_trimmed("EDO").expect("EDO");
        let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
        let mg = CofactorCode::from_ascii_trimmed("MG").expect("MG");
        let (contacts, bound) = extract_retained_cofactor_contacts(
            [
                (edo, &[0u16][..]),
                (zn, &[1u16, 999u16][..]),
                (mg, &[2u16][..]),
            ],
            &atoms,
            &residues,
            &atom_to_col,
        );
        assert_eq!(bound, vec!["MG".to_owned(), "ZN".to_owned()]);
        assert_eq!(contacts.len(), 2);

        let ctx = ResolvedContrast3dContext {
            structure_accession: Some("1ABC_A".to_owned()),
            atoms0: atoms,
            active_residues: residues,
            atom_to_col_1based: atom_to_col,
            cofactor_contacts: contacts,
            bound_cofactors: bound,
        };
        let mut cols = vec![ContrastiveSdpColumnDto {
            col_1based: 1,
            reference_residue: Some(Residue::G),
            jsd_bits: 0.9,
            mi_bits: 0.9,
            g_statistic: 10.0,
            p_value: 0.001,
            q_value: 0.001,
            dominant_a: Residue::G,
            freq_a: 1.0,
            dominant_b: Residue::A,
            freq_b: 1.0,
            occupancy_a: 1.0,
            occupancy_b: 1.0,
            neff_a_col: 4.0,
            neff_b_col: 4.0,
            nearest_cofactor_dist_a: None,
            nearest_cofactor_code: None,
            nearest_cofactor_contact_col: None,
        }];
        let summary = apply_3d_spatial_and_cofactor_analysis(Some(&ctx), &mut cols);
        assert_eq!(summary.cofactor_status, ContrastCofactorStatus::Computed);
        // Col 1 at (0,0,0) is equidistant (4.0 A) from ZN at atom 1 and MG at atom 2 => MG wins by code ASC.
        assert_eq!(cols[0].nearest_cofactor_dist_a, Some(4.0));
        assert_eq!(cols[0].nearest_cofactor_code.as_deref(), Some("MG"));
        assert_eq!(cols[0].nearest_cofactor_contact_col, Some(3));
    }

    #[test]
    fn single_cluster_contrast_detects_planted_sdp_and_abstains_without_3d() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("contrast_test.pvault");
        // Clade A (E. coli, tax 562): col 4 = 'C'; Clade B (Homo sapiens, tax 9606): col 4 = 'W'
        let stockholm = concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID ContrastFam\n",
            "#=GF AC PF99999.1\n",
            "#=GS A1/1-10 OS Escherichia coli (OX=562)\n",
            "#=GS A2/1-10 OS Escherichia coli (OX=562)\n",
            "#=GS A3/1-10 OS Escherichia coli (OX=562)\n",
            "#=GS B1/1-10 OS Homo sapiens (OX=9606)\n",
            "#=GS B2/1-10 OS Homo sapiens (OX=9606)\n",
            "#=GS B3/1-10 OS Homo sapiens (OX=9606)\n",
            "A1/1-10 MKVLCALLVG\n",
            "A2/1-10 MKILCALLIA\n",
            "A3/1-10 MKVLCAIIVG\n",
            "B1/1-10 MKVLWALLVG\n",
            "B2/1-10 MKILWALLIA\n",
            "B3/1-10 MKVLWAIIVG\n",
            "//\n"
        );
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| writer.add_cluster(c))
            .unwrap();
        writer.finish(&path).unwrap();

        let reader =
            crate::reader::VaultReader::open(LocalMmapStorage::open(&path).unwrap()).unwrap();
        let svc = VaultService::new(std::sync::Arc::new(reader));
        let bm_a = RoaringBitmap::from_sorted_iter(0..3).unwrap();
        let bm_b = RoaringBitmap::from_sorted_iter(3..6).unwrap();

        let outcome = svc
            .contrast_single_cluster_with_full_sdps(&SingleClusterContrastRequest {
                selector: ClusterSelector::ById(ClusterId::ZERO),
                group_a_seqs: &bm_a,
                group_b_seqs: &bm_b,
                group_a_label: "tax_id = 562",
                group_b_label: "tax_id = 9606",
                params: ContrastCladesParams::default(),
            })
            .unwrap();

        assert_eq!(
            outcome.report.alignment_frame,
            ContrastAlignmentFrame::SingleClusterCentroid
        );
        assert_eq!(outcome.report.overlap_seq_count, 0);
        assert_eq!(
            outcome.report.spatial_3d.status,
            Contrast3dSpatialStatus::SkippedNoStructure
        );
        assert_eq!(
            outcome.report.spatial_3d.cofactor_status,
            ContrastCofactorStatus::SkippedNoStructure
        );
        let top = &outcome.report.top_sdps[0];
        assert_eq!(top.col_1based, 5);
        assert!((top.jsd_bits - 1.0).abs() < 1e-5);
        assert_eq!(top.dominant_a, Residue::C);
        assert_eq!(top.dominant_b, Residue::W);
        assert!(top.nearest_cofactor_dist_a.is_none());
    }

    #[test]
    fn cross_cluster_candidate_cap_never_starves_tail_clusters_on_skewed_mega_handle() {
        // 1 mega-cluster (1,000,000 seqs) + 255 medium clusters (1,000 seqs each) = 1,255,000 total.
        let mut counts = Vec::with_capacity(256);
        counts.push(1_000_000u64);
        counts.extend(std::iter::repeat_n(1_000u64, 255));
        let total: u64 = counts.iter().sum();
        let n_clusters = counts.len();

        let mut allocated_sum = 0usize;
        for &c in &counts {
            let cap = compute_cross_cluster_candidate_cap(c, total, n_clusters);
            assert!(cap >= 1, "Every reconciled cluster must receive >= 1 slot");
            assert!(cap <= usize::try_from(c).unwrap_or(usize::MAX));
            allocated_sum += cap;
        }
        assert!(
            allocated_sum <= MAX_STRATIFY_METADATA_CANDIDATES,
            "Sum of per-cluster caps ({allocated_sum}) must never exceed MAX_STRATIFY_METADATA_CANDIDATES ({MAX_STRATIFY_METADATA_CANDIDATES})"
        );
    }

    #[test]
    fn evaluate_contrast_columns_breaks_equal_jsd_ties_by_g_statistic_then_q_value() {
        // 3 columns all fixed A vs W (jsd_bits == 1.0 identically):
        // - col 1 (idx 0): lower effective depth (na=2.0, nb=2.0) => smaller G
        // - col 2 (idx 1): highest effective depth (na=8.0, nb=8.0) => largest G => MUST rank #1
        // - col 3 (idx 2): medium effective depth (na=4.0, nb=4.0) => middle G => MUST rank #2
        let mut prof_a = GroupWeightedProfile {
            neff: 8.0,
            col_weights: vec![[0.0; 20]; 3],
            col_neff: vec![2.0, 8.0, 4.0],
        };
        let mut prof_b = GroupWeightedProfile {
            neff: 8.0,
            col_weights: vec![[0.0; 20]; 3],
            col_neff: vec![2.0, 8.0, 4.0],
        };
        for (c, &w) in [2.0_f64, 8.0, 4.0].iter().enumerate() {
            prof_a.col_weights[c][Residue::A as usize] = w;
            prof_b.col_weights[c][Residue::W as usize] = w;
        }
        let ref_res = [Residue::A; 3];
        let cols = evaluate_contrast_columns(&prof_a, &prof_b, &ref_res, 0.0);
        assert_eq!(cols.len(), 3);
        assert!((cols[0].jsd_bits - 1.0).abs() < 1e-5);
        assert!((cols[1].jsd_bits - 1.0).abs() < 1e-5);
        assert!((cols[2].jsd_bits - 1.0).abs() < 1e-5);
        assert_eq!(
            cols.iter().map(|c| c.col_1based).collect::<Vec<_>>(),
            vec![2, 3, 1],
            "Equal jsd_bits=1.0 columns must rank by descending Wilks g_statistic, not col_1based ASC"
        );
        assert!(cols[0].g_statistic > cols[1].g_statistic);
        assert!(cols[1].g_statistic > cols[2].g_statistic);
        assert!(cols[0].q_value <= cols[1].q_value);

        // Verify fail-closed non-finite handling on the comparator helpers directly.
        assert_eq!(
            cmp_f32_desc_finite_first(0.5, f32::NAN),
            core::cmp::Ordering::Less
        );
        assert_eq!(
            cmp_f32_desc_finite_first(f32::INFINITY, 10.0),
            core::cmp::Ordering::Greater
        );
        assert_eq!(
            cmp_f64_asc_finite_first(0.05, f64::NAN),
            core::cmp::Ordering::Less
        );
        assert_eq!(
            cmp_f64_asc_finite_first(f64::NEG_INFINITY, 0.01),
            core::cmp::Ordering::Greater
        );
    }

    struct ContrastChainSpec<'a> {
        acc: &'a str,
        sec: &'a str,
        seq_str: &'a str,
        src: pvault_core::types::StructureSource,
        res: u16,
        cofs: &'a [&'a str],
    }

    fn write_contrast_test_pvtax(
        dir: &std::path::Path,
    ) -> std::sync::Arc<pvault_storage::taxonomy::TaxPvtaxView> {
        use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};

        let taxdump_dir = dir.join("taxdump");
        std::fs::create_dir_all(&taxdump_dir).expect("mkdir");
        std::fs::write(
            taxdump_dir.join("nodes.dmp"),
            "1\t|\t1\t|\tno rank\t|\n\
             2759\t|\t1\t|\tsuperkingdom\t|\n\
             2763\t|\t2759\t|\tphylum\t|\n\
             130081\t|\t2763\t|\tspecies\t|\n\
             33090\t|\t2759\t|\tkingdom\t|\n\
             3562\t|\t33090\t|\tspecies\t|\n\
             9606\t|\t2759\t|\tspecies\t|\n",
        )
        .expect("nodes");
        std::fs::write(
            taxdump_dir.join("names.dmp"),
            "1\t|\troot\t|\t\t|\tscientific name\t|\n\
             2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
             2763\t|\tRhodophyta\t|\t\t|\tscientific name\t|\n\
             130081\t|\tGaldieria sulphuraria\t|\t\t|\tscientific name\t|\n\
             33090\t|\tViridiplantae\t|\t\t|\tscientific name\t|\n\
             3562\t|\tSpinacia oleracea\t|\t\t|\tscientific name\t|\n\
             9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n",
        )
        .expect("names");
        let pvtax_path = dir.join("tax.pvtax");
        let tax_src = TaxonomyInputSource::detect(&taxdump_dir).expect("detect");
        TaxPvtaxBuilder::build_to_file(&tax_src, &pvtax_path, "2026_01").expect("pvtax");
        std::sync::Arc::new(
            TaxPvtaxView::open(
                &pvtax_path,
                pvault_storage::format::IntegrityPolicy::VerifyAllCrc32c,
            )
            .expect("tax view"),
        )
    }

    fn write_contrast_test_p3d(
        p3d_path: &std::path::Path,
        specs: &[ContrastChainSpec<'_>],
    ) -> std::sync::Arc<
        pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    > {
        use pvault_3d::state3di::extract_3di_sequence;
        use pvault_core::types::{CanonicalSpan0, CofactorCode, ExperimentalResolution, TaxId};
        use pvault_storage::p3d::{
            LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
        };

        let mut p3d_w = StructureVaultWriter::new();
        for s in specs {
            let residues: Vec<Residue> = s
                .seq_str
                .bytes()
                .map(|b| Residue::from_ascii(b).unwrap_or(Residue::A))
                .collect();
            let ens = crate::service::tests::build_test_ensemble(&residues, 0.20).expect("ens");
            let atoms = ens.state0.reconstruct_full(&residues).expect("reconstruct");
            let states_3di = extract_3di_sequence(&atoms);
            let span = CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).expect("len"))
                .expect("span");
            p3d_w
                .add_chain(P3dChainInput {
                    accession: s.acc.to_owned(),
                    secondary_accession: Some(s.sec.to_owned()),
                    description: s.acc.to_owned(),
                    tax_id: TaxId::new(130_081),
                    residues,
                    span,
                    resolution: ExperimentalResolution::from_hundredths(s.res),
                    source: s.src,
                    col0_quality_q: if s.src.is_experimental() { 40 } else { 95 },
                    col1_worst_quality_q: if s.src.is_experimental() { 48 } else { 90 },
                    states_3di,
                    state0_frame: ens.state0,
                    variants: Vec::new(),
                    bound_cofactors: s
                        .cofs
                        .iter()
                        .map(|c| CofactorCode::from_hetatm_comp_id(c).expect("cof"))
                        .collect(),
                    cofactor_contact_positions: if s.cofs.is_empty() {
                        Vec::new()
                    } else {
                        vec![4, 8]
                    },
                })
                .expect("add chain");
        }
        p3d_w.finish(p3d_path).expect("p3d");
        std::sync::Arc::new(
            StructureVaultReader::open(LocalP3dMmapStorage::open(p3d_path).expect("p3d"))
                .expect("p3d reader"),
        )
    }

    fn build_contrast_3d_tax_fixture(dir: &std::path::Path) -> VaultService<LocalMmapStorage> {
        use pvault_core::types::StructureSource;
        use std::sync::Arc;

        let pvault_path = dir.join("contrast_3d.pvault");
        let p3d_path = dir.join("contrast_3d.p3d");
        let tax_view = write_contrast_test_pvtax(dir);

        let seq_a = "MKVLCAIIVGKLTGVDACDE";
        let seq_b = "MKVLWAIIVGKLTGVDACDE";
        let sto = format!(
            "# STOCKHOLM 1.0\n\
             #=GF ID RubiscoContrast\n\
             #=GF AC PF00016.1\n\
             #=GS B0YPN8 OS Galdieria sulphuraria (OX=130081)\n\
             #=GS O98949 OS Galdieria sulphuraria (OX=130081)\n\
             #=GS P00875 OS Spinacia oleracea (OX=3562)\n\
             #=GS P00876 OS Spinacia oleracea (OX=3562)\n\
             B0YPN8 {seq_a}\n\
             O98949 {seq_a}\n\
             P00875 {seq_b}\n\
             P00876 {seq_b}\n\
             //\n"
        );
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("parse");
        writer.finish(&pvault_path).expect("finish");

        let specs = [
            ContrastChainSpec {
                acc: "AF-B0YPN8-F1",
                sec: "B0YPN8",
                seq_str: seq_a,
                src: StructureSource::AfdbSwissProt,
                res: 0,
                cofs: &[],
            },
            ContrastChainSpec {
                acc: "1BWV_A",
                sec: "O98949",
                seq_str: seq_a,
                src: StructureSource::WwPdb,
                res: 240,
                cofs: &["MG"],
            },
            ContrastChainSpec {
                acc: "8RUC_A",
                sec: "P00875",
                seq_str: seq_b,
                src: StructureSource::WwPdb,
                res: 160,
                cofs: &["MG"],
            },
        ];
        let p3d_reader = write_contrast_test_p3d(&p3d_path, &specs);
        let reader = Arc::new(
            crate::reader::VaultReader::open(LocalMmapStorage::open(&pvault_path).expect("open"))
                .expect("reader")
                .with_taxonomy(tax_view),
        );
        VaultService::new(reader).with_structure_vault(p3d_reader)
    }

    #[test]
    fn single_cluster_contrast_selects_best_holo_3d_in_union_and_emits_internal_tax_hint() {
        let dir = tempfile::tempdir().expect("tempdir");
        let svc = build_contrast_3d_tax_fixture(dir.path());

        let bm_a = RoaringBitmap::from_iter([0u32, 1u32]);
        let bm_b = RoaringBitmap::from_iter([2u32, 3u32]);
        let outcome = svc
            .contrast_single_cluster_with_full_sdps(&SingleClusterContrastRequest {
                selector: ClusterSelector::ById(ClusterId::ZERO),
                group_a_seqs: &bm_a,
                group_b_seqs: &bm_b,
                group_a_label: "clade = 2763",
                group_b_label: "clade = 33090",
                params: ContrastCladesParams::default(),
            })
            .expect("contrast");
        assert_eq!(
            outcome.report.spatial_3d.structure_accession.as_deref(),
            Some("8RUC_A")
        );
        assert_eq!(
            outcome.report.spatial_3d.cofactor_status,
            ContrastCofactorStatus::Computed
        );
        assert_eq!(
            outcome.report.spatial_3d.bound_cofactors,
            vec!["MG".to_owned()]
        );
        assert!(outcome.report.top_sdps[0].nearest_cofactor_dist_a.is_some());

        // Empty Group A with internal node `tax_id = 2763` appends clade=2763 hint.
        let empty = RoaringBitmap::new();
        let err_internal = svc
            .contrast_single_cluster_with_full_sdps(&SingleClusterContrastRequest {
                selector: ClusterSelector::ById(ClusterId::ZERO),
                group_a_seqs: &empty,
                group_b_seqs: &bm_b,
                group_a_label: "tax_id = 2763",
                group_b_label: "clade = 33090",
                params: ContrastCladesParams::default(),
            })
            .expect_err("empty group A");
        let msg_internal = err_internal.to_string();
        assert!(
            msg_internal.contains("TaxID 2763 (Rhodophyta)")
                && msg_internal.contains("use clade=2763 instead of tax_id=2763"),
            "Expected internal-node clade hint in error: {msg_internal}"
        );

        // Empty Group A with leaf species `tax_id = 9606` must NOT emit internal-node hint.
        let err_leaf = svc
            .contrast_single_cluster_with_full_sdps(&SingleClusterContrastRequest {
                selector: ClusterSelector::ById(ClusterId::ZERO),
                group_a_seqs: &empty,
                group_b_seqs: &bm_b,
                group_a_label: "tax_id = 9606",
                group_b_label: "clade = 33090",
                params: ContrastCladesParams::default(),
            })
            .expect_err("empty leaf group A");
        assert!(
            !err_leaf.to_string().contains("internal taxonomy node"),
            "Species node 9606 must not trigger internal-node hint: {err_leaf}"
        );
    }
}
