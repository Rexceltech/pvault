//! Filtered, Column-Sliced, and Query-Projected `.a3m` MSA Export (`pvault_query::reader::export`).

use crate::colabfold::count_observed_a3m_match_cols;
use crate::dsl::ast::{CanonicalFilterField, FieldPredicate, FilterExpr};
use crate::dsl::optimizer::OptimizerUniverseScope;
use crate::prosite::PrositePattern;
use crate::reader::lookup::{ColumnConstraint, VaultLookupExt};
use crate::reader::search::VaultSearchExt;
use crate::reader::{CentroidProfile, ClusterFacetFilter, TransitiveQueryContext, VaultReader};
use pvault_codec::delta_codec::{
    DeltaDecodeContext, decode_record_to_a3m_sliced_with_lut_into,
    decode_record_to_a3m_with_lut_into, decode_record_to_centroid_columns_with_lut_into,
};
use pvault_core::search::{
    CompositionBiasMode, ScoringMode, SeqAlignmentOptions, align_query_to_centroid,
    align_query_to_centroid_with_seq_options, with_tls_aligner_scratch,
};
use pvault_core::types::{
    CentroidColSpan0, ClusterId, ClusterMemberRole, EmittedRowSpan, Percentage, PercentageRange,
    QueryColSpan0, RawClusterMeta, Residue, SeqId,
};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::num::{NonZeroU8, NonZeroU16, NonZeroU32};

pub use pvault_storage::reader::ClusterSelector;

/// Selects between direct centroid-anchored MSA decoding and transitive query-anchored projection.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MsaProjectionMode<'a> {
    CentroidAnchored {
        cols: Option<CentroidColSpan0>,
    },
    QueryProjected {
        query: &'a [Residue],
        cols: Option<QueryColSpan0>,
    },
}

impl Default for MsaProjectionMode<'_> {
    #[inline]
    fn default() -> Self {
        Self::CentroidAnchored { cols: None }
    }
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

/// Closed MSA pooling strategy ADT (`INV-V40-POOLING-ORDER-3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MsaPoolingStrategy {
    /// Retain the unpruned homolog pool verbatim (used when `N_raw <= 512`).
    RawFullPool,
    /// Custom `hhfilter -diff`-inspired (Söding HH-suite) tile-coverage-balanced diversity
    /// compression operating strictly on homolog-only rows (`rows 1..N_raw`).
    HhfilterTileBalanced {
        max_id: Percentage,
        target_depth: NonZeroU16,
        tile_len: NonZeroU16,
    },
}

impl MsaPoolingStrategy {
    /// Canonical `PVVSHD04` / `EvoTowerV4` compression strategy: `<90%` pairwise ID, `512` target
    /// depth, `32`-aa non-overlapping tiles (`INV-V40-POOLING-ORDER-3`).
    #[inline]
    #[must_use]
    pub const fn v4_default() -> Self {
        let max_id = match Percentage::new(90) {
            Some(p) => p,
            None => Percentage::FULL,
        };
        let target_depth = match NonZeroU16::new(512) {
            Some(d) => d,
            None => NonZeroU16::MIN,
        };
        let tile_len = match NonZeroU16::new(32) {
            Some(t) => t,
            None => NonZeroU16::MIN,
        };
        Self::HhfilterTileBalanced {
            max_id,
            target_depth,
            tile_len,
        }
    }
}

/// Computes an order-invariant 64-bit FNV-1a digest strictly over `n_homologs` aligned homolog
/// rows (`homolog_msa[0..n_homologs * l_cols]`, NEVER reading anchor Row 0; `INV-V40-SHARD-V4-2`).
#[must_use]
pub fn compute_homolog_pool_digest(homolog_msa: &[u8], n_homologs: usize, l_cols: usize) -> u64 {
    if n_homologs == 0 || l_cols == 0 || n_homologs.checked_mul(l_cols) != Some(homolog_msa.len()) {
        return 0;
    }
    let mut row_hashes = Vec::with_capacity(n_homologs);
    for r in 0..n_homologs {
        let row = &homolog_msa[r * l_cols..(r + 1) * l_cols];
        row_hashes.push(pvault_core::hash::Fnv1a64::hash_bytes(row));
    }
    row_hashes.sort_unstable();
    let mut hasher = pvault_core::hash::Fnv1a64::new();
    hasher.update_u64_le(n_homologs as u64);
    hasher.update_u64_le(l_cols as u64);
    for h in row_hashes {
        hasher.update_u64_le(h);
    }
    hasher.finish()
}

/// Computes permutation-invariant, zero-division-guarded Henikoff & Henikoff (1994) position-based
/// sequence weights normalized to `sum_s w_s == 1.0` in `f64` over a flat canonical row-major MSA
/// (`0..20` = AA, `>= 20` = gap).
#[must_use]
pub fn compute_henikoff_weights(flat_msa: &[u8], n_rows: usize, l_cols: usize) -> Vec<f64> {
    const CANON_AA: usize = 20;
    if n_rows == 0 || n_rows.checked_mul(l_cols) != Some(flat_msa.len()) {
        return Vec::new();
    }
    if n_rows == 1 {
        return vec![1.0];
    }
    if l_cols == 0 {
        let uniform = 1.0 / (n_rows as f64);
        return vec![uniform; n_rows];
    }

    let mut col_counts = vec![0u32; l_cols.saturating_mul(CANON_AA)];
    let mut col_distinct = vec![0u32; l_cols];
    let mut row_canon_len = vec![0u32; n_rows];

    for (r, canon_slot) in row_canon_len.iter_mut().enumerate().take(n_rows) {
        let row = &flat_msa[r * l_cols..(r + 1) * l_cols];
        let mut canon = 0u32;
        for (col, &code) in row.iter().enumerate() {
            let aa = usize::from(code);
            if aa < CANON_AA {
                canon = canon.saturating_add(1);
                let slot = col * CANON_AA + aa;
                if col_counts[slot] == 0 {
                    col_distinct[col] = col_distinct[col].saturating_add(1);
                }
                col_counts[slot] = col_counts[slot].saturating_add(1);
            }
        }
        *canon_slot = canon;
    }

    let mut weights = vec![0.0f64; n_rows];
    let mut total_w = 0.0f64;
    for r in 0..n_rows {
        let l_s = row_canon_len[r];
        if l_s == 0 {
            continue;
        }
        let row = &flat_msa[r * l_cols..(r + 1) * l_cols];
        let mut sum_inv = 0.0f64;
        for (col, &code) in row.iter().enumerate() {
            let aa = usize::from(code);
            if aa < CANON_AA {
                let r_i = f64::from(col_distinct[col]);
                let n_ia = f64::from(col_counts[col * CANON_AA + aa]);
                let denom = r_i * n_ia;
                if denom > 0.0 {
                    sum_inv += 1.0 / denom;
                }
            }
        }
        let w = sum_inv / f64::from(l_s);
        if w.is_finite() && w > 0.0 {
            weights[r] = w;
            total_w += w;
        }
    }

    if total_w > 0.0 && total_w.is_finite() {
        let inv_total = 1.0 / total_w;
        for w in &mut weights {
            *w *= inv_total;
        }
    } else {
        let uniform = 1.0 / (n_rows as f64);
        weights.fill(uniform);
    }
    weights
}

struct TilePoolMetadata {
    n_tiles: usize,
    tile_has: Vec<u8>,
    row_cov_frac: Vec<f64>,
    row_tie_keys: Vec<u64>,
}

fn build_tile_pool_metadata(
    homolog_msa: &[u8],
    n_homologs: usize,
    l_cols: usize,
    tile_w: usize,
) -> TilePoolMetadata {
    let gap = pvault_core::epistasis::FLAT_MSA_GAP_BYTE;
    let pool_digest = compute_homolog_pool_digest(homolog_msa, n_homologs, l_cols);
    let n_tiles = l_cols.div_ceil(tile_w).max(1);
    let mut tile_has = vec![0u8; n_homologs * n_tiles];
    let mut row_cov_frac = vec![0.0f64; n_homologs];
    let mut row_tie_keys = vec![0u64; n_homologs];
    let inv_l = 1.0 / (l_cols as f64);

    for r in 0..n_homologs {
        let row = &homolog_msa[r * l_cols..(r + 1) * l_cols];
        let mut total_ng = 0usize;
        for t in 0..n_tiles {
            let s = t * tile_w;
            let e = (s + tile_w).min(l_cols);
            let t_len = e - s;
            let ng = row[s..e].iter().filter(|&&b| b < gap).count();
            total_ng += ng;
            if ng.saturating_mul(4) >= t_len {
                tile_has[r * n_tiles + t] = 1;
            }
        }
        row_cov_frac[r] = (total_ng as f64) * inv_l;
        let rh = pvault_core::hash::Fnv1a64::hash_bytes(row);
        row_tie_keys[r] = pvault_core::hash::splitmix64(pool_digest ^ rh);
    }

    TilePoolMetadata {
        n_tiles,
        tile_has,
        row_cov_frac,
        row_tie_keys,
    }
}

fn suppress_redundant_neighbors(
    homolog_msa: &[u8],
    n_homologs: usize,
    l_cols: usize,
    chosen: usize,
    max_id_pct: u64,
    available: &[bool],
    suppressed: &mut [bool],
) {
    let gap = pvault_core::epistasis::FLAT_MSA_GAP_BYTE;
    let chosen_row = &homolog_msa[chosen * l_cols..(chosen + 1) * l_cols];
    for j in 0..n_homologs {
        if !available[j] || suppressed[j] {
            continue;
        }
        let cand_row = &homolog_msa[j * l_cols..(j + 1) * l_cols];
        let (mismatches, shared) =
            pvault_core::simd::count_pairwise_mismatches_and_shared(chosen_row, cand_row, gap);
        if shared >= 10 {
            let matches = u64::from(shared.saturating_sub(mismatches));
            if matches.saturating_mul(100) >= max_id_pct.saturating_mul(u64::from(shared)) {
                suppressed[j] = true;
            }
        }
    }
}

/// Custom `hhfilter -diff`-inspired (Söding HH-suite) tile-coverage-balanced diversity selection
/// operating strictly on **homolog-only** rows (`homolog_msa` = `n_homologs × l_cols`, Row 0 already
/// stripped) with deterministic tie-breaking seeded strictly by [`compute_homolog_pool_digest`]
/// (NEVER anchor `seq_hash64`; `INV-V40-POOLING-ORDER-3`, `INV-V40-SHARD-V4-2`).
///
/// Returns selected 0-based row indices into `homolog_msa` (`len <= target_depth`).
#[must_use]
pub fn hhfilter_diff_tile_balanced_select(
    homolog_msa: &[u8],
    n_homologs: usize,
    l_cols: usize,
    strategy: MsaPoolingStrategy,
) -> Vec<usize> {
    if n_homologs == 0 || n_homologs.checked_mul(l_cols) != Some(homolog_msa.len()) {
        return Vec::new();
    }
    let (max_id_pct, target_depth, tile_w) = match strategy {
        MsaPoolingStrategy::RawFullPool => return (0..n_homologs).collect(),
        MsaPoolingStrategy::HhfilterTileBalanced {
            max_id,
            target_depth,
            tile_len,
        } => (
            u64::from(max_id.get()),
            usize::from(target_depth.get()),
            usize::from(tile_len.get()).max(1),
        ),
    };
    if l_cols == 0 || n_homologs <= target_depth {
        return (0..n_homologs).collect();
    }

    let meta = build_tile_pool_metadata(homolog_msa, n_homologs, l_cols, tile_w);
    let cap = n_homologs.min(target_depth);
    let diff_per_col = ((target_depth / 4).max(16)) as f64;
    let mut selected = Vec::with_capacity(cap);
    let mut available = vec![true; n_homologs];
    let mut suppressed = vec![false; n_homologs];
    let mut tile_counts = vec![0.0f64; meta.n_tiles];
    let mut deficit = vec![0.0f64; meta.n_tiles];

    while selected.len() < cap {
        let use_suppressed_fallback = !(0..n_homologs).any(|r| available[r] && !suppressed[r]);
        for t in 0..meta.n_tiles {
            let base = 1.0 / (1.0 + tile_counts[t]);
            deficit[t] = if tile_counts[t] < diff_per_col {
                base * 4.0
            } else {
                base
            };
        }

        let mut best_row: Option<usize> = None;
        let mut best_gain = f64::NEG_INFINITY;
        let mut best_tie = u64::MAX;
        for r in 0..n_homologs {
            if !available[r] || (!use_suppressed_fallback && suppressed[r]) {
                continue;
            }
            let th_row = &meta.tile_has[r * meta.n_tiles..(r + 1) * meta.n_tiles];
            let mut gain = 1e-4 * meta.row_cov_frac[r];
            for (t, &has_t) in th_row.iter().enumerate() {
                if has_t != 0 {
                    gain += deficit[t];
                }
            }
            let tie = meta.row_tie_keys[r];
            let better = match best_row {
                None => true,
                Some(_) if (gain - best_gain).abs() > 1e-12 => gain > best_gain,
                Some(_) if tie != best_tie => tie < best_tie,
                Some(prev_r) => {
                    homolog_msa[r * l_cols..(r + 1) * l_cols]
                        < homolog_msa[prev_r * l_cols..(prev_r + 1) * l_cols]
                }
            };
            if better {
                best_row = Some(r);
                best_gain = gain;
                best_tie = tie;
            }
        }

        let Some(chosen) = best_row else {
            break;
        };
        selected.push(chosen);
        available[chosen] = false;
        let th_chosen = &meta.tile_has[chosen * meta.n_tiles..(chosen + 1) * meta.n_tiles];
        for (cnt, &has_t) in tile_counts.iter_mut().zip(th_chosen.iter()) {
            if has_t != 0 {
                *cnt += 1.0;
            }
        }
        if max_id_pct < 100 && !use_suppressed_fallback {
            suppress_redundant_neighbors(
                homolog_msa,
                n_homologs,
                l_cols,
                chosen,
                max_id_pct,
                &available,
                &mut suppressed,
            );
        }
    }
    selected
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
    pub max_rows: Option<NonZeroU32>,
    pub header_format: MsaHeaderFormat,
}

impl Default for MsaExportQuery<'_> {
    fn default() -> Self {
        Self {
            cluster_id: ClusterId::ZERO,
            mode: MsaProjectionMode::default(),
            filter: ClusterFacetFilter::default(),
            prosite_pattern: None,
            sdp_constraints: &[],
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
        simdutf8::basic::from_utf8(&self.a3m_ascii).unwrap_or("")
    }
}

/// Zero-allocation row descriptor pointing into an [`A3mChunkSlab::buf`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExportedA3mRowSpan {
    pub seq_id: Option<SeqId>,
    pub header_start: u32,
    pub header_len: u16,
    pub seq_start: u32,
    pub seq_len: u32,
}

/// Contiguous per-Rayon-chunk `.a3m` slab holding all headers and sequences in one `Vec<u8>`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct A3mChunkSlab {
    pub rows: Vec<ExportedA3mRowSpan>,
    pub buf: Vec<u8>,
}

impl A3mChunkSlab {
    #[inline]
    #[must_use]
    pub fn row_header(&self, span: &ExportedA3mRowSpan) -> &str {
        let start = span.header_start as usize;
        let end = start + usize::from(span.header_len);
        std::str::from_utf8(&self.buf[start..end]).unwrap_or("")
    }

    #[inline]
    #[must_use]
    pub fn row_seq(&self, span: &ExportedA3mRowSpan) -> &[u8] {
        let start = span.seq_start as usize;
        let end = start + (span.seq_len as usize);
        &self.buf[start..end]
    }

    #[inline]
    pub(crate) fn push_checked_span(
        &mut self,
        seq_id: Option<SeqId>,
        header_start: usize,
        header_len: usize,
        seq_start: usize,
        seq_len: usize,
    ) -> anyhow::Result<()> {
        let header_start = u32::try_from(header_start)
            .map_err(|_| anyhow::anyhow!("A3M chunk slab header_start exceeds u32::MAX"))?;
        let header_len = u16::try_from(header_len)
            .map_err(|_| anyhow::anyhow!("A3M header length {header_len} exceeds u16::MAX"))?;
        let seq_start = u32::try_from(seq_start)
            .map_err(|_| anyhow::anyhow!("A3M chunk slab seq_start exceeds u32::MAX"))?;
        let seq_len = u32::try_from(seq_len)
            .map_err(|_| anyhow::anyhow!("A3M sequence length {seq_len} exceeds u32::MAX"))?;
        self.rows.push(ExportedA3mRowSpan {
            seq_id,
            header_start,
            header_len,
            seq_start,
            seq_len,
        });
        Ok(())
    }

    #[inline]
    pub fn push_row_slices(
        &mut self,
        seq_id: Option<SeqId>,
        header: &[u8],
        seq: &[u8],
    ) -> anyhow::Result<()> {
        let header_start = self.buf.len();
        self.buf.extend_from_slice(header);
        let seq_start = self.buf.len();
        self.buf.extend_from_slice(seq);
        self.push_checked_span(seq_id, header_start, header.len(), seq_start, seq.len())
    }
}

/// Chunked zero-per-row-allocation `.a3m` export result produced by
/// [`VaultExportExt::export_cluster_a3m_slab`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExportedA3mSlab {
    pub chunks: Vec<A3mChunkSlab>,
    pub total_rows: usize,
}

impl ExportedA3mSlab {
    #[inline]
    #[must_use]
    pub fn from_single_chunk(chunk: A3mChunkSlab) -> Self {
        let total_rows = chunk.rows.len();
        if total_rows == 0 {
            Self::default()
        } else {
            Self {
                chunks: vec![chunk],
                total_rows,
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.total_rows
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.total_rows == 0
    }

    /// Counts strictly cluster-member rows (`row.seq_id.is_some()`), excluding any synthetic
    /// `>query` Row 0 emitted in `MsaProjectionMode::QueryProjected` (`INV-G8-MSA-MEMBER-CONSERVATION`).
    #[must_use]
    pub fn member_row_count(&self) -> usize {
        self.chunks
            .iter()
            .flat_map(|c| c.rows.iter())
            .filter(|r| r.seq_id.is_some())
            .count()
    }

    #[inline]
    pub fn iter_rows(&self) -> impl Iterator<Item = (&ExportedA3mRowSpan, &str, &[u8])> {
        self.chunks.iter().flat_map(|chunk| {
            chunk
                .rows
                .iter()
                .map(|span| (span, chunk.row_header(span), chunk.row_seq(span)))
        })
    }

    #[inline]
    pub fn extend_from_slab(&mut self, mut other: Self) {
        self.total_rows = self.total_rows.saturating_add(other.total_rows);
        self.chunks.append(&mut other.chunks);
    }

    pub fn truncate_rows(&mut self, max_rows: usize) {
        if self.total_rows <= max_rows {
            return;
        }
        let mut remaining = max_rows;
        let mut keep_chunks = 0usize;
        for chunk in &mut self.chunks {
            if remaining == 0 {
                break;
            }
            if chunk.rows.len() > remaining {
                chunk.rows.truncate(remaining);
                remaining = 0;
            } else {
                remaining -= chunk.rows.len();
            }
            keep_chunks += 1;
        }
        self.chunks.truncate(keep_chunks);
        self.total_rows = max_rows;
    }

    /// Serializes all rows in `self` in standard `>{header}\n{seq}\n` `.a3m` format into `out`.
    pub fn write_a3m_bytes_into(&self, prov_comment: Option<&str>, out: &mut Vec<u8>) {
        let approx_bytes: usize = self
            .chunks
            .iter()
            .map(|c| c.buf.len() + c.rows.len() * 3)
            .sum();
        out.reserve(approx_bytes + prov_comment.map_or(0, |c| c.len() + 4));
        if let Some(comment) = prov_comment {
            let trimmed = comment.trim_end_matches(['\r', '\n']);
            if !trimmed.is_empty() {
                if !trimmed.starts_with('#') {
                    out.extend_from_slice(b"# ");
                }
                out.extend_from_slice(trimmed.as_bytes());
                out.push(b'\n');
            }
        }
        for chunk in &self.chunks {
            for span in &chunk.rows {
                let h_start = span.header_start as usize;
                let h_end = h_start + usize::from(span.header_len);
                let s_start = span.seq_start as usize;
                let s_end = s_start + (span.seq_len as usize);
                out.push(b'>');
                out.extend_from_slice(&chunk.buf[h_start..h_end]);
                out.push(b'\n');
                out.extend_from_slice(&chunk.buf[s_start..s_end]);
                out.push(b'\n');
            }
        }
    }
}

/// Serializes an [`ExportedA3mSlab`] into a contiguous `.a3m` byte buffer with optional `#` header.
#[must_use]
pub fn format_exported_a3m_slab_bytes(
    slab: &ExportedA3mSlab,
    prov_comment: Option<&str>,
) -> Vec<u8> {
    let mut out = Vec::new();
    slab.write_a3m_bytes_into(prov_comment, &mut out);
    out
}

/// Bundled cluster block context eliminating `#[allow(clippy::too_many_arguments)]` in `.a3m` export.
pub struct ClusterBlockContext<'a> {
    pub cluster_id: ClusterId,
    pub meta: &'a RawClusterMeta,
    pub profile: &'a CentroidProfile,
    pub block_bytes: &'a [u8],
    pub candidate_raw_ids: &'a [u32],
}

#[inline]
fn write_u32_ascii_digits(mut val: u32, buf: &mut [u8], mut pos: usize) -> usize {
    if val == 0 {
        buf[pos] = b'0';
        return pos + 1;
    }
    let start = pos;
    while val > 0 {
        buf[pos] = b'0' + (val % 10) as u8;
        val /= 10;
        pos += 1;
    }
    buf[start..pos].reverse();
    pos
}

#[inline]
pub(crate) fn write_ordinal_seq_header_into(
    raw_id: u32,
    centroid_len: Option<u16>,
    out: &mut Vec<u8>,
) {
    let mut buf = [0u8; 32];
    buf[0..4].copy_from_slice(b"seq_");
    let mut pos = write_u32_ascii_digits(raw_id, &mut buf, 4);
    if let Some(clen) = centroid_len {
        buf[pos..pos + 3].copy_from_slice(b"/1-");
        pos = write_u32_ascii_digits(u32::from(clen), &mut buf, pos + 3);
    }
    out.extend_from_slice(&buf[..pos]);
}

fn format_ordinal_seq_header(raw_id: u32, centroid_len: Option<u16>) -> String {
    let mut out = Vec::with_capacity(24);
    write_ordinal_seq_header_into(raw_id, centroid_len, &mut out);
    String::from_utf8(out).unwrap_or_default()
}

#[inline]
fn parse_trailing_1based_span(acc: &str) -> Option<(&str, u32, u32)> {
    let slash_idx = acc.rfind('/')?;
    let stem = &acc[..slash_idx];
    if stem.is_empty() {
        return None;
    }
    let span_str = &acc[slash_idx + 1..];
    let (s_str, e_str) = span_str.split_once('-')?;
    if s_str.is_empty()
        || e_str.is_empty()
        || !s_str.bytes().all(|b| b.is_ascii_digit())
        || !e_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let s0 = s_str.parse::<u32>().ok()?;
    let e0 = e_str.parse::<u32>().ok()?;
    (s0 >= 1 && s0 <= e0).then_some((stem, s0, e0))
}

#[inline]
#[must_use]
pub fn format_accession_with_emitted_span(
    acc: &str,
    seq_len: u16,
    row_span: EmittedRowSpan,
) -> String {
    if row_span.emitted_non_gap_len == 0
        || (row_span.member_start_1based == 1 && row_span.emitted_non_gap_len == seq_len)
    {
        return acc.to_owned();
    }
    let s_rel = u32::from(row_span.member_start_1based.max(1));
    let e_rel = s_rel + u32::from(row_span.emitted_non_gap_len) - 1;
    if let Some((stem, s0, _)) = parse_trailing_1based_span(acc) {
        let rebased_s = s0.saturating_add(s_rel - 1);
        let rebased_e = s0.saturating_add(e_rel - 1);
        format!("{stem}/{rebased_s}-{rebased_e}")
    } else {
        format!("{acc}/{s_rel}-{e_rel}")
    }
}

/// Transparent per-stage cluster-member drop accounting emitted by
/// [`VaultExportExt::export_cluster_a3m_subsampled_slab_with_stats`] (`INV-G8-MSA-MEMBER-CONSERVATION`).
///
/// Upholds `written_member_count + dropped_count == cluster_member_count` across both
/// `CentroidAnchored` and `QueryProjected` modes by counting strictly cluster-member rows
/// (`seq_id.is_some()`, excluding synthetic `>query` Row 0).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MsaExportDropStats {
    pub cluster_member_count: u32,
    pub after_filter_count: u32,
    pub after_pool_cap_count: u32,
    pub written_member_count: u32,
    pub dropped_count: u32,
    pub drop_reason: Option<String>,
}

/// Closed 1-byte strong Kleene 3-valued truth domain (`size_of::<Option<KleeneTruth>>() == 1`)
/// for zero-reingest export-time `WHERE cov` re-verification (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum KleeneTruth {
    KnownFalse = 1,
    KnownTrue = 2,
    Unknown = 3,
}

const _: () = assert!(core::mem::size_of::<Option<KleeneTruth>>() == 1);

impl KleeneTruth {
    #[inline]
    const fn from_bool(b: bool) -> Self {
        if b { Self::KnownTrue } else { Self::KnownFalse }
    }

    #[inline]
    const fn not(self) -> Self {
        match self {
            Self::KnownFalse => Self::KnownTrue,
            Self::KnownTrue => Self::KnownFalse,
            Self::Unknown => Self::Unknown,
        }
    }

    #[inline]
    const fn and(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::KnownFalse, _) | (_, Self::KnownFalse) => Self::KnownFalse,
            (Self::KnownTrue, Self::KnownTrue) => Self::KnownTrue,
            _ => Self::Unknown,
        }
    }

    #[inline]
    const fn or(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::KnownTrue, _) | (_, Self::KnownTrue) => Self::KnownTrue,
            (Self::KnownFalse, Self::KnownFalse) => Self::KnownFalse,
            _ => Self::Unknown,
        }
    }
}

/// Returns `true` iff `expr` references centroid-relative coverage (`cov` / `cov_to_centroid`),
/// including inside `ABS(...)` or nested boolean combinators (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
#[must_use]
pub fn filter_expr_references_cov(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::All | FilterExpr::Empty | FilterExpr::Handle(_) | FilterExpr::Bitmap(_) => {
            false
        }
        FilterExpr::Pred(p) => matches!(p, FieldPredicate::Cov(_)),
        FilterExpr::Abs(abs) => abs.canonical_field() == CanonicalFilterField::Cov,
        FilterExpr::ClustersOf(inner)
        | FilterExpr::Chain(inner)
        | FilterExpr::Protein(inner)
        | FilterExpr::Not(inner) => filter_expr_references_cov(inner),
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            children.iter().any(filter_expr_references_cov)
        }
    }
}

fn eval_filter_expr_kleene_cov(expr: &FilterExpr, canonical_cov: Percentage) -> KleeneTruth {
    match expr {
        FilterExpr::All => KleeneTruth::KnownTrue,
        FilterExpr::Empty => KleeneTruth::KnownFalse,
        FilterExpr::Pred(FieldPredicate::Cov(np)) => {
            KleeneTruth::from_bool(np.matches_ord(canonical_cov))
        }
        FilterExpr::Handle(_)
        | FilterExpr::Bitmap(_)
        | FilterExpr::ClustersOf(_)
        | FilterExpr::Chain(_)
        | FilterExpr::Protein(_)
        | FilterExpr::Pred(_) => KleeneTruth::Unknown,
        FilterExpr::Abs(abs) => {
            if abs.canonical_field() == CanonicalFilterField::Cov {
                let lowered = crate::dsl::optimizer::abs::lower_abs_predicate(
                    abs,
                    OptimizerUniverseScope::VaultSeq,
                );
                eval_filter_expr_kleene_cov(&lowered, canonical_cov)
            } else {
                KleeneTruth::Unknown
            }
        }
        FilterExpr::Not(inner) => eval_filter_expr_kleene_cov(inner, canonical_cov).not(),
        FilterExpr::And(children) => {
            let mut acc = KleeneTruth::KnownTrue;
            for child in children {
                acc = acc.and(eval_filter_expr_kleene_cov(child, canonical_cov));
                if acc == KleeneTruth::KnownFalse {
                    return KleeneTruth::KnownFalse;
                }
            }
            acc
        }
        FilterExpr::Or(children) => {
            let mut acc = KleeneTruth::KnownFalse;
            for child in children {
                acc = acc.or(eval_filter_expr_kleene_cov(child, canonical_cov));
                if acc == KleeneTruth::KnownTrue {
                    return KleeneTruth::KnownTrue;
                }
            }
            acc
        }
    }
}

/// Evaluates whether a row with canonical (`X`-excluded) centroid coverage `canonical_cov` may
/// satisfy `expr` under strong Kleene 3-valued logic (returns `false` iff provably false for all
/// possible values of non-`cov` attributes; `INV-MSA-IUPAC-X-UNOBSERVED-1`).
#[inline]
#[must_use]
pub fn filter_expr_may_match_canonical_cov(expr: &FilterExpr, canonical_cov: Percentage) -> bool {
    eval_filter_expr_kleene_cov(expr, canonical_cov) != KleeneTruth::KnownFalse
}

/// Cohesive zero-reingest canonical (`X`-excluded) centroid-coverage re-verification guard.
#[derive(Copy, Clone, Debug, Default)]
pub struct CanonicalCovReverify<'a> {
    pub where_expr: Option<&'a FilterExpr>,
    pub coverage_range: PercentageRange,
}

impl<'a> CanonicalCovReverify<'a> {
    #[inline]
    #[must_use]
    pub fn new(where_expr: Option<&'a FilterExpr>, coverage_range: PercentageRange) -> Self {
        Self {
            where_expr: where_expr.filter(|e| filter_expr_references_cov(e)),
            coverage_range,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_active(self) -> bool {
        self.where_expr.is_some()
            || self.coverage_range.min().get() > 0
            || self.coverage_range.max().get() < 100
    }

    #[inline]
    #[must_use]
    pub fn matches(self, canonical_cov: Percentage) -> bool {
        if !self.coverage_range.contains_raw(canonical_cov.get()) {
            return false;
        }
        self.where_expr
            .is_none_or(|e| filter_expr_may_match_canonical_cov(e, canonical_cov))
    }
}

#[inline]
fn canonical_cov_pct_from_observed(observed_cols: usize, centroid_len: usize) -> Percentage {
    if centroid_len == 0 {
        return Percentage::FULL;
    }
    let raw =
        u8::try_from((observed_cols.saturating_mul(100) / centroid_len).min(100)).unwrap_or(100);
    Percentage::clamped(raw)
}

fn compute_member_canonical_cov_to_centroid_in_block(
    view: &pvault_storage::format::PinnedIndexView<'_>,
    tables: &pvault_codec::tables::FrozenStaticCdfTables,
    luts: &pvault_codec::tables::StaticDecodeLutTables,
    ctx: &ClusterBlockContext<'_>,
    seq_id: SeqId,
    scratch: &mut Vec<u8>,
) -> anyhow::Result<Percentage> {
    let c_len = ctx.profile.residues.len();
    let Some((entry, role)) = view.resolve_cluster_member(ctx.cluster_id, ctx.meta, seq_id) else {
        anyhow::bail!("SeqId {} out of bounds", seq_id.get());
    };
    match role {
        ClusterMemberRole::Centroid => {
            let obs = ctx
                .profile
                .residues
                .iter()
                .filter(|&&r| r != Residue::X)
                .count();
            Ok(canonical_cov_pct_from_observed(obs, c_len))
        }
        ClusterMemberRole::DeltaRecord { .. } => {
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
            scratch.clear();
            let _ = decode_record_to_a3m_with_lut_into(&dctx, rec, entry.seq_len, scratch)?;
            let obs = count_observed_a3m_match_cols(scratch);
            Ok(canonical_cov_pct_from_observed(obs, c_len))
        }
    }
}

fn filter_cluster_candidate_ids_by_canonical_cov<S: VaultStorage>(
    reader: &VaultReader<S>,
    ctx: &ClusterBlockContext<'_>,
    cov_reverify: CanonicalCovReverify<'_>,
) -> anyhow::Result<Vec<u32>> {
    if !cov_reverify.is_active() || ctx.candidate_raw_ids.is_empty() {
        return Ok(ctx.candidate_raw_ids.to_vec());
    }
    let view = reader.index_view();
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();
    let c_len = ctx.profile.residues.len();
    let min_grain = pvault_storage::config::PvaultResourceConfig::global()
        .query
        .rayon_grain_for_centroid_len(c_len)
        .max(32);

    let chunks: Vec<Vec<u32>> = ctx
        .candidate_raw_ids
        .par_chunks(min_grain)
        .map(|chunk_ids| {
            let mut kept = Vec::with_capacity(chunk_ids.len());
            let mut scratch = Vec::with_capacity(c_len + 32);
            for &raw_id in chunk_ids {
                let seq_id =
                    SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
                let cov = compute_member_canonical_cov_to_centroid_in_block(
                    &view,
                    tables,
                    luts,
                    ctx,
                    seq_id,
                    &mut scratch,
                )?;
                if cov_reverify.matches(cov) {
                    kept.push(raw_id);
                }
            }
            Ok(kept)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for c in chunks {
        out.extend(c);
    }
    Ok(out)
}

/// Batch-verifies canonical (`X`-excluded) owning-cluster `cov_to_centroid` across arbitrary
/// `seq_ids`, grouping by owning `ClusterId` so each cluster centroid and delta block is fetched
/// at most once (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
pub(crate) fn filter_seq_ids_by_canonical_cov_to_centroid<S: VaultStorage>(
    reader: &VaultReader<S>,
    seq_ids: &[SeqId],
    cov_reverify: CanonicalCovReverify<'_>,
) -> anyhow::Result<RoaringBitmap> {
    if seq_ids.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    if !cov_reverify.is_active() {
        return Ok(seq_ids.iter().map(|s| s.get()).collect());
    }
    let view = reader.index_view();
    let mut by_cluster: std::collections::BTreeMap<u32, Vec<u32>> =
        std::collections::BTreeMap::new();
    for &sid in seq_ids {
        if let Some(cid) = view.cluster_id_for_seq(sid) {
            by_cluster.entry(cid.get()).or_default().push(sid.get());
        }
    }
    for ids in by_cluster.values_mut() {
        ids.sort_unstable();
        ids.dedup();
    }

    let mut passing = RoaringBitmap::new();
    for (raw_cid, raw_ids) in by_cluster {
        let Some(cid) = ClusterId::new(raw_cid) else {
            continue;
        };
        let Some(meta) = view.cluster_meta(cid) else {
            continue;
        };
        let profile = reader.unpack_centroid_profile(cid)?;
        let only_centroid = raw_ids.len() == 1 && raw_ids[0] == meta.first_seq_id;
        let block_bytes = if only_centroid {
            bytes::Bytes::new()
        } else {
            let extent = meta
                .delta_extent()
                .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
            reader.storage().fetch_extent(extent)?
        };
        let ctx = ClusterBlockContext {
            cluster_id: cid,
            meta: &meta,
            profile: &profile,
            block_bytes: &block_bytes,
            candidate_raw_ids: &raw_ids,
        };
        for raw_id in filter_cluster_candidate_ids_by_canonical_cov(reader, &ctx, cov_reverify)? {
            passing.insert(raw_id);
        }
    }
    Ok(passing)
}

#[derive(Copy, Clone, Debug)]
struct MsaExportStageCounts {
    cluster_members: u32,
    after_filter: u32,
    after_pool_cap: u32,
    after_cov_reverify: u32,
    after_post_cov_cap: u32,
    after_subclade: u32,
    decoded_members: u32,
    written_members: u32,
}

fn push_subsampling_drop_part(
    parts: &mut Vec<String>,
    subsampling: MsaSubsamplingMode,
    sub_dropped: u32,
) {
    if sub_dropped == 0 {
        return;
    }
    match subsampling {
        MsaSubsamplingMode::MaxDiversityHhfilter {
            max_seq_identity,
            target_depth,
        } => {
            parts.push(format!(
                "hhfilter_dedup_and_max_sequences(id<={}%, max_sequences={}, -{})",
                max_seq_identity.get(),
                target_depth.get(),
                sub_dropped
            ));
        }
        MsaSubsamplingMode::SubCladeAfCluster {
            num_subclades,
            target_clade_idx,
        } => {
            parts.push(format!(
                "subclade_afcluster(clade={}/{}, -{})",
                target_clade_idx,
                num_subclades.get(),
                sub_dropped
            ));
        }
        MsaSubsamplingMode::TopIdentity => {
            parts.push(format!("max_sequences(-{sub_dropped})"));
        }
    }
}

impl MsaExportDropStats {
    fn from_counts(
        counts: MsaExportStageCounts,
        subsampling: MsaSubsamplingMode,
        max_rows: Option<NonZeroU32>,
    ) -> Self {
        let dropped_count = counts
            .cluster_members
            .saturating_sub(counts.written_members);
        if dropped_count == 0 {
            return Self {
                cluster_member_count: counts.cluster_members,
                after_filter_count: counts.after_filter,
                after_pool_cap_count: counts.after_pool_cap,
                written_member_count: counts.written_members,
                dropped_count: 0,
                drop_reason: None,
            };
        }

        let mut parts: Vec<String> = Vec::with_capacity(6);
        let filter_dropped = counts.cluster_members.saturating_sub(counts.after_filter);
        if filter_dropped > 0 {
            parts.push(format!("where_or_constraint_filter(-{filter_dropped})"));
        }
        let cov_reverify_dropped = counts
            .after_pool_cap
            .saturating_sub(counts.after_cov_reverify);
        if cov_reverify_dropped > 0 {
            parts.push(format!("canonical_cov_reverify(-{cov_reverify_dropped})"));
        }
        let pre_cap_dropped = counts.after_filter.saturating_sub(counts.after_pool_cap);
        let post_cap_dropped = counts
            .after_cov_reverify
            .saturating_sub(counts.after_post_cov_cap);
        let cap_dropped = pre_cap_dropped.saturating_add(post_cap_dropped);
        if cap_dropped > 0 {
            if matches!(subsampling, MsaSubsamplingMode::TopIdentity) {
                let cap_label = max_rows.map_or(counts.after_post_cov_cap, NonZeroU32::get);
                parts.push(format!("max_sequences(cap={cap_label}, -{cap_dropped})"));
            } else if matches!(subsampling, MsaSubsamplingMode::MaxDiversityHhfilter { .. }) {
                parts.push(format!(
                    "tax_stratified_pool_cap(cap={}, -{cap_dropped})",
                    counts.after_pool_cap
                ));
            } else {
                parts.push(format!(
                    "pool_cap(cap={}, -{cap_dropped})",
                    counts.after_pool_cap
                ));
            }
        }
        let subclade_dropped = counts
            .after_post_cov_cap
            .saturating_sub(counts.after_subclade);
        if subclade_dropped > 0
            && let MsaSubsamplingMode::SubCladeAfCluster {
                num_subclades,
                target_clade_idx,
            } = subsampling
        {
            parts.push(format!(
                "subclade_afcluster(clade={}/{}, -{})",
                target_clade_idx,
                num_subclades.get(),
                subclade_dropped
            ));
        }
        let proj_dropped = counts.after_subclade.saturating_sub(counts.decoded_members);
        if proj_dropped > 0 {
            parts.push(format!("empty_projected_window(-{proj_dropped})"));
        }
        let sub_dropped = counts
            .decoded_members
            .saturating_sub(counts.written_members);
        push_subsampling_drop_part(&mut parts, subsampling, sub_dropped);

        let drop_reason = if parts.is_empty() {
            Some(format!("filtered_or_subsampled(-{dropped_count})"))
        } else {
            Some(parts.join("; "))
        };
        Self {
            cluster_member_count: counts.cluster_members,
            after_filter_count: counts.after_filter,
            after_pool_cap_count: counts.after_pool_cap,
            written_member_count: counts.written_members,
            dropped_count,
            drop_reason,
        }
    }
}

pub trait VaultExportExt<S: VaultStorage> {
    fn export_cluster_a3m(&self, query: &MsaExportQuery<'_>)
    -> anyhow::Result<Vec<ExportedA3mRow>>;

    fn export_cluster_a3m_subsampled(
        &self,
        query: &MsaExportQuery<'_>,
        subsampling: MsaSubsamplingMode,
    ) -> anyhow::Result<Vec<ExportedA3mRow>>;

    fn export_cluster_a3m_slab(
        &self,
        query: &MsaExportQuery<'_>,
    ) -> anyhow::Result<ExportedA3mSlab>;

    fn export_cluster_a3m_subsampled_slab(
        &self,
        query: &MsaExportQuery<'_>,
        subsampling: MsaSubsamplingMode,
    ) -> anyhow::Result<ExportedA3mSlab>;

    /// Subsampled slab export paired with exact cluster-member drop statistics
    /// (`INV-G8-MSA-MEMBER-CONSERVATION`).
    fn export_cluster_a3m_subsampled_slab_with_stats(
        &self,
        query: &MsaExportQuery<'_>,
        subsampling: MsaSubsamplingMode,
    ) -> anyhow::Result<(ExportedA3mSlab, MsaExportDropStats)>;

    /// Subsampled slab export with optional zero-reingest `WHERE cov` canonical (`X`-excluded)
    /// centroid-coverage re-verification (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
    fn export_cluster_a3m_subsampled_slab_with_stats_and_cov_filter(
        &self,
        query: &MsaExportQuery<'_>,
        subsampling: MsaSubsamplingMode,
        where_cov_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<(ExportedA3mSlab, MsaExportDropStats)>;

    #[cfg(test)]
    fn format_member_a3m_header(&self, seq_id: SeqId, header_format: MsaHeaderFormat) -> String;

    fn format_member_a3m_header_with_span(
        &self,
        seq_id: SeqId,
        seq_len: u16,
        row_span: EmittedRowSpan,
        header_format: MsaHeaderFormat,
    ) -> String;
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

        let candidate_raw_ids = select_subclade_af_cluster_ids(
            self,
            query,
            &meta,
            subsampling,
            select_filtered_member_ids(self, query.cluster_id, &meta, query, subsampling)?,
        );

        if candidate_raw_ids.is_empty()
            && matches!(query.mode, MsaProjectionMode::CentroidAnchored { .. })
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
            cluster_id: query.cluster_id,
            meta: &meta,
            profile: &profile,
            block_bytes: &block_bytes,
            candidate_raw_ids: &candidate_raw_ids,
        };

        let rows = match query.mode {
            MsaProjectionMode::CentroidAnchored { cols } => {
                export_centroid_anchored_rows(self, &ctx, cols, query.header_format)?
            }
            MsaProjectionMode::QueryProjected { query: q_res, cols } => {
                let slab =
                    export_query_projected_slab(self, &ctx, q_res, cols, query.header_format)?;
                rows_from_exported_slab(&slab)
            }
        };

        let post_mode = if matches!(subsampling, MsaSubsamplingMode::SubCladeAfCluster { .. }) {
            MsaSubsamplingMode::TopIdentity
        } else {
            subsampling
        };
        Ok(subsample_exported_a3m_rows(rows, post_mode))
    }

    fn export_cluster_a3m_slab(
        &self,
        query: &MsaExportQuery<'_>,
    ) -> anyhow::Result<ExportedA3mSlab> {
        self.export_cluster_a3m_subsampled_slab(query, MsaSubsamplingMode::TopIdentity)
    }

    fn export_cluster_a3m_subsampled_slab(
        &self,
        query: &MsaExportQuery<'_>,
        subsampling: MsaSubsamplingMode,
    ) -> anyhow::Result<ExportedA3mSlab> {
        self.export_cluster_a3m_subsampled_slab_with_stats(query, subsampling)
            .map(|(slab, _)| slab)
    }

    fn export_cluster_a3m_subsampled_slab_with_stats(
        &self,
        query: &MsaExportQuery<'_>,
        subsampling: MsaSubsamplingMode,
    ) -> anyhow::Result<(ExportedA3mSlab, MsaExportDropStats)> {
        self.export_cluster_a3m_subsampled_slab_with_stats_and_cov_filter(query, subsampling, None)
    }

    fn export_cluster_a3m_subsampled_slab_with_stats_and_cov_filter(
        &self,
        query: &MsaExportQuery<'_>,
        subsampling: MsaSubsamplingMode,
        where_cov_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<(ExportedA3mSlab, MsaExportDropStats)> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(query.cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", query.cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(query.cluster_id)?;
        let cov_reverify = CanonicalCovReverify::new(where_cov_expr, query.filter.coverage);
        let cov_active = cov_reverify.is_active();
        let (filtered_ids, after_filter_count) = select_filtered_member_ids_with_counts_inner(
            self,
            query.cluster_id,
            &meta,
            query,
            subsampling,
            cov_active,
        )?;
        let after_pool_cap_count = u32::try_from(filtered_ids.len()).unwrap_or(u32::MAX);
        let anchor_reserve = usize::from(matches!(
            query.mode,
            MsaProjectionMode::QueryProjected { .. }
        ));
        let base_cap = query.max_rows.map_or(usize::MAX, |n| {
            (n.get() as usize).saturating_sub(anchor_reserve)
        });

        let block_bytes = if filtered_ids.is_empty()
            || (filtered_ids.len() == 1 && filtered_ids[0] == meta.first_seq_id)
        {
            bytes::Bytes::new()
        } else {
            let extent = meta
                .delta_extent()
                .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
            self.storage().fetch_extent(extent)?
        };

        // Fast zero-double-decode path for `CentroidAnchored { cols: None }` + `TopIdentity` with
        // active `CanonicalCovReverify`: decode and filter each row once, then cap to `base_cap`.
        if cov_active
            && matches!(subsampling, MsaSubsamplingMode::TopIdentity)
            && matches!(
                query.mode,
                MsaProjectionMode::CentroidAnchored { cols: None }
            )
        {
            return export_top_identity_centroid_with_cov_reverify(
                self,
                &ClusterBlockContext {
                    cluster_id: query.cluster_id,
                    meta: &meta,
                    profile: &profile,
                    block_bytes: &block_bytes,
                    candidate_raw_ids: &filtered_ids,
                },
                TopIdentityCovReverifySpec {
                    header_format: query.header_format,
                    cov_reverify,
                    after_filter_count,
                    after_pool_cap_count,
                    base_cap,
                    max_rows: query.max_rows,
                },
            );
        }

        // General path: run `CanonicalCovReverify` strictly PRIOR to `SubCladeAfCluster` DBSCAN,
        // `MaxDiversityHhfilter`, and `QueryProjected` / sliced export (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
        export_general_cluster_slab_with_cov_reverify(
            self,
            GeneralClusterExportSpec {
                query,
                meta: &meta,
                profile: &profile,
                block_bytes: &block_bytes,
                subsampling,
                cov_reverify,
                after_filter_count,
                after_pool_cap_count,
                base_cap,
            },
            filtered_ids,
        )
    }

    #[cfg(test)]
    fn format_member_a3m_header(&self, seq_id: SeqId, header_format: MsaHeaderFormat) -> String {
        let seq_len = self.seq_entry(seq_id).map_or(0, |e| e.seq_len);
        let default_span = match header_format {
            MsaHeaderFormat::OrdinalSeqIdWithSpan { centroid_len } => {
                EmittedRowSpan::full_length(centroid_len)
            }
            _ => EmittedRowSpan::full_length(seq_len),
        };
        self.format_member_a3m_header_with_span(seq_id, seq_len, default_span, header_format)
    }

    fn format_member_a3m_header_with_span(
        &self,
        seq_id: SeqId,
        seq_len: u16,
        row_span: EmittedRowSpan,
        header_format: MsaHeaderFormat,
    ) -> String {
        match header_format {
            MsaHeaderFormat::OrdinalSeqId => format_ordinal_seq_header(seq_id.get(), None),
            MsaHeaderFormat::OrdinalSeqIdWithSpan { .. } => {
                let emitted_opt =
                    (row_span.emitted_non_gap_len > 0).then_some(row_span.emitted_non_gap_len);
                format_ordinal_seq_header(seq_id.get(), emitted_opt)
            }
            MsaHeaderFormat::Accession => match self.metadata().get_header(seq_id) {
                Ok((acc, desc)) => {
                    let acc_tok = format_accession_with_emitted_span(&acc, seq_len, row_span);
                    if desc.is_empty() {
                        acc_tok
                    } else {
                        format!("{acc_tok} {desc}")
                    }
                }
                Err(_) => format_ordinal_seq_header(seq_id.get(), None),
            },
            MsaHeaderFormat::AccessionOnly => match self.metadata().get_accession(seq_id) {
                Ok(acc) => format_accession_with_emitted_span(&acc, seq_len, row_span),
                Err(_) => format_ordinal_seq_header(seq_id.get(), None),
            },
        }
    }
}

/// Canonical Wayment-Steele et al. (2024, *Nature* 625:832) AF-Cluster DBSCAN minimum core
/// neighborhood size (`min_samples = 3`, inclusive of self).
pub const AF_CLUSTER_DBSCAN_MIN_SAMPLES: usize = 3;

/// Bounded interactive sequence cap (`1,024`) for exact pairwise Hamming AF-Cluster DBSCAN
/// (`<= 4 MiB` flat 1D distance slab, `< 10 ms` CPU runtime).
pub const AF_CLUSTER_MAX_ROWS: usize = 1_024;

/// Cohesive configuration for authentic Wayment-Steele et al. (2024) AF-Cluster DBSCAN.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AfClusterDbscanConfig {
    /// Minimum neighborhood size (inclusive of self) for DBSCAN core-point classification (`3`).
    pub min_samples: usize,
    /// Requested number of subclades (`k >= 1`).
    pub num_subclades: NonZeroU8,
    /// Target clade index to emit (`0..k`, wrapped modulo discovered clades).
    pub target_clade_idx: u8,
    /// Bounded interactive sequence cap (`<= 1,024`).
    pub max_clustered_rows: usize,
}

impl AfClusterDbscanConfig {
    #[inline]
    #[must_use]
    pub const fn new(num_subclades: NonZeroU8, target_clade_idx: u8) -> Self {
        Self {
            min_samples: AF_CLUSTER_DBSCAN_MIN_SAMPLES,
            num_subclades,
            target_clade_idx,
            max_clustered_rows: AF_CLUSTER_MAX_ROWS,
        }
    }
}

/// Closed flat 1D CSR outcome ADT of Wayment-Steele et al. (2024) AF-Cluster DBSCAN clustering
/// (zero jagged `Vec<Vec<T>>`, exact $N!$-permutation invariance).
#[derive(Clone, Debug, PartialEq)]
pub enum AfClusterDbscanResult {
    /// Discovered `>= 1` dense DBSCAN clades at Wayment-Steele `eps_max`, stored as a flat 1D CSR
    /// (`clade_offsets.len() == n_clades + 1`, clade `c` slice = `&clade_members[offsets[c]..offsets[c+1]]`),
    /// ranked deterministically by `(clade_len DESC, min_intrinsic_key ASC)`.
    Clustered {
        optimal_eps: f32,
        clade_offsets: Vec<u32>,
        clade_members: Vec<u32>,
        noise_members: Vec<u32>,
    },
    /// Degenerate / unclusterable input (`< min_samples` homologs, zero informative columns, or
    /// all sequences isolated noise across candidate `eps`) falling back deterministically.
    DegenerateSingleClade { member_indices: Vec<u32> },
}

impl AfClusterDbscanResult {
    /// Returns the number of discovered clades (`0` when [`Self::DegenerateSingleClade`]).
    #[inline]
    #[must_use]
    pub fn clade_count(&self) -> usize {
        match self {
            Self::Clustered { clade_offsets, .. } => clade_offsets.len().saturating_sub(1),
            Self::DegenerateSingleClade { .. } => 0,
        }
    }

    /// Returns the member indices belonging to ranked clade `clade_idx`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn clade_slice(&self, clade_idx: usize) -> Option<&[u32]> {
        match self {
            Self::Clustered {
                clade_offsets,
                clade_members,
                ..
            } => {
                let lo = *clade_offsets.get(clade_idx)? as usize;
                let hi = *clade_offsets.get(clade_idx + 1)? as usize;
                clade_members.get(lo..hi)
            }
            Self::DegenerateSingleClade { .. } => None,
        }
    }
}

#[inline]
fn fnv1a_row_hash(row: &[u8]) -> u64 {
    pvault_core::hash::Fnv1a64::hash_bytes(row)
}

/// Computes canonical intrinsic ordering `(row_hash, row_bytes)` over `n_rows` flat rows of width
/// `c_len`, returning `canon_to_orig` (`canon_idx -> orig_idx`).
fn canonical_row_permutation(flat_msa: &[u8], n_rows: usize, c_len: usize) -> Vec<usize> {
    let mut keyed: Vec<(u64, usize)> = (0..n_rows)
        .map(|r| (fnv1a_row_hash(&flat_msa[r * c_len..(r + 1) * c_len]), r))
        .collect();
    keyed.sort_unstable_by(|&(ha, a), &(hb, b)| {
        ha.cmp(&hb).then_with(|| {
            flat_msa[a * c_len..(a + 1) * c_len].cmp(&flat_msa[b * c_len..(b + 1) * c_len])
        })
    });
    keyed.into_iter().map(|(_, orig)| orig).collect()
}

/// Computes the flat 1D `n * n` symmetric pairwise non-gap Hamming edit distance slab
/// in parallel via Rayon + SIMD/SWAR `count_pairwise_mismatches_and_shared`.
#[expect(
    clippy::cast_precision_loss,
    reason = "Alignment column counts fit cleanly in f32 for normalized Hamming distance ratios"
)]
fn compute_pairwise_hamming_slab(canon_msa: &[u8], n: usize, c_len: usize) -> Vec<f32> {
    let mut dists = vec![0.0f32; n * n];
    if n < 2 || c_len == 0 {
        return dists;
    }
    let gap = pvault_core::epistasis::FLAT_MSA_GAP_BYTE;
    dists
        .par_chunks_mut(n)
        .enumerate()
        .for_each(|(i, row_out)| {
            let ri = &canon_msa[i * c_len..(i + 1) * c_len];
            for (j, slot) in row_out.iter_mut().enumerate() {
                if i == j {
                    *slot = 0.0;
                    continue;
                }
                let rj = &canon_msa[j * c_len..(j + 1) * c_len];
                let (mismatches, shared) =
                    pvault_core::simd::count_pairwise_mismatches_and_shared(ri, rj, gap);
                *slot = if shared == 0 {
                    1.0
                } else {
                    ((mismatches as f32) / (shared as f32)).clamp(0.0, 1.0)
                };
            }
        });
    dists
}

/// Builds deduplicated sorted candidate `eps` thresholds spanning positive pairwise distance
/// quantiles plus Wayment-Steele (2024) canonical edit-distance grid points `[0.05..=0.70]`.
fn build_dbscan_eps_grid(dists: &[f32], n: usize) -> Vec<f32> {
    let mut upper = Vec::with_capacity((n * n.saturating_sub(1)) / 2);
    for i in 0..n {
        let base = i * n;
        for &d in &dists[(base + i + 1)..(base + n)] {
            if d.is_finite() && d > 0.0 {
                upper.push(d);
            }
        }
    }
    let mut grid = Vec::with_capacity(42);
    grid.push(0.0f32);
    if !upper.is_empty() {
        upper.sort_unstable_by(f32::total_cmp);
        let len = upper.len();
        for q in 1..=25usize {
            let idx = (q * (len - 1)) / 26;
            grid.push(upper[idx]);
        }
        grid.push(upper[len - 1]);
    }
    for step in 1..=14u8 {
        grid.push(f32::from(step) * 0.05);
    }
    grid.sort_unstable_by(f32::total_cmp);
    let mut deduped: Vec<f32> = Vec::with_capacity(grid.len());
    for eps in grid {
        if deduped.last().is_none_or(|&prev| (eps - prev).abs() > 1e-6) {
            deduped.push(eps);
        }
    }
    deduped
}

/// Niche-optimized 0-based DBSCAN clade label (`size_of::<Option<DbscanClusterLabel>>() == 4`),
/// encoding `label + 1` in `NonZeroU32` so `None` represents unclustered noise without `u32::MAX`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct DbscanClusterLabel(core::num::NonZeroU32);

const _: () = assert!(core::mem::size_of::<Option<DbscanClusterLabel>>() == 4);

impl DbscanClusterLabel {
    #[inline]
    fn from_usize(cid: usize) -> Option<Self> {
        u32::try_from(cid)
            .ok()
            .and_then(|v| v.checked_add(1))
            .and_then(core::num::NonZeroU32::new)
            .map(Self)
    }

    #[inline]
    const fn as_usize(self) -> usize {
        (self.0.get() - 1) as usize
    }
}

/// Exact deterministic, $N!$-permutation-invariant DBSCAN at radius `eps` over canonical-order
/// rows `0..n`: core-point connected components are exact & order-independent, and border points
/// attach to the component of their nearest core neighbor (tie-broken by smallest canonical index).
fn dbscan_labels_at_eps(
    dists: &[f32],
    n: usize,
    eps: f32,
    min_samples: usize,
) -> (Vec<Option<DbscanClusterLabel>>, usize, usize) {
    let mut is_core = vec![false; n];
    for (u, core_slot) in is_core.iter_mut().enumerate().take(n) {
        let row = &dists[u * n..(u + 1) * n];
        let mut count = 0usize;
        for &d in row {
            if d <= eps {
                count += 1;
                if count >= min_samples {
                    *core_slot = true;
                    break;
                }
            }
        }
    }

    let mut labels: Vec<Option<DbscanClusterLabel>> = vec![None; n];
    let mut queue: Vec<usize> = Vec::with_capacity(n);
    let mut n_clades = 0usize;
    for seed in 0..n {
        if !is_core[seed] || labels[seed].is_some() {
            continue;
        }
        let Some(cid) = DbscanClusterLabel::from_usize(n_clades) else {
            break;
        };
        n_clades += 1;
        labels[seed] = Some(cid);
        queue.clear();
        queue.push(seed);
        let mut head = 0usize;
        while head < queue.len() {
            let cur = queue[head];
            head += 1;
            let row = &dists[cur * n..(cur + 1) * n];
            for (nbr, &d) in row.iter().enumerate() {
                if is_core[nbr] && labels[nbr].is_none() && d <= eps {
                    labels[nbr] = Some(cid);
                    queue.push(nbr);
                }
            }
        }
    }

    if n_clades == 0 {
        return (labels, 0, 0);
    }

    // Deterministic border-point assignment: attach each non-core point within `eps` of any core
    // point to the component of its nearest core neighbor (ties broken by smallest canonical index).
    for u in 0..n {
        if is_core[u] {
            continue;
        }
        let row = &dists[u * n..(u + 1) * n];
        let mut best_dist = f32::INFINITY;
        let mut best_cid: Option<DbscanClusterLabel> = None;
        for (nbr, &d) in row.iter().enumerate() {
            if is_core[nbr] && d <= eps && d < best_dist - 1e-7 {
                best_dist = d;
                best_cid = labels[nbr];
            }
        }
        labels[u] = best_cid;
    }

    let clustered_count = labels.iter().filter(|l| l.is_some()).count();
    (labels, n_clades, clustered_count)
}

/// Runs authentic Wayment-Steele et al. (2024, *Nature* 625:832) pairwise-Hamming DBSCAN over
/// `n_homologs` flat canonical rows (`0..20` AA, `20` gap; anchor/query excluded), scanning `eps`
/// to maximize discovered clades (`eps_max`) and packing ranked clades into flat 1D CSR
/// [`AfClusterDbscanResult`].
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Homolog indices and CSR offsets <= 1024 fit cleanly in u32"
)]
pub fn run_afcluster_dbscan_on_flat_msa(
    flat_homolog_msa: &[u8],
    n_homologs: usize,
    c_len: usize,
    min_samples: usize,
) -> AfClusterDbscanResult {
    let min_s = min_samples.max(2);
    if n_homologs < min_s || c_len == 0 || flat_homolog_msa.len() < n_homologs.saturating_mul(c_len)
    {
        return AfClusterDbscanResult::DegenerateSingleClade {
            member_indices: (0..n_homologs).map(|i| i as u32).collect(),
        };
    }

    let canon_to_orig = canonical_row_permutation(flat_homolog_msa, n_homologs, c_len);
    let mut canon_msa = Vec::with_capacity(n_homologs * c_len);
    for &orig in &canon_to_orig {
        canon_msa.extend_from_slice(&flat_homolog_msa[orig * c_len..(orig + 1) * c_len]);
    }

    let dists = compute_pairwise_hamming_slab(&canon_msa, n_homologs, c_len);
    let eps_grid = build_dbscan_eps_grid(&dists, n_homologs);

    let mut best_labels: Option<Vec<Option<DbscanClusterLabel>>> = None;
    let mut best_n_clades = 0usize;
    let mut best_clustered = 0usize;
    let mut best_eps = 0.0f32;

    for eps in eps_grid {
        let (labels, n_clades, clustered) = dbscan_labels_at_eps(&dists, n_homologs, eps, min_s);
        let is_better = n_clades > best_n_clades
            || (n_clades == best_n_clades && n_clades > 0 && clustered > best_clustered);
        if is_better {
            best_n_clades = n_clades;
            best_clustered = clustered;
            best_eps = eps;
            best_labels = Some(labels);
        }
    }

    let Some(labels) = best_labels else {
        return AfClusterDbscanResult::DegenerateSingleClade {
            member_indices: canon_to_orig.into_iter().map(|i| i as u32).collect(),
        };
    };

    // Rank discovered clades strictly by `(clade_size DESC, min_canon_idx ASC)` (permutation-invariant).
    let mut clade_sizes = vec![0usize; best_n_clades];
    let mut clade_min_canon = vec![usize::MAX; best_n_clades];
    let mut noise_members = Vec::new();
    for (canon_idx, &lbl) in labels.iter().enumerate() {
        if let Some(label) = lbl {
            let cid = label.as_usize();
            clade_sizes[cid] += 1;
            if canon_idx < clade_min_canon[cid] {
                clade_min_canon[cid] = canon_idx;
            }
        } else {
            noise_members.push(canon_to_orig[canon_idx] as u32);
        }
    }
    let mut clade_order: Vec<usize> = (0..best_n_clades).collect();
    clade_order.sort_unstable_by(|&a, &b| {
        clade_sizes[b]
            .cmp(&clade_sizes[a])
            .then_with(|| clade_min_canon[a].cmp(&clade_min_canon[b]))
    });

    let mut rank_of_cid = vec![0usize; best_n_clades];
    let mut clade_offsets = Vec::with_capacity(best_n_clades + 1);
    clade_offsets.push(0u32);
    let mut running = 0u32;
    for (rank, &cid) in clade_order.iter().enumerate() {
        rank_of_cid[cid] = rank;
        running += clade_sizes[cid] as u32;
        clade_offsets.push(running);
    }

    let mut write_cursors = clade_offsets[..best_n_clades].to_vec();
    let mut clade_members = vec![0u32; running as usize];
    for (canon_idx, &lbl) in labels.iter().enumerate() {
        if let Some(label) = lbl {
            let rank = rank_of_cid[label.as_usize()];
            let pos = write_cursors[rank] as usize;
            clade_members[pos] = canon_to_orig[canon_idx] as u32;
            write_cursors[rank] += 1;
        }
    }

    AfClusterDbscanResult::Clustered {
        optimal_eps: best_eps,
        clade_offsets,
        clade_members,
        noise_members,
    }
}

fn decode_flat_homologs_for_afcluster<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    meta: &RawClusterMeta,
    profile: &CentroidProfile,
    block_bytes: &[u8],
    homolog_ids: &[u32],
) -> Vec<u8> {
    let view = reader.index_view();
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();
    let c_len = profile.residues.len();
    let gap = pvault_core::epistasis::FLAT_MSA_GAP_BYTE;
    let mut flat_homologs = vec![gap; homolog_ids.len() * c_len];
    flat_homologs
        .par_chunks_mut(c_len)
        .zip(homolog_ids.par_iter())
        .for_each(|(row_out, &raw_id)| {
            if let Some(sid) = SeqId::new(raw_id)
                && let Some((entry, role)) = view.resolve_cluster_member(cluster_id, meta, sid)
                && let Some(rec) = role.slice_from_block(block_bytes)
            {
                let dctx = DeltaDecodeContext {
                    tables,
                    luts,
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                if decode_record_to_centroid_columns_with_lut_into(&dctx, rec, row_out).is_ok() {
                    for b in row_out.iter_mut() {
                        if *b >= gap {
                            *b = gap;
                        }
                    }
                }
            }
        });
    flat_homologs
}

fn select_subclade_af_cluster_ids<S: VaultStorage>(
    reader: &VaultReader<S>,
    query: &MsaExportQuery<'_>,
    meta: &RawClusterMeta,
    subsampling: MsaSubsamplingMode,
    candidate_raw_ids: Vec<u32>,
) -> Vec<u32> {
    let MsaSubsamplingMode::SubCladeAfCluster {
        num_subclades,
        target_clade_idx,
    } = subsampling
    else {
        return candidate_raw_ids;
    };
    let anchor_reserve = usize::from(matches!(
        query.mode,
        MsaProjectionMode::QueryProjected { .. }
    ));
    if candidate_raw_ids.len() <= 1 || num_subclades.get() <= 1 {
        let mut out = candidate_raw_ids;
        if let Some(max_r) = query.max_rows {
            out.truncate((max_r.get() as usize).saturating_sub(anchor_reserve));
        }
        return out;
    }

    let Ok(profile) = reader.unpack_centroid_profile(query.cluster_id) else {
        return candidate_raw_ids;
    };
    let c_len = profile.residues.len();
    if c_len == 0 {
        return candidate_raw_ids;
    }
    let block_bytes = if meta.member_count > 1 {
        let Some(extent) = meta.delta_extent() else {
            return candidate_raw_ids;
        };
        let Ok(bytes) = reader.storage().fetch_extent(extent) else {
            return candidate_raw_ids;
        };
        bytes
    } else {
        bytes::Bytes::new()
    };

    let mut had_centroid = false;
    let mut homolog_ids: Vec<u32> = Vec::with_capacity(candidate_raw_ids.len());
    for raw_id in candidate_raw_ids {
        if raw_id == meta.first_seq_id {
            had_centroid = true;
        } else {
            homolog_ids.push(raw_id);
        }
    }
    if homolog_ids.is_empty() {
        return if had_centroid {
            vec![meta.first_seq_id]
        } else {
            Vec::new()
        };
    }

    let flat_homologs = decode_flat_homologs_for_afcluster(
        reader,
        query.cluster_id,
        meta,
        &profile,
        &block_bytes,
        &homolog_ids,
    );
    let cfg = AfClusterDbscanConfig::new(num_subclades, target_clade_idx);
    let dbscan =
        run_afcluster_dbscan_on_flat_msa(&flat_homologs, homolog_ids.len(), c_len, cfg.min_samples);

    let chosen_homolog_indices: &[u32] = match &dbscan {
        AfClusterDbscanResult::Clustered { .. } => {
            let n_clades = dbscan.clade_count().max(1);
            let pick = usize::from(cfg.target_clade_idx) % n_clades;
            dbscan.clade_slice(pick).unwrap_or(&[])
        }
        AfClusterDbscanResult::DegenerateSingleClade { member_indices } => {
            member_indices.as_slice()
        }
    };

    let mut out = Vec::with_capacity(chosen_homolog_indices.len() + usize::from(had_centroid));
    if had_centroid {
        out.push(meta.first_seq_id);
    }
    for &h_idx in chosen_homolog_indices {
        if let Some(&raw_id) = homolog_ids.get(h_idx as usize) {
            out.push(raw_id);
        }
    }
    if let Some(max_r) = query.max_rows {
        out.truncate((max_r.get() as usize).saturating_sub(anchor_reserve));
    }
    out
}

fn select_filtered_member_ids<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    meta: &RawClusterMeta,
    query: &MsaExportQuery<'_>,
    subsampling: MsaSubsamplingMode,
) -> anyhow::Result<Vec<u32>> {
    select_filtered_member_ids_with_counts_inner(
        reader,
        cluster_id,
        meta,
        query,
        subsampling,
        false,
    )
    .map(|(ids, _)| ids)
}

#[derive(Copy, Clone)]
struct GeneralClusterExportSpec<'a> {
    query: &'a MsaExportQuery<'a>,
    meta: &'a RawClusterMeta,
    profile: &'a CentroidProfile,
    block_bytes: &'a [u8],
    subsampling: MsaSubsamplingMode,
    cov_reverify: CanonicalCovReverify<'a>,
    after_filter_count: u32,
    after_pool_cap_count: u32,
    base_cap: usize,
}

fn export_general_cluster_slab_with_cov_reverify<S: VaultStorage>(
    reader: &VaultReader<S>,
    spec: GeneralClusterExportSpec<'_>,
    filtered_ids: Vec<u32>,
) -> anyhow::Result<(ExportedA3mSlab, MsaExportDropStats)> {
    let cov_active = spec.cov_reverify.is_active();
    let mut cov_verified_ids = if cov_active {
        let ctx = ClusterBlockContext {
            cluster_id: spec.query.cluster_id,
            meta: spec.meta,
            profile: spec.profile,
            block_bytes: spec.block_bytes,
            candidate_raw_ids: &filtered_ids,
        };
        filter_cluster_candidate_ids_by_canonical_cov(reader, &ctx, spec.cov_reverify)?
    } else {
        filtered_ids
    };
    let after_cov_reverify_count = u32::try_from(cov_verified_ids.len()).unwrap_or(u32::MAX);
    if cov_active && matches!(spec.subsampling, MsaSubsamplingMode::TopIdentity) {
        cov_verified_ids.truncate(spec.base_cap);
    }
    let after_post_cov_cap_count = u32::try_from(cov_verified_ids.len()).unwrap_or(u32::MAX);

    let candidate_raw_ids = select_subclade_af_cluster_ids(
        reader,
        spec.query,
        spec.meta,
        spec.subsampling,
        cov_verified_ids,
    );
    let after_subclade_count = u32::try_from(candidate_raw_ids.len()).unwrap_or(u32::MAX);
    if candidate_raw_ids.is_empty()
        && matches!(spec.query.mode, MsaProjectionMode::CentroidAnchored { .. })
    {
        let stats = MsaExportDropStats::from_counts(
            MsaExportStageCounts {
                cluster_members: spec.meta.member_count,
                after_filter: spec.after_filter_count,
                after_pool_cap: spec.after_pool_cap_count,
                after_cov_reverify: after_cov_reverify_count,
                after_post_cov_cap: after_post_cov_cap_count,
                after_subclade: 0,
                decoded_members: 0,
                written_members: 0,
            },
            spec.subsampling,
            spec.query.max_rows,
        );
        return Ok((ExportedA3mSlab::default(), stats));
    }
    let ctx = ClusterBlockContext {
        cluster_id: spec.query.cluster_id,
        meta: spec.meta,
        profile: spec.profile,
        block_bytes: spec.block_bytes,
        candidate_raw_ids: &candidate_raw_ids,
    };
    let slab = match spec.query.mode {
        MsaProjectionMode::CentroidAnchored { cols } => {
            export_centroid_anchored_slab(reader, &ctx, cols, spec.query.header_format)?
        }
        MsaProjectionMode::QueryProjected { query: q_res, cols } => {
            export_query_projected_slab(reader, &ctx, q_res, cols, spec.query.header_format)?
        }
    };
    let decoded_member_count = u32::try_from(slab.member_row_count()).unwrap_or(u32::MAX);
    let post_mode = if matches!(
        spec.subsampling,
        MsaSubsamplingMode::SubCladeAfCluster { .. }
    ) {
        MsaSubsamplingMode::TopIdentity
    } else {
        spec.subsampling
    };
    let final_slab = subsample_exported_a3m_slab(slab, post_mode);
    let written_member_count = u32::try_from(final_slab.member_row_count()).unwrap_or(u32::MAX);
    let stats = MsaExportDropStats::from_counts(
        MsaExportStageCounts {
            cluster_members: spec.meta.member_count,
            after_filter: spec.after_filter_count,
            after_pool_cap: spec.after_pool_cap_count,
            after_cov_reverify: after_cov_reverify_count,
            after_post_cov_cap: after_post_cov_cap_count,
            after_subclade: after_subclade_count,
            decoded_members: decoded_member_count,
            written_members: written_member_count,
        },
        spec.subsampling,
        spec.query.max_rows,
    );
    Ok((final_slab, stats))
}

#[derive(Copy, Clone)]
struct TopIdentityCovReverifySpec<'a> {
    header_format: MsaHeaderFormat,
    cov_reverify: CanonicalCovReverify<'a>,
    after_filter_count: u32,
    after_pool_cap_count: u32,
    base_cap: usize,
    max_rows: Option<NonZeroU32>,
}

fn export_top_identity_centroid_with_cov_reverify<S: VaultStorage>(
    reader: &VaultReader<S>,
    ctx: &ClusterBlockContext<'_>,
    spec: TopIdentityCovReverifySpec<'_>,
) -> anyhow::Result<(ExportedA3mSlab, MsaExportDropStats)> {
    let mut slab = export_centroid_anchored_slab_with_cov_filter(
        reader,
        ctx,
        spec.header_format,
        spec.cov_reverify,
    )?;
    let after_cov_reverify = u32::try_from(slab.member_row_count()).unwrap_or(u32::MAX);
    slab.truncate_rows(spec.base_cap);
    let after_post_cov_cap = u32::try_from(slab.member_row_count()).unwrap_or(u32::MAX);
    let stats = MsaExportDropStats::from_counts(
        MsaExportStageCounts {
            cluster_members: ctx.meta.member_count,
            after_filter: spec.after_filter_count,
            after_pool_cap: spec.after_pool_cap_count,
            after_cov_reverify,
            after_post_cov_cap,
            after_subclade: after_post_cov_cap,
            decoded_members: after_post_cov_cap,
            written_members: after_post_cov_cap,
        },
        MsaSubsamplingMode::TopIdentity,
        spec.max_rows,
    );
    Ok((slab, stats))
}

#[inline]
fn compute_candidate_fetch_cap(
    subsampling: MsaSubsamplingMode,
    base_cap: usize,
    cov_reverify_active: bool,
) -> usize {
    match subsampling {
        MsaSubsamplingMode::TopIdentity => {
            if cov_reverify_active {
                base_cap.max(base_cap.saturating_mul(2).min(4_096))
            } else {
                base_cap
            }
        }
        MsaSubsamplingMode::MaxDiversityHhfilter { target_depth, .. } => {
            (usize::from(target_depth.get()) * 8).clamp(base_cap.min(1024), HHFILTER_MAX_POOL_ROWS)
        }
        MsaSubsamplingMode::SubCladeAfCluster { .. } => AF_CLUSTER_MAX_ROWS,
    }
}

fn select_filtered_member_ids_with_counts_inner<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    meta: &RawClusterMeta,
    query: &MsaExportQuery<'_>,
    subsampling: MsaSubsamplingMode,
    cov_reverify_active: bool,
) -> anyhow::Result<(Vec<u32>, u32)> {
    let has_content_filters = query.prosite_pattern.is_some() || !query.sdp_constraints.is_empty();
    let is_unconstrained = query.filter.is_unconstrained() && !has_content_filters;

    let anchor_reserve = usize::from(matches!(
        query.mode,
        MsaProjectionMode::QueryProjected { .. }
    ));
    let base_cap = query.max_rows.map_or(usize::MAX, |n| {
        (n.get() as usize).saturating_sub(anchor_reserve)
    });
    if base_cap == 0 {
        let after_filter_count = if is_unconstrained {
            meta.member_count
        } else {
            u32::try_from(
                reader
                    .filter_cluster_members(cluster_id, &query.filter)?
                    .len(),
            )
            .unwrap_or(u32::MAX)
        };
        return Ok((Vec::new(), after_filter_count));
    }
    let cap = compute_candidate_fetch_cap(subsampling, base_cap, cov_reverify_active);

    if is_unconstrained {
        let after_filter_count = meta.member_count;
        if matches!(subsampling, MsaSubsamplingMode::MaxDiversityHhfilter { .. })
            && (meta.member_count as usize) > cap
        {
            return Ok((
                crate::reader::stratify::stratify_cluster_member_ids(
                    reader, cluster_id, meta, None, cap, true,
                ),
                after_filter_count,
            ));
        }
        if matches!(subsampling, MsaSubsamplingMode::SubCladeAfCluster { .. })
            && (meta.member_count as usize) > cap
        {
            let total = meta.member_count as usize;
            let mut ids = Vec::with_capacity(cap);
            for s in 0..cap {
                let off = u32::try_from((s * total) / cap).unwrap_or(0);
                ids.push(meta.first_seq_id.saturating_add(off));
            }
            return Ok((ids, after_filter_count));
        }
        let count = u32::try_from((meta.member_count as usize).min(cap)).unwrap_or(u32::MAX);
        Ok((
            (meta.first_seq_id..meta.first_seq_id.saturating_add(count)).collect(),
            after_filter_count,
        ))
    } else {
        let mut bm = reader.filter_cluster_members(cluster_id, &query.filter)?;
        if let Some(pat) = query.prosite_pattern {
            let hits = reader.scan_cluster_members_prosite(cluster_id, pat, Some(&bm))?;
            let motif_bm =
                RoaringBitmap::from_sorted_iter(hits.into_iter().map(|h| h.seq_id.get()))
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
        let after_filter_count = u32::try_from(bm.len()).unwrap_or(u32::MAX);
        let bm_len = usize::try_from(bm.len()).unwrap_or(usize::MAX);
        if matches!(subsampling, MsaSubsamplingMode::MaxDiversityHhfilter { .. }) && bm_len > cap {
            return Ok((
                crate::reader::stratify::stratify_cluster_member_ids(
                    reader,
                    cluster_id,
                    meta,
                    Some(&bm),
                    cap,
                    true,
                ),
                after_filter_count,
            ));
        }
        if matches!(subsampling, MsaSubsamplingMode::SubCladeAfCluster { .. }) && bm_len > cap {
            let all_filtered: Vec<u32> = bm.iter().collect();
            return Ok((
                select_strided_slice_ids(&all_filtered, cap),
                after_filter_count,
            ));
        }
        Ok((bm.iter().take(cap).collect(), after_filter_count))
    }
}

fn export_centroid_anchored_rows<S: VaultStorage>(
    reader: &VaultReader<S>,
    ctx: &ClusterBlockContext<'_>,
    cols: Option<CentroidColSpan0>,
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
                .resolve_cluster_member(ctx.cluster_id, ctx.meta, seq_id)
                .ok_or_else(|| anyhow::anyhow!("SeqId {raw_id} out of bounds"))?;

            let mut a3m_ascii = Vec::with_capacity(ctx.profile.residues.len() + 8);
            let row_span = match (role, cols) {
                (ClusterMemberRole::Centroid, Some(win)) => {
                    let rng = win.clamp_to_len(ctx.profile.residues.len());
                    let span = if rng.is_empty() {
                        EmittedRowSpan::EMPTY
                    } else {
                        EmittedRowSpan {
                            member_start_1based: u16::try_from(rng.start)
                                .unwrap_or(0)
                                .saturating_add(1),
                            emitted_non_gap_len: u16::try_from(rng.len()).unwrap_or(0),
                        }
                    };
                    pvault_core::simd::extend_residues_ascii_upper(
                        &mut a3m_ascii,
                        &ctx.profile.residues[rng],
                    );
                    span
                }
                (ClusterMemberRole::Centroid, None) => {
                    pvault_core::simd::extend_residues_ascii_upper(
                        &mut a3m_ascii,
                        &ctx.profile.residues,
                    );
                    EmittedRowSpan::full_length(entry.seq_len)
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
                    let (_, span) = decode_record_to_a3m_sliced_with_lut_into(
                        &dctx,
                        rec,
                        entry.seq_len,
                        win,
                        &mut a3m_ascii,
                    )?;
                    span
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
                    let (_, span) = decode_record_to_a3m_with_lut_into(
                        &dctx,
                        rec,
                        entry.seq_len,
                        &mut a3m_ascii,
                    )?;
                    span
                }
            };

            let header = reader.format_member_a3m_header_with_span(
                seq_id,
                entry.seq_len,
                row_span,
                header_format,
            );
            Ok(ExportedA3mRow {
                seq_id: Some(seq_id),
                header,
                a3m_ascii,
            })
        })
        .collect()
}

pub(crate) fn write_member_a3m_header_with_span_into<S: VaultStorage>(
    reader: &VaultReader<S>,
    seq_id: SeqId,
    seq_len: u16,
    row_span: EmittedRowSpan,
    header_format: MsaHeaderFormat,
    out: &mut Vec<u8>,
) {
    use std::io::Write;
    match header_format {
        MsaHeaderFormat::OrdinalSeqId => write_ordinal_seq_header_into(seq_id.get(), None, out),
        MsaHeaderFormat::OrdinalSeqIdWithSpan { .. } => {
            let emitted_opt =
                (row_span.emitted_non_gap_len > 0).then_some(row_span.emitted_non_gap_len);
            write_ordinal_seq_header_into(seq_id.get(), emitted_opt, out);
        }
        MsaHeaderFormat::Accession => match reader.metadata().get_header(seq_id) {
            Ok((acc, desc)) => {
                let acc_tok = format_accession_with_emitted_span(&acc, seq_len, row_span);
                out.extend_from_slice(acc_tok.as_bytes());
                if !desc.is_empty() {
                    out.push(b' ');
                    out.extend_from_slice(desc.as_bytes());
                }
            }
            Err(_) => write_ordinal_seq_header_into(seq_id.get(), None, out),
        },
        MsaHeaderFormat::AccessionOnly => match reader.metadata().get_accession(seq_id) {
            Ok(acc) => {
                let acc_tok = format_accession_with_emitted_span(&acc, seq_len, row_span);
                let _ = out.write_all(acc_tok.as_bytes());
            }
            Err(_) => write_ordinal_seq_header_into(seq_id.get(), None, out),
        },
    }
}

fn rows_from_exported_slab(slab: &ExportedA3mSlab) -> Vec<ExportedA3mRow> {
    let mut rows = Vec::with_capacity(slab.len());
    for (span, header, seq) in slab.iter_rows() {
        rows.push(ExportedA3mRow {
            seq_id: span.seq_id,
            header: header.to_owned(),
            a3m_ascii: seq.to_vec(),
        });
    }
    rows
}

struct SlabDecodeEnv<'a, S: VaultStorage> {
    reader: &'a VaultReader<S>,
    view: &'a pvault_storage::format::PinnedIndexView<'a>,
    tables: &'a pvault_codec::tables::FrozenStaticCdfTables,
    luts: &'a pvault_codec::tables::StaticDecodeLutTables,
    ctx: &'a ClusterBlockContext<'a>,
    cols: Option<CentroidColSpan0>,
    header_format: MsaHeaderFormat,
}

fn append_centroid_anchored_row_to_slab<S: VaultStorage>(
    env: &SlabDecodeEnv<'_, S>,
    raw_id: u32,
    slab: &mut A3mChunkSlab,
) -> anyhow::Result<()> {
    let seq_id = SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
    let (entry, role) = env
        .view
        .resolve_cluster_member(env.ctx.cluster_id, env.ctx.meta, seq_id)
        .ok_or_else(|| anyhow::anyhow!("SeqId {raw_id} out of bounds"))?;

    let seq_start = slab.buf.len();
    let row_span = match (role, env.cols) {
        (ClusterMemberRole::Centroid, Some(win)) => {
            let rng = win.clamp_to_len(env.ctx.profile.residues.len());
            let span = if rng.is_empty() {
                EmittedRowSpan::EMPTY
            } else {
                EmittedRowSpan {
                    member_start_1based: u16::try_from(rng.start).unwrap_or(0).saturating_add(1),
                    emitted_non_gap_len: u16::try_from(rng.len()).unwrap_or(0),
                }
            };
            pvault_core::simd::extend_residues_ascii_upper(
                &mut slab.buf,
                &env.ctx.profile.residues[rng],
            );
            span
        }
        (ClusterMemberRole::Centroid, None) => {
            pvault_core::simd::extend_residues_ascii_upper(
                &mut slab.buf,
                &env.ctx.profile.residues,
            );
            EmittedRowSpan::full_length(entry.seq_len)
        }
        (ClusterMemberRole::DeltaRecord { .. }, Some(win)) => {
            let rec = role
                .slice_from_block(env.ctx.block_bytes)
                .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
            let dctx = DeltaDecodeContext {
                tables: env.tables,
                luts: env.luts,
                centroid: &env.ctx.profile.residues,
                col_entropy_bins: &env.ctx.profile.entropy_bins,
                pct_id_to_centroid: entry.pct_id_to_centroid,
            };
            let (_, span) = decode_record_to_a3m_sliced_with_lut_into(
                &dctx,
                rec,
                entry.seq_len,
                win,
                &mut slab.buf,
            )?;
            span
        }
        (ClusterMemberRole::DeltaRecord { .. }, None) => {
            let rec = role
                .slice_from_block(env.ctx.block_bytes)
                .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
            let dctx = DeltaDecodeContext {
                tables: env.tables,
                luts: env.luts,
                centroid: &env.ctx.profile.residues,
                col_entropy_bins: &env.ctx.profile.entropy_bins,
                pct_id_to_centroid: entry.pct_id_to_centroid,
            };
            let (_, span) =
                decode_record_to_a3m_with_lut_into(&dctx, rec, entry.seq_len, &mut slab.buf)?;
            span
        }
    };
    let seq_len = slab.buf.len() - seq_start;
    let header_start = slab.buf.len();
    write_member_a3m_header_with_span_into(
        env.reader,
        seq_id,
        entry.seq_len,
        row_span,
        env.header_format,
        &mut slab.buf,
    );
    let header_len = slab.buf.len() - header_start;

    slab.push_checked_span(Some(seq_id), header_start, header_len, seq_start, seq_len)
}

fn export_centroid_anchored_slab_with_cov_filter<S: VaultStorage>(
    reader: &VaultReader<S>,
    ctx: &ClusterBlockContext<'_>,
    header_format: MsaHeaderFormat,
    cov_reverify: CanonicalCovReverify<'_>,
) -> anyhow::Result<ExportedA3mSlab> {
    let view = reader.index_view();
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();
    let c_len = ctx.profile.residues.len();
    let min_grain = pvault_storage::config::PvaultResourceConfig::global()
        .query
        .rayon_grain_for_centroid_len(c_len)
        .max(32);
    let env = SlabDecodeEnv {
        reader,
        view: &view,
        tables,
        luts,
        ctx,
        cols: None,
        header_format,
    };

    let chunks: Vec<A3mChunkSlab> = ctx
        .candidate_raw_ids
        .par_chunks(min_grain)
        .map(|chunk_ids| {
            let est_row_bytes = c_len + 24;
            let mut slab = A3mChunkSlab {
                rows: Vec::with_capacity(chunk_ids.len()),
                buf: Vec::with_capacity(chunk_ids.len() * est_row_bytes),
            };
            for &raw_id in chunk_ids {
                let buf_mark = slab.buf.len();
                append_centroid_anchored_row_to_slab(&env, raw_id, &mut slab)?;
                if let Some(span) = slab.rows.last() {
                    let obs = count_observed_a3m_match_cols(slab.row_seq(span));
                    let cov = canonical_cov_pct_from_observed(obs, c_len);
                    if !cov_reverify.matches(cov) {
                        slab.rows.pop();
                        slab.buf.truncate(buf_mark);
                    }
                }
            }
            Ok(slab)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let total_rows = chunks.iter().map(|c| c.rows.len()).sum();
    Ok(ExportedA3mSlab { chunks, total_rows })
}

fn export_centroid_anchored_slab<S: VaultStorage>(
    reader: &VaultReader<S>,
    ctx: &ClusterBlockContext<'_>,
    cols: Option<CentroidColSpan0>,
    header_format: MsaHeaderFormat,
) -> anyhow::Result<ExportedA3mSlab> {
    let view = reader.index_view();
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();
    let min_grain = pvault_storage::config::PvaultResourceConfig::global()
        .query
        .rayon_grain_for_centroid_len(ctx.profile.residues.len())
        .max(32);
    let env = SlabDecodeEnv {
        reader,
        view: &view,
        tables,
        luts,
        ctx,
        cols,
        header_format,
    };

    let chunks: Vec<A3mChunkSlab> = ctx
        .candidate_raw_ids
        .par_chunks(min_grain)
        .map(|chunk_ids| {
            let est_row_bytes = ctx.profile.residues.len() + 24;
            let mut slab = A3mChunkSlab {
                rows: Vec::with_capacity(chunk_ids.len()),
                buf: Vec::with_capacity(chunk_ids.len() * est_row_bytes),
            };
            for &raw_id in chunk_ids {
                append_centroid_anchored_row_to_slab(&env, raw_id, &mut slab)?;
            }
            Ok(slab)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let total_rows = chunks.iter().map(|c| c.rows.len()).sum();
    Ok(ExportedA3mSlab { chunks, total_rows })
}

fn export_query_projected_slab<S: VaultStorage>(
    reader: &VaultReader<S>,
    ctx: &ClusterBlockContext<'_>,
    query: &[Residue],
    cols: Option<QueryColSpan0>,
    header_format: MsaHeaderFormat,
) -> anyhow::Result<ExportedA3mSlab> {
    let q_to_c = with_tls_aligner_scratch(|scratch| {
        align_query_to_centroid_with_seq_options(
            query,
            &ctx.profile.residues,
            SeqAlignmentOptions {
                min_pct_id: 0,
                min_score: i32::MIN,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: Some(&ctx.profile.entropy_bins),
                precomputed_comp_bias: None,
            },
            scratch,
        )
        .map_or_else(
            || align_query_to_centroid(query, &ctx.profile.residues).query_to_centroid,
            |aln| aln.query_to_centroid,
        )
    });
    let q_to_c = &q_to_c;

    let mut query_row_ascii: Vec<u8> = Vec::with_capacity(query.len());
    pvault_core::simd::extend_residues_ascii_upper(&mut query_row_ascii, query);
    if let Some(win) = cols {
        query_row_ascii = slice_a3m_by_ref_window(&query_row_ascii, win);
    }

    let mut query_chunk = A3mChunkSlab {
        rows: Vec::with_capacity(1),
        buf: Vec::with_capacity(5 + query_row_ascii.len()),
    };
    query_chunk.push_row_slices(None, b"query", &query_row_ascii)?;

    let min_grain = pvault_storage::config::PvaultResourceConfig::global()
        .query
        .rayon_grain_for_centroid_len(ctx.profile.residues.len())
        .max(1);
    let tctx = TransitiveQueryContext {
        cluster_id: ctx.cluster_id,
        meta: ctx.meta,
        profile: ctx.profile,
        query,
        q_to_c,
        block_bytes: ctx.block_bytes,
    };
    let cap_hint = cols.map_or(query.len(), QueryColSpan0::len) + 32;

    let member_chunks = ctx
        .candidate_raw_ids
        .par_chunks(min_grain)
        .map(|chunk_ids| {
            let mut slab = A3mChunkSlab {
                rows: Vec::with_capacity(chunk_ids.len()),
                buf: Vec::with_capacity(chunk_ids.len() * cap_hint),
            };
            for &raw_id in chunk_ids {
                let seq_id =
                    SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
                let seq_len = reader.seq_entry(seq_id).map_or(0, |e| e.seq_len);
                let seq_start = slab.buf.len();
                let (_, raw_row_span) =
                    reader.project_member_to_query_a3m_into(&tctx, seq_id, cols, &mut slab.buf)?;
                let effective_window_len = cols.map_or(query.len(), QueryColSpan0::len);
                let row_span = pvault_core::search::clip_a3m_terminal_target_overhangs_in_place(
                    &mut slab.buf,
                    seq_start,
                    effective_window_len,
                    raw_row_span,
                );
                let seq_len_written = slab.buf.len() - seq_start;
                let header_start = slab.buf.len();
                write_member_a3m_header_with_span_into(
                    reader,
                    seq_id,
                    seq_len,
                    row_span,
                    header_format,
                    &mut slab.buf,
                );
                let header_len = slab.buf.len() - header_start;
                slab.push_checked_span(
                    Some(seq_id),
                    header_start,
                    header_len,
                    seq_start,
                    seq_len_written,
                )?;
            }
            Ok(slab)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut chunks = Vec::with_capacity(1 + member_chunks.len());
    chunks.push(query_chunk);
    let mut total_rows = 1usize;
    for c in member_chunks {
        total_rows += c.rows.len();
        if !c.rows.is_empty() {
            chunks.push(c);
        }
    }
    Ok(ExportedA3mSlab { chunks, total_rows })
}

/// Slices an `.a3m` ASCII alignment row to the reference match/gap coordinate window `cols` (`[start..end)`),
/// preserving internal lowercase insertion characters inside the window.
#[must_use]
fn slice_a3m_by_ref_window(a3m_ascii: &[u8], cols: QueryColSpan0) -> Vec<u8> {
    let start = cols.start().as_usize();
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

fn extract_flat_match_columns<'a, I>(num_rows: usize, seq_iter: I) -> Option<(usize, Vec<u8>)>
where
    I: Iterator<Item = &'a [u8]>,
{
    let mut seq_iter = seq_iter.peekable();
    let &first_seq = seq_iter.peek()?;
    let ref_cols_len = first_seq.iter().filter(|b| !b.is_ascii_lowercase()).count();
    let mut match_cols_flat: Vec<u8> = Vec::with_capacity(num_rows.saturating_mul(ref_cols_len));
    for seq in seq_iter {
        let start_len = match_cols_flat.len();
        match_cols_flat.extend(
            seq.iter()
                .copied()
                .filter(|b| !b.is_ascii_lowercase())
                .take(ref_cols_len)
                .map(|b| {
                    let up = b.to_ascii_uppercase();
                    if up == b'.' { b'-' } else { up }
                }),
        );
        let written = match_cols_flat.len().saturating_sub(start_len);
        if written < ref_cols_len {
            match_cols_flat.resize(start_len + ref_cols_len, b'-');
        }
    }
    Some((ref_cols_len, match_cols_flat))
}

/// Working-pool cap for two-stage `hhfilter`-inspired (`-id` + coverage-deficit / farthest-point
/// `-diff N`) selection, bounding Stage-1 pairwise scans and the Stage-2 1D
/// `max_sim_to_selected: Vec<u8>` buffer (`<= 4,095 B`) even on full `16,384`-row `ColabFold` MSAs
/// (`INV-HHFILTER-POOL-4096-2`).
///
/// Approximation disclosure: when `num_rows > 4_096 && max_depth < 4_096`, rows `1..num_rows` are
/// deterministically uniform-index-strided down to `4,096` rows prior to Stage-1 identity pruning;
/// single-cluster exports pre-stratify down to `<= 4,096` via metadata-only taxonomy-DFS + termini
/// + `%id`-decile selection (`INV-STRAT-TAX-DFS-1`).
const HHFILTER_MAX_POOL_ROWS: usize = 4_096;

struct HhfilterMatchPool {
    ref_cols_len: usize,
    match_cols_flat: Vec<u8>,
    non_gap_counts: Vec<u32>,
    orig_indices: Vec<usize>,
}

impl HhfilterMatchPool {
    #[inline]
    fn row_cols(&self, pool_idx: usize) -> &[u8] {
        let start = pool_idx * self.ref_cols_len;
        &self.match_cols_flat[start..start + self.ref_cols_len]
    }
}

fn extract_hhfilter_match_pool<'a, I>(
    num_rows: usize,
    seq_iter: I,
    max_depth: usize,
) -> Option<HhfilterMatchPool>
where
    I: Iterator<Item = &'a [u8]>,
{
    let mut seq_iter = seq_iter.peekable();
    let &first_seq = seq_iter.peek()?;
    let ref_cols_len = first_seq.iter().filter(|b| !b.is_ascii_lowercase()).count();
    let stride_to_cap = num_rows > HHFILTER_MAX_POOL_ROWS && max_depth < HHFILTER_MAX_POOL_ROWS;
    let target_pool = if stride_to_cap {
        HHFILTER_MAX_POOL_ROWS
    } else {
        num_rows
    };

    let mut match_cols_flat = Vec::with_capacity(target_pool.saturating_mul(ref_cols_len));
    let mut non_gap_counts = Vec::with_capacity(target_pool);
    let mut orig_indices = Vec::with_capacity(target_pool);

    let mut next_sample_slot = 0usize;
    let tail_total = num_rows.saturating_sub(1);
    let tail_keep = target_pool.saturating_sub(1);

    for (orig_idx, seq) in seq_iter.enumerate() {
        if stride_to_cap && orig_idx > 0 {
            if next_sample_slot >= tail_keep {
                break;
            }
            let target_orig = 1 + (next_sample_slot.saturating_mul(tail_total)) / tail_keep;
            if orig_idx < target_orig {
                continue;
            }
            next_sample_slot += 1;
        }
        let start_len = match_cols_flat.len();
        let mut non_gap = 0u32;
        for &b in seq {
            if b.is_ascii_lowercase() {
                continue;
            }
            if match_cols_flat.len() - start_len >= ref_cols_len {
                break;
            }
            let up = b.to_ascii_uppercase();
            let norm = if up == b'.' { b'-' } else { up };
            if norm != b'-' {
                non_gap += 1;
            }
            match_cols_flat.push(norm);
        }
        let written = match_cols_flat.len().saturating_sub(start_len);
        if written < ref_cols_len {
            match_cols_flat.resize(start_len + ref_cols_len, b'-');
        }
        non_gap_counts.push(non_gap);
        orig_indices.push(orig_idx);
    }

    if orig_indices.is_empty() {
        return None;
    }
    Some(HhfilterMatchPool {
        ref_cols_len,
        match_cols_flat,
        non_gap_counts,
        orig_indices,
    })
}

fn hhfilter_stage1_prune_identity(
    pool: &HhfilterMatchPool,
    max_seq_identity: u8,
    max_depth: usize,
) -> Vec<usize> {
    let pool_rows = pool.orig_indices.len();
    let stop_at_max_depth = max_depth >= HHFILTER_MAX_POOL_ROWS;
    if max_seq_identity >= 100 {
        let keep = if stop_at_max_depth {
            pool_rows.min(max_depth)
        } else {
            pool_rows
        };
        return (0..keep).collect();
    }

    let mut nr_pool = Vec::with_capacity(pool_rows.min(max_depth));
    nr_pool.push(0);

    for pool_idx in 1..pool_rows {
        if stop_at_max_depth && nr_pool.len() >= max_depth {
            break;
        }
        let cand_cols = pool.row_cols(pool_idx);
        let too_similar = nr_pool.iter().any(|&acc_idx| {
            pvault_core::simd::a3m_match_identity_pct(cand_cols, pool.row_cols(acc_idx))
                > max_seq_identity
        });
        if !too_similar {
            nr_pool.push(pool_idx);
        }
    }
    nr_pool
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HhfilterSelectionPhase {
    CoverageDeficit,
    FarthestPoint,
}

struct HhfilterStage2State<'a> {
    pool: &'a HhfilterMatchPool,
    tail: &'a [usize],
    col_cov: Vec<u32>,
    coverable_remaining: Vec<u32>,
    max_sim_to_selected: Vec<u8>,
    cov_hist: Vec<u32>,
    active_deficit_cols: Vec<usize>,
    cand_deficit_counts: Vec<u32>,
    target_col_cov: u32,
    min_domain_cols: usize,
}

impl<'a> HhfilterStage2State<'a> {
    const SELECTED_SENTINEL: u8 = u8::MAX;

    fn new(pool: &'a HhfilterMatchPool, nr_pool: &'a [usize], max_depth: usize) -> Self {
        let ref_cols_len = pool.ref_cols_len;
        let tail = &nr_pool[1..];
        let q_cols = pool.row_cols(nr_pool[0]);

        let mut col_cov = vec![0u32; ref_cols_len];
        for (slot, &b) in col_cov.iter_mut().zip(q_cols.iter()) {
            if b != b'-' {
                *slot = 1;
            }
        }

        let mut coverable_remaining = vec![0u32; ref_cols_len];
        for &p_idx in tail {
            for (rem, &b) in coverable_remaining
                .iter_mut()
                .zip(pool.row_cols(p_idx).iter())
            {
                if b != b'-' {
                    *rem += 1;
                }
            }
        }

        let max_sim_to_selected: Vec<u8> = tail
            .iter()
            .map(|&p_idx| pvault_core::simd::a3m_match_identity_pct(pool.row_cols(p_idx), q_cols))
            .collect();

        let target_col_cov_usize = (max_depth / 2).max(2).min(max_depth);
        let target_col_cov = u32::try_from(target_col_cov_usize).unwrap_or(u32::MAX);
        let min_domain_cols = (ref_cols_len / 10).clamp(1, 15).min(ref_cols_len);

        Self {
            pool,
            tail,
            col_cov,
            coverable_remaining,
            max_sim_to_selected,
            cov_hist: vec![0u32; target_col_cov_usize],
            active_deficit_cols: Vec::with_capacity(ref_cols_len),
            cand_deficit_counts: vec![0u32; tail.len()],
            target_col_cov,
            min_domain_cols,
        }
    }

    fn resolve_selection_phase(&mut self) -> HhfilterSelectionPhase {
        self.cov_hist.fill(0);
        let mut total_under_target = 0usize;
        for (&cov, &rem) in self.col_cov.iter().zip(self.coverable_remaining.iter()) {
            if rem > 0 && cov < self.target_col_cov {
                self.cov_hist[cov as usize] += 1;
                total_under_target += 1;
            }
        }
        if total_under_target < self.min_domain_cols {
            return HhfilterSelectionPhase::FarthestPoint;
        }

        let mut cum = 0usize;
        let mut level_tau = self.target_col_cov.saturating_sub(1);
        for (tau, &cnt) in self.cov_hist.iter().enumerate() {
            cum += cnt as usize;
            if cum >= self.min_domain_cols {
                level_tau = u32::try_from(tau).unwrap_or(level_tau);
                break;
            }
        }

        self.active_deficit_cols.clear();
        for (col_idx, (&cov, &rem)) in self
            .col_cov
            .iter()
            .zip(self.coverable_remaining.iter())
            .enumerate()
        {
            if rem > 0 && cov <= level_tau {
                self.active_deficit_cols.push(col_idx);
            }
        }
        HhfilterSelectionPhase::CoverageDeficit
    }

    fn pick_coverage_deficit_candidate(&mut self) -> Option<usize> {
        let mut max_cand_deficit = 0u32;
        for (pos, &sim) in self.max_sim_to_selected.iter().enumerate() {
            if sim == Self::SELECTED_SENTINEL {
                self.cand_deficit_counts[pos] = 0;
                continue;
            }
            let row = self.pool.row_cols(self.tail[pos]);
            let mut covered = 0u32;
            for &col_idx in &self.active_deficit_cols {
                if row[col_idx] != b'-' {
                    covered += 1;
                }
            }
            self.cand_deficit_counts[pos] = covered;
            if covered > max_cand_deficit {
                max_cand_deficit = covered;
            }
        }

        let min_domain_u32 = u32::try_from(self.min_domain_cols).unwrap_or(u32::MAX);
        let elig_floor = max_cand_deficit
            .div_ceil(2)
            .max(min_domain_u32)
            .min(max_cand_deficit);

        let mut best_pos: Option<usize> = None;
        let mut best_key = (
            u8::MAX,
            std::cmp::Reverse(0u32),
            std::cmp::Reverse(0u32),
            usize::MAX,
        );
        for (pos, (&sim, &deficit_cov)) in self
            .max_sim_to_selected
            .iter()
            .zip(self.cand_deficit_counts.iter())
            .enumerate()
        {
            if sim == Self::SELECTED_SENTINEL || deficit_cov < elig_floor {
                continue;
            }
            let p_idx = self.tail[pos];
            let key = (
                sim,
                std::cmp::Reverse(deficit_cov),
                std::cmp::Reverse(self.pool.non_gap_counts[p_idx]),
                self.pool.orig_indices[p_idx],
            );
            if best_pos.is_none() || key < best_key {
                best_key = key;
                best_pos = Some(pos);
            }
        }
        best_pos
    }

    fn pick_farthest_point_candidate(&self) -> Option<usize> {
        let mut best_pos: Option<usize> = None;
        let mut best_key = (u8::MAX, std::cmp::Reverse(0u32), usize::MAX);
        for (pos, &sim) in self.max_sim_to_selected.iter().enumerate() {
            if sim == Self::SELECTED_SENTINEL {
                continue;
            }
            let p_idx = self.tail[pos];
            let key = (
                sim,
                std::cmp::Reverse(self.pool.non_gap_counts[p_idx]),
                self.pool.orig_indices[p_idx],
            );
            if best_pos.is_none() || key < best_key {
                best_key = key;
                best_pos = Some(pos);
            }
        }
        best_pos
    }

    fn commit_selection(&mut self, chosen_pos: usize, update_sims: bool) -> usize {
        self.max_sim_to_selected[chosen_pos] = Self::SELECTED_SENTINEL;
        let chosen_pool_idx = self.tail[chosen_pos];
        let chosen_cols = self.pool.row_cols(chosen_pool_idx);
        for ((cov, rem), &b) in self
            .col_cov
            .iter_mut()
            .zip(self.coverable_remaining.iter_mut())
            .zip(chosen_cols.iter())
        {
            if b != b'-' {
                *cov += 1;
                *rem = rem.saturating_sub(1);
            }
        }
        if update_sims {
            for (pos, sim_slot) in self.max_sim_to_selected.iter_mut().enumerate() {
                if *sim_slot == Self::SELECTED_SENTINEL {
                    continue;
                }
                let sim = pvault_core::simd::a3m_match_identity_pct(
                    self.pool.row_cols(self.tail[pos]),
                    chosen_cols,
                );
                if sim > *sim_slot {
                    *sim_slot = sim;
                }
            }
        }
        chosen_pool_idx
    }
}

/// Custom `hhfilter -diff`-inspired (Söding HH-suite; not Steinegger et al. 2019) Stage-2
/// diversity selection over the Stage-1 non-redundant pool (`INV-HHFILTER-COLDIFF-2`).
///
/// Executes a two-phase heuristic tailored for multi-domain coverage: (1) flat 1D per-column
/// coverage-deficit water-filling (`target_col_cov = clamp(max_depth / 2, 2, max_depth)`,
/// `min_domain_cols = clamp(L / 10, 1, 15)`) with overhang immunity, transitioning to
/// (2) greedy farthest-point sequence diversity once all coverable domain blocks reach target depth.
fn hhfilter_stage2_per_column_diff(
    pool: &HhfilterMatchPool,
    nr_pool: &[usize],
    max_depth: usize,
) -> Vec<usize> {
    let mut state = HhfilterStage2State::new(pool, nr_pool, max_depth);
    let mut selected = Vec::with_capacity(max_depth);
    selected.push(nr_pool[0]);

    for _ in 1..max_depth {
        let chosen_pos = match state.resolve_selection_phase() {
            HhfilterSelectionPhase::CoverageDeficit => state.pick_coverage_deficit_candidate(),
            HhfilterSelectionPhase::FarthestPoint => state.pick_farthest_point_candidate(),
        };
        let Some(pos) = chosen_pos else {
            break;
        };
        let need_more = selected.len() + 1 < max_depth;
        let chosen_pool_idx = state.commit_selection(pos, need_more);
        selected.push(chosen_pool_idx);
        if !need_more {
            break;
        }
    }
    selected
}

fn hhfilter_select_indices<'a, I>(
    num_rows: usize,
    seq_iter: I,
    max_seq_identity: u8,
    max_depth: usize,
) -> Vec<usize>
where
    I: Iterator<Item = &'a [u8]>,
{
    if max_depth == 0 || num_rows == 0 {
        return Vec::new();
    }
    let Some(pool) = extract_hhfilter_match_pool(num_rows, seq_iter, max_depth) else {
        return Vec::new();
    };
    let pool_rows = pool.orig_indices.len();
    if max_depth == 1 || pool_rows == 1 {
        return vec![pool.orig_indices[0]];
    }
    if pool.ref_cols_len == 0 {
        return pool.orig_indices[..pool_rows.min(max_depth)].to_vec();
    }

    let nr_pool = hhfilter_stage1_prune_identity(&pool, max_seq_identity, max_depth);
    let selected_pool_indices = if nr_pool.len() > max_depth {
        hhfilter_stage2_per_column_diff(&pool, &nr_pool, max_depth)
    } else {
        nr_pool
    };
    selected_pool_indices
        .into_iter()
        .map(|p_idx| pool.orig_indices[p_idx])
        .collect()
}

fn subclade_select_indices<'a, I>(
    num_rows: usize,
    seq_iter: I,
    num_subclades: NonZeroU8,
    target_clade_idx: u8,
) -> Vec<usize>
where
    I: Iterator<Item = &'a [u8]>,
{
    let k = usize::from(num_subclades.get()).max(1);
    if num_rows <= 1 || k <= 1 {
        return (0..num_rows).collect();
    }
    let Some((ref_cols_len, match_cols_flat)) = extract_flat_match_columns(num_rows, seq_iter)
    else {
        return Vec::new();
    };
    if ref_cols_len == 0 {
        return (0..num_rows).collect();
    }

    let gap = pvault_core::epistasis::FLAT_MSA_GAP_BYTE;
    let total_homologs = num_rows - 1;
    let mut all_homolog_flat = vec![gap; total_homologs * ref_cols_len];
    for r in 0..total_homologs {
        let src = &match_cols_flat[(r + 1) * ref_cols_len..(r + 2) * ref_cols_len];
        let dst = &mut all_homolog_flat[r * ref_cols_len..(r + 1) * ref_cols_len];
        for (out_b, &ascii) in dst.iter_mut().zip(src.iter()) {
            *out_b = Residue::from_ascii(ascii)
                .and_then(pvault_core::epistasis::canonical_aa_index)
                .map_or(gap, |idx| u8::try_from(idx).unwrap_or(gap));
        }
    }

    // For large MSAs (> 1,024 rows), canonically sort homologs by intrinsic key before striding
    // down to `AF_CLUSTER_MAX_ROWS - 1` so clustering stays O(1) RAM and 100% N!-permutation invariant.
    let cfg = AfClusterDbscanConfig::new(num_subclades, target_clade_idx);
    let max_h = cfg.max_clustered_rows.saturating_sub(1).max(1);
    let (sampled_orig_rows, sampled_flat): (Vec<usize>, Vec<u8>) = if total_homologs > max_h {
        let canon = canonical_row_permutation(&all_homolog_flat, total_homologs, ref_cols_len);
        let mut orig_rows = Vec::with_capacity(max_h);
        let mut flat = Vec::with_capacity(max_h * ref_cols_len);
        for s in 0..max_h {
            let h = canon[(s * total_homologs) / max_h];
            orig_rows.push(h + 1);
            flat.extend_from_slice(&all_homolog_flat[h * ref_cols_len..(h + 1) * ref_cols_len]);
        }
        (orig_rows, flat)
    } else {
        ((1..num_rows).collect(), all_homolog_flat)
    };

    let n_h = sampled_orig_rows.len();
    let dbscan =
        run_afcluster_dbscan_on_flat_msa(&sampled_flat, n_h, ref_cols_len, cfg.min_samples);
    let chosen: &[u32] = match &dbscan {
        AfClusterDbscanResult::Clustered { .. } => {
            let n_clades = dbscan.clade_count().max(1);
            let pick = usize::from(cfg.target_clade_idx) % n_clades;
            dbscan.clade_slice(pick).unwrap_or(&[])
        }
        AfClusterDbscanResult::DegenerateSingleClade { member_indices } => {
            member_indices.as_slice()
        }
    };

    let mut selected = Vec::with_capacity(chosen.len() + 1);
    selected.push(0usize);
    for &h_idx in chosen {
        if let Some(&orig_row) = sampled_orig_rows.get(h_idx as usize) {
            selected.push(orig_row);
        }
    }
    selected
}

fn collect_exported_rows_by_indices(
    rows: Vec<ExportedA3mRow>,
    accepted_indices: &[usize],
) -> Vec<ExportedA3mRow> {
    let mut selected = Vec::with_capacity(accepted_indices.len());
    let mut opt_rows: Vec<Option<ExportedA3mRow>> = rows.into_iter().map(Some).collect();
    for &idx in accepted_indices {
        if let Some(r) = opt_rows.get_mut(idx).and_then(Option::take) {
            selected.push(r);
        }
    }
    selected
}

/// Applies deterministic `hhfilter` (`MaxDiversityHhfilter`) or AF-Cluster (`SubCladeAfCluster`)
/// subsampling over exported `.a3m` rows.
#[must_use]
pub fn subsample_exported_a3m_rows(
    rows: Vec<ExportedA3mRow>,
    subsampling: MsaSubsamplingMode,
) -> Vec<ExportedA3mRow> {
    match subsampling {
        MsaSubsamplingMode::TopIdentity => rows,
        MsaSubsamplingMode::MaxDiversityHhfilter {
            max_seq_identity,
            target_depth,
        } => {
            let max_depth = usize::from(target_depth.get()).max(1);
            if rows.len() <= 1 || (rows.len() <= max_depth && max_seq_identity.get() >= 100) {
                let mut r = rows;
                r.truncate(max_depth);
                return r;
            }
            let accepted_indices = hhfilter_select_indices(
                rows.len(),
                rows.iter().map(|r| r.a3m_ascii.as_slice()),
                max_seq_identity.get(),
                max_depth,
            );
            collect_exported_rows_by_indices(rows, &accepted_indices)
        }
        MsaSubsamplingMode::SubCladeAfCluster {
            num_subclades,
            target_clade_idx,
        } => {
            let accepted_indices = subclade_select_indices(
                rows.len(),
                rows.iter().map(|r| r.a3m_ascii.as_slice()),
                num_subclades,
                target_clade_idx,
            );
            collect_exported_rows_by_indices(rows, &accepted_indices)
        }
    }
}

fn collect_slab_rows_by_indices(
    slab: &ExportedA3mSlab,
    accepted_indices: &[usize],
) -> ExportedA3mSlab {
    let mut flat_refs: Vec<(&ExportedA3mRowSpan, &str, &[u8])> = Vec::with_capacity(slab.len());
    flat_refs.extend(slab.iter_rows());

    let mut out_chunks = Vec::new();
    let mut cur = A3mChunkSlab {
        rows: Vec::with_capacity(accepted_indices.len()),
        buf: Vec::new(),
    };
    let mut total_rows = 0usize;
    for &idx in accepted_indices {
        let Some(&(span, hdr, seq)) = flat_refs.get(idx) else {
            continue;
        };
        if !cur.rows.is_empty()
            && cur
                .buf
                .len()
                .saturating_add(hdr.len())
                .saturating_add(seq.len())
                > (u32::MAX as usize) / 2
        {
            out_chunks.push(std::mem::take(&mut cur));
        }
        if cur
            .push_row_slices(span.seq_id, hdr.as_bytes(), seq)
            .is_ok()
        {
            total_rows += 1;
        }
    }
    if !cur.rows.is_empty() {
        out_chunks.push(cur);
    }
    ExportedA3mSlab {
        chunks: out_chunks,
        total_rows,
    }
}

/// Applies deterministic `hhfilter` (`MaxDiversityHhfilter`) or AF-Cluster (`SubCladeAfCluster`)
/// subsampling directly over an [`ExportedA3mSlab`] without per-row heap allocations.
#[must_use]
pub fn subsample_exported_a3m_slab(
    slab: ExportedA3mSlab,
    subsampling: MsaSubsamplingMode,
) -> ExportedA3mSlab {
    match subsampling {
        MsaSubsamplingMode::TopIdentity => slab,
        MsaSubsamplingMode::MaxDiversityHhfilter {
            max_seq_identity,
            target_depth,
        } => {
            let max_depth = usize::from(target_depth.get()).max(1);
            if slab.len() <= 1 || (slab.len() <= max_depth && max_seq_identity.get() >= 100) {
                let mut s = slab;
                s.truncate_rows(max_depth);
                return s;
            }
            let accepted_indices = hhfilter_select_indices(
                slab.len(),
                slab.iter_rows().map(|(_, _, seq)| seq),
                max_seq_identity.get(),
                max_depth,
            );
            collect_slab_rows_by_indices(&slab, &accepted_indices)
        }
        MsaSubsamplingMode::SubCladeAfCluster {
            num_subclades,
            target_clade_idx,
        } => {
            let accepted_indices = subclade_select_indices(
                slab.len(),
                slab.iter_rows().map(|(_, _, seq)| seq),
                num_subclades,
                target_clade_idx,
            );
            collect_slab_rows_by_indices(&slab, &accepted_indices)
        }
    }
}

/// Allocates a global row budget (`max_total`) across $K$ clusters with upper bounds `capacities[k]`
/// using pre-decode stratified water-filling (`INV-CF-STRATIFIED-SELECT-2`):
/// 1. Every non-empty cluster (`capacities[k] >= 1`) receives `1` base row (its centroid) up to `max_total`.
/// 2. Any remaining budget is water-filled evenly across clusters with spare capacity (`quotas[k] < capacities[k]`),
///    giving priority to higher-ranked (earlier) clusters on remainder ties.
#[must_use]
pub fn compute_stratified_cluster_quotas(capacities: &[usize], max_total: usize) -> Vec<usize> {
    let mut quotas = vec![0usize; capacities.len()];
    if max_total == 0 || capacities.is_empty() {
        return quotas;
    }

    let mut remaining = max_total;
    for (q, &cap) in quotas.iter_mut().zip(capacities.iter()) {
        if remaining == 0 {
            break;
        }
        if cap > 0 {
            *q = 1;
            remaining -= 1;
        }
    }

    while remaining > 0 {
        let active_count = quotas
            .iter()
            .zip(capacities.iter())
            .filter(|(q, cap)| **q < **cap)
            .count();
        if active_count == 0 {
            break;
        }
        let step = (remaining / active_count).max(1);
        for (q, &cap) in quotas.iter_mut().zip(capacities.iter()) {
            if remaining == 0 {
                break;
            }
            if *q < cap {
                let add = step.min(cap - *q).min(remaining);
                *q += add;
                remaining -= add;
            }
        }
    }
    quotas
}

/// Selects up to `quota` evenly strided `SeqId`s from a contiguous cluster range
/// `[first_seq_id .. first_seq_id + member_count)`, always anchoring `idx_0 = first_seq_id` (the centroid)
/// and spanning the full identity gradient `(i * (m - 1)) / (q - 1)` (`INV-CF-STRATIFIED-SELECT-2`).
#[must_use]
pub fn select_strided_range_ids(
    first_seq_id: u32,
    member_count: u32,
    quota: usize,
    emitted_seq_ids: &RoaringBitmap,
) -> Vec<u32> {
    let m = member_count as usize;
    let q = quota.min(m);
    if q == 0 {
        return Vec::new();
    }
    let end_seq_id = first_seq_id.saturating_add(member_count);
    let mut out = Vec::with_capacity(q);
    if q == 1 {
        for cand in first_seq_id..end_seq_id {
            if !emitted_seq_ids.contains(cand) {
                out.push(cand);
                break;
            }
        }
        return out;
    }

    let m_minus_1 = (m - 1) as u64;
    let q_minus_1 = (q - 1) as u64;
    for i in 0..q {
        let rel_offset = ((i as u64) * m_minus_1) / q_minus_1;
        let rel_u32 = u32::try_from(rel_offset).unwrap_or(member_count.saturating_sub(1));
        let mut cand = first_seq_id.saturating_add(rel_u32);
        if let Some(&prev) = out.last()
            && cand <= prev
        {
            cand = prev.saturating_add(1);
        }
        while cand < end_seq_id && emitted_seq_ids.contains(cand) {
            cand = cand.saturating_add(1);
        }
        if cand >= end_seq_id {
            break;
        }
        out.push(cand);
    }
    out
}

/// Selects up to `quota` evenly strided `SeqId`s from a pre-filtered sorted slice of candidate IDs.
#[must_use]
pub fn select_strided_slice_ids(candidates: &[u32], quota: usize) -> Vec<u32> {
    let m = candidates.len();
    let q = quota.min(m);
    if q == 0 {
        return Vec::new();
    }
    if q == m {
        return candidates.to_vec();
    }
    if q == 1 {
        return vec![candidates[0]];
    }
    let mut out = Vec::with_capacity(q);
    let m_minus_1 = (m - 1) as u64;
    let q_minus_1 = (q - 1) as u64;
    let mut last_idx: Option<usize> = None;
    for i in 0..q {
        let raw_idx = usize::try_from(((i as u64) * m_minus_1) / q_minus_1).unwrap_or(m - 1);
        let idx = last_idx.map_or(raw_idx, |prev| raw_idx.max(prev + 1));
        if idx >= m {
            break;
        }
        out.push(candidates[idx]);
        last_idx = Some(idx);
    }
    out
}

const LOW_COV_BUCKET_IDX: usize = 10;
const NUM_RANGE_BUCKETS: usize = 11;

#[inline]
fn classify_member_decile_bucket(
    seq_dir: &pvault_storage::format::SeqDirView<'_>,
    cluster_id: ClusterId,
    first_seq_id: u32,
    raw_id: u32,
    hit_cov_query: u8,
) -> usize {
    let Some(sid) = SeqId::new(raw_id) else {
        return 9;
    };
    let Some((_, pct_id_to_centroid, cov_to_centroid)) =
        seq_dir.member_delta_attrs(sid, cluster_id, first_seq_id)
    else {
        return 9;
    };
    let cov_ok = if hit_cov_query >= 70 {
        ((u16::from(hit_cov_query) * u16::from(cov_to_centroid)) / 100) >= 45
    } else {
        cov_to_centroid >= 35
    };
    if cov_ok {
        (usize::from(pct_id_to_centroid) / 10).min(9)
    } else {
        LOW_COV_BUCKET_IDX
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "member_count <= u32::MAX so bucket counts and quotas fit in u32"
)]
fn compute_coverage_aware_bucket_quotas(
    counts: &[u32; NUM_RANGE_BUCKETS],
    rem_quota: usize,
) -> [u32; NUM_RANGE_BUCKETS] {
    let high_cov_total: usize = counts[..LOW_COV_BUCKET_IDX]
        .iter()
        .map(|&c| c as usize)
        .sum();
    let mut bucket_quotas = [0u32; NUM_RANGE_BUCKETS];
    if high_cov_total >= rem_quota {
        let decile_caps: [usize; LOW_COV_BUCKET_IDX] = core::array::from_fn(|b| counts[b] as usize);
        let decile_quotas = compute_stratified_cluster_quotas(&decile_caps, rem_quota);
        for (b, dq) in decile_quotas.into_iter().enumerate() {
            bucket_quotas[b] = dq as u32;
        }
    } else {
        bucket_quotas[..LOW_COV_BUCKET_IDX].copy_from_slice(&counts[..LOW_COV_BUCKET_IDX]);
        let low_rem = rem_quota
            .saturating_sub(high_cov_total)
            .min(counts[LOW_COV_BUCKET_IDX] as usize);
        bucket_quotas[LOW_COV_BUCKET_IDX] = low_rem as u32;
    }
    bucket_quotas
}

/// Zero-intermediate-allocation two-pass coverage-aware 10-decile water-filling member selector
/// (`INV-COLLAPSE-ALLOC-ZERO-1` & `INV-EXPORT-DECILE-WATERFILL-1`).
///
/// Pass 1 tallies per-decile counts (`[u32; 11]`) on the stack by reading `SeqDirView::member_delta`
/// directly; Pass 2 streams selected `SeqId`s in ascending order into a single pre-sized `Vec<u32>`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "strided ordinal index < counts[b] <= u32::MAX fits in u32"
)]
pub fn select_coverage_aware_range_ids<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    meta: &RawClusterMeta,
    hit_cov_query: u8,
    quota: usize,
    emitted_seq_ids: &RoaringBitmap,
) -> Vec<u32> {
    let m = meta.member_count as usize;
    let q = quota.min(m);
    if q == 0 {
        return Vec::new();
    }
    if m <= q {
        return select_strided_range_ids(meta.first_seq_id, meta.member_count, q, emitted_seq_ids);
    }
    let view = reader.index_view();
    let seq_dir = view.seq_dir();
    let end_seq_id = meta.first_seq_id.saturating_add(meta.member_count);
    let mut counts = [0u32; NUM_RANGE_BUCKETS];
    let mut has_centroid = false;

    for raw_id in meta.first_seq_id..end_seq_id {
        if emitted_seq_ids.contains(raw_id) {
            continue;
        }
        if raw_id == meta.first_seq_id {
            has_centroid = true;
            continue;
        }
        let b = classify_member_decile_bucket(
            &seq_dir,
            cluster_id,
            meta.first_seq_id,
            raw_id,
            hit_cov_query,
        );
        counts[b] = counts[b].saturating_add(1);
    }

    let mut selected = Vec::with_capacity(q);
    if has_centroid {
        selected.push(meta.first_seq_id);
    }
    let rem_quota = q.saturating_sub(selected.len());
    if rem_quota == 0 {
        return selected;
    }

    let bucket_quotas = compute_coverage_aware_bucket_quotas(&counts, rem_quota);
    let mut seen_ord = [0u32; NUM_RANGE_BUCKETS];
    let mut emitted_in_bucket = [0u32; NUM_RANGE_BUCKETS];
    let mut next_target_ord: [u32; NUM_RANGE_BUCKETS] =
        core::array::from_fn(|b| if bucket_quotas[b] > 0 { 0 } else { u32::MAX });

    for raw_id in meta.first_seq_id.saturating_add(1)..end_seq_id {
        if emitted_seq_ids.contains(raw_id) {
            continue;
        }
        let b = classify_member_decile_bucket(
            &seq_dir,
            cluster_id,
            meta.first_seq_id,
            raw_id,
            hit_cov_query,
        );
        let ord = seen_ord[b];
        seen_ord[b] = ord.saturating_add(1);
        if ord != next_target_ord[b] {
            continue;
        }
        selected.push(raw_id);
        let k = emitted_in_bucket[b].saturating_add(1);
        emitted_in_bucket[b] = k;
        let dq = bucket_quotas[b];
        let b_len = counts[b];
        if k >= dq {
            next_target_ord[b] = u32::MAX;
        } else if dq >= b_len {
            next_target_ord[b] = ord.saturating_add(1);
        } else {
            let raw_next = ((u64::from(k) * u64::from(b_len - 1)) / u64::from(dq - 1)) as u32;
            let next_ord = raw_next.max(ord.saturating_add(1));
            next_target_ord[b] = if next_ord < b_len { next_ord } else { u32::MAX };
        }
    }

    selected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_ordinal_seq_header_matches_standard_formatting() {
        for raw_id in [0u32, 1, 9, 10, 42, 999_999, u32::MAX] {
            assert_eq!(
                format_ordinal_seq_header(raw_id, None),
                format!("seq_{raw_id}")
            );
            for clen in [0u16, 1, 128, u16::MAX] {
                assert_eq!(
                    format_ordinal_seq_header(raw_id, Some(clen)),
                    format!("seq_{raw_id}/1-{clen}")
                );
            }
        }
    }

    #[test]
    fn test_subclade_af_cluster_row_vs_slab_export_and_direct_subsample_parity() {
        use pvault_core::types::TopologyMode;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::writer::VaultWriter;
        use pvault_test_utils::parse_stockholm_stream;
        use std::io::Cursor;

        let sto = concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID SubCladeFam\n",
            "#=GF AC PF88888.1\n",
            "#=GS S0/1-12 OS Homo sapiens (OX=9606)\n",
            "#=GS S1/1-12 OS Mus musculus (OX=10090)\n",
            "#=GS S2/1-12 OS Danio rerio (OX=7955)\n",
            "#=GS S3/1-12 OS Drosophila melanogaster (OX=7227)\n",
            "#=GS S4/1-12 OS Escherichia coli (OX=562)\n",
            "#=GS S5/1-12 OS Bacillus subtilis (OX=1423)\n",
            "S0/1-12 ACDEFGHIKLMN\n",
            "S1/1-12 ACDEFGHIKLMA\n",
            "S2/1-12 ACDEFGHIKAAA\n",
            "S3/1-12 ACDEFGAAAAAA\n",
            "S4/1-12 ACDEAAAAAAAA\n",
            "S5/1-12 AAAAAAAAAAAA\n",
            "//\n"
        );
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subclade_parity.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("parse stockholm");
        writer.finish(&path).expect("finish vault");

        let reader =
            VaultReader::open(LocalMmapStorage::open(&path).expect("open")).expect("reader");
        let cid = ClusterId::new(0).expect("cid");
        let q_res: Vec<Residue> = b"ACDEFGHIKLMN"
            .iter()
            .map(|&b| Residue::from_ascii(b).expect("aa"))
            .collect();

        for clade_idx in 0..3u8 {
            let mode = MsaSubsamplingMode::SubCladeAfCluster {
                num_subclades: NonZeroU8::new(3).expect("3"),
                target_clade_idx: clade_idx,
            };
            for proj in [
                MsaProjectionMode::CentroidAnchored { cols: None },
                MsaProjectionMode::QueryProjected {
                    query: &q_res,
                    cols: None,
                },
            ] {
                let query = MsaExportQuery {
                    cluster_id: cid,
                    mode: proj,
                    max_rows: NonZeroU32::new(4),
                    header_format: MsaHeaderFormat::Accession,
                    ..Default::default()
                };
                let rows = reader
                    .export_cluster_a3m_subsampled(&query, mode)
                    .expect("row export");
                let slab = reader
                    .export_cluster_a3m_subsampled_slab(&query, mode)
                    .expect("slab export");
                let slab_rows = rows_from_exported_slab(&slab);
                assert_eq!(
                    rows, slab_rows,
                    "row vs slab SubCladeAfCluster parity failed for clade {clade_idx}"
                );
            }
        }

        // Direct subsample_exported_a3m_rows vs subsample_exported_a3m_slab parity
        let full_query = MsaExportQuery {
            cluster_id: cid,
            header_format: MsaHeaderFormat::Accession,
            ..Default::default()
        };
        let base_rows = reader
            .export_cluster_a3m_subsampled(&full_query, MsaSubsamplingMode::TopIdentity)
            .expect("base rows");
        let base_slab = reader
            .export_cluster_a3m_subsampled_slab(&full_query, MsaSubsamplingMode::TopIdentity)
            .expect("base slab");

        for clade_idx in 0..3u8 {
            let mode = MsaSubsamplingMode::SubCladeAfCluster {
                num_subclades: NonZeroU8::new(3).expect("3"),
                target_clade_idx: clade_idx,
            };
            let sub_rows = subsample_exported_a3m_rows(base_rows.clone(), mode);
            let sub_slab = subsample_exported_a3m_slab(base_slab.clone(), mode);
            assert_eq!(sub_rows, rows_from_exported_slab(&sub_slab));
            assert!(!sub_rows.is_empty() && sub_rows[0] == base_rows[0]);
        }
    }

    #[test]
    fn test_afcluster_dbscan_separates_iso_identity_clades_and_is_permutation_invariant() {
        // 40-col query: all 'A'
        // Clade A (8 seqs): 20 'C' + 20 'A' (exact 50% id to query, ~95% intra-clade id)
        // Clade B (8 seqs): 20 'A' + 20 'D' (exact 50% id to query, ~95% intra-clade id)
        let query = ExportedA3mRow {
            seq_id: None,
            header: "query".to_owned(),
            a3m_ascii: vec![b'A'; 40],
        };
        let mut rows = vec![query.clone()];
        for i in 0..8usize {
            let mut sa = vec![b'A'; 40];
            sa[..20].fill(b'C');
            sa[i] = b'E';
            rows.push(ExportedA3mRow {
                seq_id: None,
                header: format!("A_{i}"),
                a3m_ascii: sa,
            });
            let mut sb = vec![b'A'; 40];
            sb[20..].fill(b'D');
            sb[20 + i] = b'F';
            rows.push(ExportedA3mRow {
                seq_id: None,
                header: format!("B_{i}"),
                a3m_ascii: sb,
            });
        }

        let c0 = subsample_exported_a3m_rows(
            rows.clone(),
            MsaSubsamplingMode::SubCladeAfCluster {
                num_subclades: NonZeroU8::new(2).expect("2"),
                target_clade_idx: 0,
            },
        );
        let c1 = subsample_exported_a3m_rows(
            rows.clone(),
            MsaSubsamplingMode::SubCladeAfCluster {
                num_subclades: NonZeroU8::new(2).expect("2"),
                target_clade_idx: 1,
            },
        );
        assert_eq!(c0.len(), 9);
        assert_eq!(c1.len(), 9);
        assert_eq!(c0[0].header, "query");
        assert_eq!(c1[0].header, "query");
        let c0_is_a = c0[1..].iter().all(|r| r.header.starts_with("A_"));
        let c0_is_b = c0[1..].iter().all(|r| r.header.starts_with("B_"));
        let c1_is_a = c1[1..].iter().all(|r| r.header.starts_with("A_"));
        let c1_is_b = c1[1..].iter().all(|r| r.header.starts_with("B_"));
        assert!((c0_is_a && c1_is_b) || (c0_is_b && c1_is_a));

        // Exact N!-permutation invariance on reversed homolog order
        let mut rev_rows = vec![query];
        rev_rows.extend(rows[1..].iter().rev().cloned());
        let rev_c0 = subsample_exported_a3m_rows(
            rev_rows,
            MsaSubsamplingMode::SubCladeAfCluster {
                num_subclades: NonZeroU8::new(2).expect("2"),
                target_clade_idx: 0,
            },
        );
        let mut h_orig: Vec<&str> = c0.iter().map(|r| r.header.as_str()).collect();
        let mut h_rev: Vec<&str> = rev_c0.iter().map(|r| r.header.as_str()).collect();
        h_orig.sort_unstable();
        h_rev.sort_unstable();
        assert_eq!(h_orig, h_rev);
    }

    #[test]
    fn test_hhfilter_strict_id_never_backfills_above_max_seq_identity() {
        // 100-col alignment, max_seq_identity = 80, max_depth = 3:
        // Row 0 (accepted): all 'A' (100 A's)
        // Row 1 (accepted): 80 A's + 20 C's (80% id to Row 0 <= 80% -> accepted)
        // Row 2 (rejected): 81 A's + 19 C's (81% id to Row 0 > 80%, 99% id to Row 1)
        // Row 3 (rejected): 85 A's + 15 W's (85% id to Row 0 > 80%, 80% id to Row 1)
        // Strict HH-suite3 -id 80 must NEVER backfill rejected >80% sequences even when < max_depth.
        let row0 = vec![b'A'; 100];
        let mut row1 = vec![b'A'; 100];
        row1[80..].fill(b'C');
        let mut row2 = vec![b'A'; 100];
        row2[81..].fill(b'C');
        let mut row3 = vec![b'A'; 100];
        row3[85..].fill(b'W');

        let seqs: [&[u8]; 4] = [&row0, &row1, &row2, &row3];
        let selected = hhfilter_select_indices(4, seqs.into_iter(), 80, 3);
        assert_eq!(
            selected,
            vec![0, 1],
            "Strict -id 80 must return only the 2 non-redundant rows without backfilling"
        );
        for i in 0..selected.len() {
            for j in (i + 1)..selected.len() {
                assert!(
                    pvault_core::simd::a3m_match_identity_pct(seqs[selected[i]], seqs[selected[j]])
                        <= 80
                );
            }
        }
    }

    #[test]
    fn test_hhfilter_per_column_diff_preserves_sparse_domain_b_alongside_deep_domain_a() {
        // 2-domain protein (180 aa): Domain A = cols 0..140 (50 diverse homologs, ~35% id to query),
        // Domain B = cols 140..180 (5 distinct homologs, ~65% id to query -> would be 100% starved by
        // global farthest-point!). With max_depth = 12 and -id 90, all 5 Domain B homologs must be preserved.
        let alphabet = *b"CDEFGHIKLMNPQRSTVWY";
        let mut seqs: Vec<Vec<u8>> = Vec::with_capacity(56);
        seqs.push(vec![b'A'; 180]);

        for k in 0..50usize {
            let mut row = vec![b'-'; 180];
            for c in 0..140usize {
                row[c] = if c < 48 {
                    b'A'
                } else {
                    alphabet[(c + k * 5 + (k / 7)) % alphabet.len()]
                };
            }
            seqs.push(row);
        }
        for k in 0..5usize {
            let mut row = vec![b'-'; 180];
            for c in 140..180usize {
                row[c] = if c < 166 {
                    b'A'
                } else {
                    alphabet[(k * 3 + (c % 3)) % alphabet.len()]
                };
            }
            seqs.push(row);
        }

        let selected = hhfilter_select_indices(seqs.len(), seqs.iter().map(Vec::as_slice), 90, 12);
        let selected_repeat =
            hhfilter_select_indices(seqs.len(), seqs.iter().map(Vec::as_slice), 90, 12);
        assert_eq!(selected, selected_repeat, "Selection must be deterministic");
        assert_eq!(selected.len(), 12);
        assert_eq!(selected[0], 0);

        let domain_b_kept = selected
            .iter()
            .filter(|&&idx| (51..=55).contains(&idx))
            .count();
        let domain_a_kept = selected
            .iter()
            .filter(|&&idx| (1..=50).contains(&idx))
            .count();
        assert_eq!(
            domain_b_kept, 5,
            "All 5 sparse Domain B homologs must be preserved alongside deep Domain A, got {selected:?}"
        );
        assert_eq!(domain_a_kept, 6);

        for i in 0..selected.len() {
            for j in (i + 1)..selected.len() {
                let id = pvault_core::simd::a3m_match_identity_pct(
                    &seqs[selected[i]],
                    &seqs[selected[j]],
                );
                assert!(
                    id <= 90,
                    "Pair ({}, {}) exceeded max_seq_identity=90: {id}%",
                    selected[i],
                    selected[j]
                );
            }
        }
    }

    #[test]
    fn test_hhfilter_per_column_diff_balances_three_unequal_domains_and_prefers_gapped_remote() {
        // 1. 3-domain unequal-width MSA: A = 100 aa (20 seqs), B = 50 aa (10 seqs), C = 30 aa (5 seqs),
        //    max_depth = 12 -> narrowest Domain C must not be starved.
        let alphabet = *b"CDEFGHIKLMNPQRSTVWY";
        let mut tri_seqs: Vec<Vec<u8>> = vec![vec![b'A'; 180]];
        for k in 0..20usize {
            let mut row = vec![b'-'; 180];
            for c in 0..100usize {
                row[c] = if c < 35 {
                    b'A'
                } else {
                    alphabet[(c + k * 3) % alphabet.len()]
                };
            }
            tri_seqs.push(row);
        }
        for k in 0..10usize {
            let mut row = vec![b'-'; 180];
            for c in 100..150usize {
                row[c] = if c < 125 {
                    b'A'
                } else {
                    alphabet[(c + k * 5) % alphabet.len()]
                };
            }
            tri_seqs.push(row);
        }
        for k in 0..5usize {
            let mut row = vec![b'-'; 180];
            for c in 150..180usize {
                row[c] = if c < 168 {
                    b'A'
                } else {
                    alphabet[(c + k * 7) % alphabet.len()]
                };
            }
            tri_seqs.push(row);
        }
        let tri_sel =
            hhfilter_select_indices(tri_seqs.len(), tri_seqs.iter().map(Vec::as_slice), 90, 12);
        assert_eq!(tri_sel.len(), 12);
        let c_kept = tri_sel
            .iter()
            .filter(|&&idx| (31..=35).contains(&idx))
            .count();
        assert!(
            c_kept >= 3,
            "3-domain water-filling must keep >= 3 narrow Domain C homologs, got {c_kept} ({tri_sel:?})"
        );

        // 2. Single-domain MSA: 20 gapless close homologs (~80% id, 0 gaps) alongside 5 remote
        //    homologs (~30% id) with 1-5 internal deletions + 2-aa terminal trims (max_depth = 6).
        //    Diversity-first + overhang immunity must pick ALL 5 remote homologs over close homologs.
        let aa_close = *b"CDEFGHIKLM";
        let aa_remote = *b"PQRST";
        let mut gapped_seqs: Vec<Vec<u8>> = vec![vec![b'A'; 100]];
        for k in 0..20usize {
            let mut row = vec![b'A'; 100];
            let start = (k * 4) % 80;
            row[start..start + 20].fill(aa_close[k % aa_close.len()]);
            gapped_seqs.push(row);
        }
        for (r, &sub) in aa_remote.iter().enumerate() {
            let mut row = vec![b'A'; 100];
            row[30..].fill(sub);
            // 2-aa N-terminal and C-terminal trims + 1..=5 internal deletions
            row[0] = b'-';
            row[1] = b'-';
            row[98] = b'-';
            row[99] = b'-';
            for d in 0..=r {
                row[40 + d] = b'-';
            }
            gapped_seqs.push(row);
        }
        let gapped_sel = hhfilter_select_indices(
            gapped_seqs.len(),
            gapped_seqs.iter().map(Vec::as_slice),
            90,
            6,
        );
        assert_eq!(gapped_sel.len(), 6);
        assert_eq!(gapped_sel[0], 0);
        for remote_idx in 21..=25 {
            assert!(
                gapped_sel.contains(&remote_idx),
                "Gapped remote homolog row {remote_idx} must outrank gapless close homologs, got {gapped_sel:?}"
            );
        }
    }

    #[test]
    fn test_hhfilter_two_stage_diff_selects_remote_clades_over_leading_close_homologs() {
        // Query row 0: 100 'A's.
        // Rows 1..=20: 20 close homologs (75-85% id to query, mutually <= 90% id so all pass Stage 1 -id 90).
        // Rows 21..=25: 5 diverse remote homologs (30-40% id to query, distinct non-A alphabets).
        let aa_close = *b"CDEFGHIKLM";
        let aa_remote = *b"PQRST";
        let mut seqs: Vec<Vec<u8>> = Vec::with_capacity(26);
        seqs.push(vec![b'A'; 100]);

        for k in 0..20usize {
            let mut row = vec![b'A'; 100];
            // Mutate 15..=25 positions with distinct shifts so each close homolog is 75-85% id to query
            // and mutually <= 88% id from each other.
            let n_mut = 15 + (k % 11);
            let start = (k * 4) % (100 - n_mut);
            let sub = aa_close[k % aa_close.len()];
            row[start..start + n_mut].fill(sub);
            seqs.push(row);
        }
        for (r, &sub) in aa_remote.iter().enumerate() {
            let mut row = vec![b'A'; 100];
            // Keep 30 + 2*r matching A's (30-38% id to query), fill rest with distinct remote residue
            let keep = 30 + 2 * r;
            row[keep..].fill(sub);
            seqs.push(row);
        }

        let selected = hhfilter_select_indices(seqs.len(), seqs.iter().map(Vec::as_slice), 90, 6);
        assert_eq!(selected.len(), 6);
        assert_eq!(selected[0], 0, "Query row 0 must always remain anchored");
        for remote_idx in 21..=25 {
            assert!(
                selected.contains(&remote_idx),
                "Two-stage -diff must select remote homolog row {remote_idx}, got {selected:?}"
            );
        }

        // Verify strictly lower mean pairwise identity than input-order greedy [0, 1, 2, 3, 4, 5]
        let mean_pairwise = |idxs: &[usize]| -> f64 {
            let mut sum = 0u64;
            let mut cnt = 0u64;
            for i in 0..idxs.len() {
                for j in (i + 1)..idxs.len() {
                    sum += u64::from(pvault_core::simd::a3m_match_identity_pct(
                        &seqs[idxs[i]],
                        &seqs[idxs[j]],
                    ));
                    cnt += 1;
                }
            }
            (sum as f64) / (cnt as f64)
        };
        let div_mean = mean_pairwise(&selected);
        let greedy_mean = mean_pairwise(&[0, 1, 2, 3, 4, 5]);
        assert!(
            div_mean < greedy_mean - 30.0,
            "Two-stage -diff mean pairwise identity ({div_mean:.1}%) must be far below input-order greedy ({greedy_mean:.1}%)"
        );

        // Deterministic coverage tie-breaking: two candidates with identical 50% id to query,
        // row 2 has higher non-gap coverage (100 vs 60) -> row 2 wins ahead of row 1.
        let q = vec![b'A'; 100];
        let mut short_cand = vec![b'-'; 100];
        short_cand[..30].fill(b'A');
        short_cand[30..60].fill(b'W');
        let mut full_cand = vec![b'A'; 100];
        full_cand[50..].fill(b'Y');
        let tie_seqs: [&[u8]; 3] = [&q, &short_cand, &full_cand];
        assert_eq!(
            hhfilter_select_indices(3, tie_seqs.into_iter(), 90, 2),
            vec![0, 2]
        );

        // max_seq_identity = 100 still runs Stage-2 -diff diversity selection when rows > max_depth
        let sel_100 = hhfilter_select_indices(seqs.len(), seqs.iter().map(Vec::as_slice), 100, 6);
        assert_eq!(sel_100[0], 0);
        for remote_idx in 21..=25 {
            assert!(sel_100.contains(&remote_idx));
        }

        // Degenerate bounds & > HHFILTER_MAX_POOL_ROWS striding cap
        assert!(
            hhfilter_select_indices(seqs.len(), seqs.iter().map(Vec::as_slice), 90, 0).is_empty()
        );
        assert_eq!(
            hhfilter_select_indices(seqs.len(), seqs.iter().map(Vec::as_slice), 90, 1),
            vec![0]
        );
        let big_rows: Vec<[u8; 20]> = (0..2_200usize)
            .map(|i| {
                let mut r = [b'A'; 20];
                if i > 0 {
                    r[i % 20] = b'C';
                    r[(i / 20) % 20] = b'D';
                }
                r
            })
            .collect();
        let big_sel = hhfilter_select_indices(
            big_rows.len(),
            big_rows.iter().map(<[u8; 20]>::as_slice),
            100,
            16,
        );
        assert_eq!(big_sel.len(), 16);
        assert_eq!(big_sel[0], 0);
    }

    #[test]
    fn test_export_query_projected_clips_terminal_target_overhangs_and_preserves_span_bijection()
    -> anyhow::Result<()> {
        use pvault_core::types::TopologyMode;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::writer::VaultWriter;

        // Centroid is 28 aa; member M1 has a 4-aa leading insertion and 3-aa trailing insertion relative to centroid.
        // Query has a 6-aa unaligned N-terminal tag (`WWWWWW`) + centroid core (`q_start = 6 > 0`) + 6-aa C-terminal tag (`YYYYYY`).
        let core = "ACDEFGHIKLMNPQRSTVWYACDEFGHI";
        let query_str = format!("WWWWWW{core}YYYYYY");
        let a3m = format!(">C0\n{core}\n>M1\nmmmm{core}kkk\n");
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("overhang_clip.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        let cluster =
            pvault_ingest::a3m_ingest::build_cluster_from_a3m_bytes(a3m.as_bytes(), "OverhangFam")?
                .expect("cluster");
        writer.add_cluster(cluster)?;
        writer.finish(&path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&path)?)?;
        let q_res: Vec<Residue> = query_str.bytes().filter_map(Residue::from_ascii).collect();
        let query = MsaExportQuery {
            cluster_id: ClusterId::new(0).unwrap(),
            mode: MsaProjectionMode::QueryProjected {
                query: &q_res,
                cols: None,
            },
            header_format: MsaHeaderFormat::Accession,
            ..Default::default()
        };
        let rows = reader.export_cluster_a3m(&query)?;
        let m1_row = rows
            .iter()
            .find(|r| r.header.starts_with("M1"))
            .expect("M1 row");
        // Leading `mmmm` and trailing `kkk` terminal target overhangs must be clipped!
        assert!(
            !m1_row.a3m_ascii.iter().any(u8::is_ascii_lowercase),
            "Terminal lowercase target overhangs must be clipped in QueryProjected export, got '{}'",
            String::from_utf8_lossy(&m1_row.a3m_ascii)
        );
        // Verify INV-A3M-SPAN-BIJECTION-1: header `/start-end` matches exact non-gap residue count
        let (_, range_str) = m1_row
            .header
            .rsplit_once('/')
            .expect("header has /start-end");
        let (s_str, e_str) = range_str.split_once('-').expect("range has -");
        let s: usize = s_str.parse()?;
        let e: usize = e_str.parse()?;
        let non_gap = m1_row
            .a3m_ascii
            .iter()
            .filter(|&&b| b != b'-' && b != b'.')
            .count();
        assert_eq!(e - s + 1, non_gap);
        assert_eq!(
            s, 5,
            "Rebased member start must advance by 4 clipped leading residues (1 + 4 = 5)"
        );
        Ok(())
    }

    #[test]
    fn test_hhfilter_diff_tile_balanced_and_henikoff_homolog_only() {
        let gap = pvault_core::epistasis::FLAT_MSA_GAP_BYTE;
        let l_cols = 96usize; // 3 tiles of 32 aa
        // 40 sequences covering only Domain A (tiles 0..2), plus 8 sequences covering only Domain B (tile 2).
        let n_hom = 48usize;
        let mut hom_msa = vec![gap; n_hom * l_cols];
        for r in 0..40usize {
            for c in 0..64usize {
                hom_msa[r * l_cols + c] = u8::try_from((c + (r % 5)) % 20).expect("aa");
            }
        }
        for r in 40..48usize {
            for c in 64..96usize {
                hom_msa[r * l_cols + c] = u8::try_from((c + r * 3) % 20).expect("aa");
            }
        }

        let strat = MsaPoolingStrategy::HhfilterTileBalanced {
            max_id: Percentage::new(90).expect("90%"),
            target_depth: NonZeroU16::new(16).expect("16"),
            tile_len: NonZeroU16::new(32).expect("32"),
        };
        let sel = hhfilter_diff_tile_balanced_select(&hom_msa, n_hom, l_cols, strat);
        assert_eq!(sel.len(), 16);
        let domain_b_count = sel.iter().filter(|&&r| r >= 40).count();
        assert!(
            domain_b_count >= 4,
            "32-aa tile-balanced HHfilter -diff must preserve sparse Domain B alongside deep Domain A (got {domain_b_count}/16)"
        );

        // Digest & selection must be permutation-invariant to row order.
        let mut rev_msa = vec![gap; n_hom * l_cols];
        for r in 0..n_hom {
            let src = n_hom - 1 - r;
            rev_msa[r * l_cols..(r + 1) * l_cols]
                .copy_from_slice(&hom_msa[src * l_cols..(src + 1) * l_cols]);
        }
        assert_eq!(
            compute_homolog_pool_digest(&hom_msa, n_hom, l_cols),
            compute_homolog_pool_digest(&rev_msa, n_hom, l_cols)
        );

        // Henikoff weights: sum to 1.0, downweight redundant clones, safe on all-gap row.
        let mut h_msa = vec![gap; 6 * 8];
        for r in 0..4usize {
            for c in 0..8usize {
                h_msa[r * 8 + c] = 0; // 4 identical clones
            }
        }
        for c in 0..8usize {
            h_msa[4 * 8 + c] = 1; // 1 unique sequence
        }
        // row 5 stays all-gap
        let w = compute_henikoff_weights(&h_msa, 6, 8);
        assert_eq!(w.len(), 6);
        let sum: f64 = w.iter().copied().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert_eq!(w[5], 0.0, "all-gap row must have 0.0 Henikoff weight");
        assert!(
            w[4] > w[0] * 3.5,
            "unique sequence weight ({}) must strongly exceed redundant clone weight ({})",
            w[4],
            w[0]
        );
    }

    fn build_lane_g_drop_stats_vault() -> anyhow::Result<(
        tempfile::TempDir,
        VaultReader<pvault_storage::backend::LocalMmapStorage>,
    )> {
        use pvault_ingest::parse_a3m_stream;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::writer::VaultWriter;
        use std::io::Cursor;

        // 4-member cluster: centroid + 3 members (2 identical clones to trigger hhfilter dedup).
        let a3m = "\
#DropFam
>CENT_1
ACDEFGHIKLMNPQRSTVWYACDEFGHIKL
>MEM_CLONE_A
ACDEFGHIKLMNPQRSTVWYACDEFGHIKL
>MEM_CLONE_B
ACDEFGHIKLMNPQRSTVWYACDEFGHIKL
>MEM_DIV
ACDEFGHIKLMNPQRSTVWYWWWWWWWWWW
";
        let dir = tempfile::tempdir()?;
        let vp = dir.path().join("drop_stats.pvault");
        let mut writer = VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        parse_a3m_stream(Cursor::new(a3m.as_bytes()), "DropFam", |c| {
            writer.add_cluster(c)
        })?;
        writer.finish(&vp)?;
        let reader = VaultReader::open(LocalMmapStorage::open(&vp)?)?;
        Ok((dir, reader))
    }

    #[test]
    fn lane_g_msa_export_drop_stats_centroid_and_hhfilter() -> anyhow::Result<()> {
        use crate::reader::ClusterFacetFilter;

        let (_dir, reader) = build_lane_g_drop_stats_vault()?;
        let cid = ClusterId::new(0).expect("cid 0");
        let q0 = MsaExportQuery {
            cluster_id: cid,
            mode: MsaProjectionMode::CentroidAnchored { cols: None },
            filter: ClusterFacetFilter::default(),
            prosite_pattern: None,
            sdp_constraints: &[],
            max_rows: NonZeroU32::new(16),
            header_format: MsaHeaderFormat::Accession,
        };
        let (slab0, st0) = reader
            .export_cluster_a3m_subsampled_slab_with_stats(&q0, MsaSubsamplingMode::TopIdentity)?;
        assert_eq!(
            (
                st0.cluster_member_count,
                st0.written_member_count,
                st0.dropped_count
            ),
            (4, 4, 0)
        );
        assert_eq!(st0.drop_reason, None);
        assert_eq!(slab0.len(), 4);

        let hh = MsaSubsamplingMode::parse_spec("hhfilter", 128).expect("hhfilter");
        let (_, st_hh) = reader.export_cluster_a3m_subsampled_slab_with_stats(&q0, hh)?;
        assert_eq!(
            st_hh.written_member_count + st_hh.dropped_count,
            st_hh.cluster_member_count
        );
        assert!(st_hh.dropped_count >= 1);
        assert!(
            st_hh
                .drop_reason
                .as_deref()
                .is_some_and(|r| r.contains("hhfilter_dedup"))
        );
        Ok(())
    }

    #[test]
    fn lane_g_msa_export_drop_stats_query_projected() -> anyhow::Result<()> {
        use crate::reader::ClusterFacetFilter;
        use pvault_core::types::PercentageRange;

        let (_dir, reader) = build_lane_g_drop_stats_vault()?;
        let cid = ClusterId::new(0).expect("cid 0");
        let query_res: Vec<Residue> = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let q_proj0 = MsaExportQuery {
            cluster_id: cid,
            mode: MsaProjectionMode::QueryProjected {
                query: &query_res,
                cols: None,
            },
            filter: ClusterFacetFilter::default(),
            prosite_pattern: None,
            sdp_constraints: &[],
            max_rows: NonZeroU32::new(16),
            header_format: MsaHeaderFormat::Accession,
        };
        let (slab_p0, st_p0) = reader.export_cluster_a3m_subsampled_slab_with_stats(
            &q_proj0,
            MsaSubsamplingMode::TopIdentity,
        )?;
        assert_eq!(slab_p0.len(), 5, "QueryProjected includes synthetic >query");
        assert_eq!((st_p0.written_member_count, st_p0.dropped_count), (4, 0));
        assert_eq!(st_p0.drop_reason, None);

        let mut mask_3 = RoaringBitmap::new();
        for id in [0, 1, 3] {
            mask_3.insert(id);
        }
        let q_proj1 = MsaExportQuery {
            filter: ClusterFacetFilter {
                pct_id: PercentageRange::ALL,
                coverage: PercentageRange::ALL,
                candidate_seqs: Some(&mask_3),
                ..Default::default()
            },
            ..q_proj0.clone()
        };
        let (slab_p1, st_p1) = reader.export_cluster_a3m_subsampled_slab_with_stats(
            &q_proj1,
            MsaSubsamplingMode::TopIdentity,
        )?;
        assert_eq!(slab_p1.len(), 4, ">query + 3 members");
        assert_eq!((st_p1.written_member_count, st_p1.dropped_count), (3, 1));
        assert!(
            st_p1
                .drop_reason
                .as_deref()
                .is_some_and(|r| r.contains("where_or_constraint_filter"))
        );

        let empty_mask = RoaringBitmap::new();
        let q_proj_all = MsaExportQuery {
            filter: ClusterFacetFilter {
                pct_id: PercentageRange::ALL,
                coverage: PercentageRange::ALL,
                candidate_seqs: Some(&empty_mask),
                ..Default::default()
            },
            ..q_proj0
        };
        let (slab_pall, st_pall) = reader.export_cluster_a3m_subsampled_slab_with_stats(
            &q_proj_all,
            MsaSubsamplingMode::TopIdentity,
        )?;
        assert_eq!(slab_pall.len(), 1, "only synthetic >query Row 0");
        assert_eq!(
            (st_pall.written_member_count, st_pall.dropped_count),
            (0, 4)
        );
        assert!(st_pall.drop_reason.is_some());
        Ok(())
    }

    #[test]
    fn lane_g_msa_export_drop_stats_subclade_afcluster() -> anyhow::Result<()> {
        use crate::reader::ClusterFacetFilter;
        use pvault_ingest::parse_a3m_stream;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::writer::VaultWriter;
        use std::io::Cursor;

        // 8-member cluster with two clearly separated clades (A vs B) well below AF_CLUSTER_MAX_ROWS.
        let clade_a = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
        let clade_b = "WWWWWWWWWWWWWWWWWWWWYYYYYYYYYY";
        let a3m = format!(
            "#AfCladeFam\n>A0\n{clade_a}\n>A1\n{clade_a}\n>A2\n{clade_a}\n>A3\n{clade_a}\n\
             >B0\n{clade_b}\n>B1\n{clade_b}\n>B2\n{clade_b}\n>B3\n{clade_b}\n"
        );
        let dir = tempfile::tempdir()?;
        let vp = dir.path().join("af_clade_stats.pvault");
        let mut writer = VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        parse_a3m_stream(Cursor::new(a3m.as_bytes()), "AfCladeFam", |c| {
            writer.add_cluster(c)
        })?;
        writer.finish(&vp)?;
        let reader = VaultReader::open(LocalMmapStorage::open(&vp)?)?;
        let q = MsaExportQuery {
            cluster_id: ClusterId::new(0).expect("cid 0"),
            mode: MsaProjectionMode::CentroidAnchored { cols: None },
            filter: ClusterFacetFilter::default(),
            prosite_pattern: None,
            sdp_constraints: &[],
            max_rows: NonZeroU32::new(16),
            header_format: MsaHeaderFormat::Accession,
        };
        let sub = MsaSubsamplingMode::SubCladeAfCluster {
            num_subclades: core::num::NonZeroU8::new(2).expect("2"),
            target_clade_idx: 0,
        };
        let (_slab, st) = reader.export_cluster_a3m_subsampled_slab_with_stats(&q, sub)?;
        assert_eq!(st.cluster_member_count, 8);
        assert_eq!(
            st.after_pool_cap_count, 8,
            "Small cluster must not lose rows at pool_cap"
        );
        assert_eq!(
            st.written_member_count + st.dropped_count,
            st.cluster_member_count
        );
        assert!(st.dropped_count > 0, "Subclade 0/2 must drop clade B rows");
        let reason = st.drop_reason.as_deref().expect("drop_reason");
        assert!(
            reason.contains("subclade_afcluster"),
            "SubCladeAfCluster drops must report subclade_afcluster, got: {reason}"
        );
        assert!(
            !reason.contains("pool_cap"),
            "Small cluster must NOT falsely attribute subclade drops to pool_cap: {reason}"
        );
        Ok(())
    }

    #[test]
    fn wave1_filtered_hhfilter_uses_tax_stratified_pool_cap_and_4096_ceiling() -> anyhow::Result<()>
    {
        use crate::reader::ClusterFacetFilter;
        use pvault_ingest::parse_a3m_stream;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::writer::VaultWriter;
        use roaring::RoaringBitmap;
        use std::io::Cursor;

        // Build a 1,100-member cluster so filtered MaxDiversityHhfilter with target_depth=32
        // triggers `pool_cap = (32 * 8).clamp(1024, 4096) = 1024` via `stratify_cluster_member_ids`.
        assert_eq!(HHFILTER_MAX_POOL_ROWS, 4_096);
        let mut a3m = String::from("#BigStratFam\n>CENTROID OX=9606\nACDEFGHIKLMNPQRSTVWY\n");
        let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
        for i in 1..1_100usize {
            let mut seq = *b"ACDEFGHIKLMNPQRSTVWY";
            seq[i % 20] = alphabet[(i * 7 + 3) % 20];
            seq[(i * 3) % 20] = alphabet[(i * 5 + 1) % 20];
            let tax = if i < 1_080 { 9606 } else { 10_000 + i };
            let seq_str = std::str::from_utf8(&seq).expect("ascii");
            let _ = std::fmt::Write::write_fmt(
                &mut a3m,
                format_args!(">SEQ_{i:04} OX={tax}\n{seq_str}\n"),
            );
        }
        let dir = tempfile::tempdir()?;
        let vp = dir.path().join("wave1_strat_pool.pvault");
        let mut writer = VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        parse_a3m_stream(Cursor::new(a3m.as_bytes()), "BigStratFam", |c| {
            writer.add_cluster(c)
        })?;
        writer.finish(&vp)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vp)?)?;
        let mut bm = RoaringBitmap::new();
        for sid in 0..1_100u32 {
            bm.insert(sid);
        }
        let q = MsaExportQuery {
            cluster_id: ClusterId::new(0).expect("cid 0"),
            mode: MsaProjectionMode::CentroidAnchored { cols: None },
            filter: ClusterFacetFilter {
                candidate_seqs: Some(&bm),
                ..ClusterFacetFilter::default()
            },
            prosite_pattern: None,
            sdp_constraints: &[],
            max_rows: None,
            header_format: MsaHeaderFormat::Accession,
        };
        let sub = MsaSubsamplingMode::MaxDiversityHhfilter {
            max_seq_identity: Percentage::new(90).expect("90"),
            target_depth: core::num::NonZeroU16::new(32).expect("32"),
        };
        let (slab, st) = reader.export_cluster_a3m_subsampled_slab_with_stats(&q, sub)?;
        assert_eq!(st.cluster_member_count, 1_100);
        assert_eq!(st.after_pool_cap_count, 1_024);
        assert!(slab.total_rows >= 2);
        let reason = st.drop_reason.as_deref().expect("drop_reason");
        assert!(
            reason.contains("tax_stratified_pool_cap(cap=1024, -76)"),
            "Expected transparent tax_stratified_pool_cap drop reason, got: {reason}"
        );
        // With target_depth=512 (pool_cap = min(512*8, 4096) = 4096), all 1,100 rows enter hhfilter.
        let sub_deep = MsaSubsamplingMode::MaxDiversityHhfilter {
            max_seq_identity: Percentage::new(90).expect("90"),
            target_depth: core::num::NonZeroU16::new(512).expect("512"),
        };
        let (_slab_deep, st_deep) =
            reader.export_cluster_a3m_subsampled_slab_with_stats(&q, sub_deep)?;
        assert_eq!(st_deep.after_pool_cap_count, 1_100);
        Ok(())
    }

    #[test]
    fn test_msa_purity_canonical_cov_kleene_and_zero_reingest_export_reverify() -> anyhow::Result<()>
    {
        use crate::dsl::FilterExpr;
        use pvault_core::types::{Percentage, TopologyMode};
        use pvault_ingest::build_cluster_from_a3m_bytes;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::writer::VaultWriter;

        let pct = |v: u8| Percentage::new(v).expect("valid pct");

        // 1. Kleene three-valued logic & ABS(cov) parity checks.
        let expr_and = FilterExpr::parse("cov >= 80 AND tax_id = 9606")?;
        assert!(filter_expr_references_cov(&expr_and));
        assert!(filter_expr_may_match_canonical_cov(&expr_and, pct(80)));
        assert!(!filter_expr_may_match_canonical_cov(&expr_and, pct(60)));

        // OR branch on non-cov attribute MUST remain conservative (may match even at cov=60!).
        let expr_or = FilterExpr::parse("cov >= 80 OR tax_id = 9606")?;
        assert!(filter_expr_may_match_canonical_cov(&expr_or, pct(60)));

        // NOT (cov < 80) <=> cov >= 80 -> rejects 60, accepts 80.
        let expr_not = FilterExpr::parse("NOT (cov < 80)")?;
        assert!(!filter_expr_may_match_canonical_cov(&expr_not, pct(60)));
        assert!(filter_expr_may_match_canonical_cov(&expr_not, pct(80)));

        // ABS(cov - 90) <= 5 -> accepts 85..=95, rejects 60 and 96.
        let expr_abs = FilterExpr::parse("ABS(cov - 90) <= 5")?;
        assert!(filter_expr_references_cov(&expr_abs));
        assert!(filter_expr_may_match_canonical_cov(&expr_abs, pct(85)));
        assert!(filter_expr_may_match_canonical_cov(&expr_abs, pct(95)));
        assert!(!filter_expr_may_match_canonical_cov(&expr_abs, pct(60)));
        assert!(!filter_expr_may_match_canonical_cov(&expr_abs, pct(96)));

        // Non-cov expression skips re-verification entirely.
        let expr_tax = FilterExpr::parse("tax_id = 9606")?;
        assert!(!filter_expr_references_cov(&expr_tax));

        // 2. Build a synthetic legacy `.pvault` where member 1 (`G0KUT3_LEGACY`) has 40% X's
        // (60% canonical cov) but a legacy stored `cov_to_centroid = 94` (simulating pre-fix `.pvault`).
        let cent_str = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL"; // 50 aa
        let x_str = format!("{}{}", &cent_str[..30], "X".repeat(20)); // 60% canonical cov
        let clean_str = format!("V{}", &cent_str[1..]); // 100% canonical cov
        let a3m = format!(
            ">CENTROID_0 OX=9606\n{cent_str}\n\
             >G0KUT3_LEGACY OX=9606\n{x_str}\n\
             >CLEAN_MEMBER OX=9606\n{clean_str}\n"
        );
        let mut cl =
            build_cluster_from_a3m_bytes(a3m.as_bytes(), "LEGACY_X_FAM")?.expect("cluster");
        // Simulate legacy pre-fix `.pvault` on-disk metadata where X inflated stored cov to 94%!
        assert_eq!(cl.members[1].cov_to_centroid, 60);
        cl.members[1].cov_to_centroid = 94;

        let dir = tempfile::tempdir()?;
        let vp = dir.path().join("legacy_x_cov.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        writer.add_cluster(cl)?;
        writer.finish(&vp)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vp)?)?;
        let where_cov = FilterExpr::parse("cov >= 80")?;
        let q = MsaExportQuery {
            cluster_id: ClusterId::ZERO,
            mode: MsaProjectionMode::CentroidAnchored { cols: None },
            filter: ClusterFacetFilter::default(),
            prosite_pattern: None,
            sdp_constraints: &[],
            max_rows: NonZeroU32::new(2),
            header_format: MsaHeaderFormat::AccessionOnly,
        };
        let (slab, stats) = reader.export_cluster_a3m_subsampled_slab_with_stats_and_cov_filter(
            &q,
            MsaSubsamplingMode::TopIdentity,
            Some(&where_cov),
        )?;
        let hdrs: Vec<&str> = slab.iter_rows().map(|(_, h, _)| h).collect();
        assert_eq!(hdrs, vec!["CENTROID_0", "CLEAN_MEMBER"]);
        assert_eq!(stats.cluster_member_count, 3);
        assert_eq!(stats.written_member_count, 2);
        assert_eq!(stats.dropped_count, 1);
        let reason = stats.drop_reason.as_deref().expect("drop_reason");
        assert!(
            reason.contains("canonical_cov_reverify(-1)"),
            "Drop reason must attribute G0KUT3_LEGACY to canonical_cov_reverify(-1), got: {reason}"
        );
        // Zero-reingest conservation check: without cov reverify, G0KUT3_LEGACY would have filled slot 2!
        let (slab_no_reverify, _) = reader
            .export_cluster_a3m_subsampled_slab_with_stats(&q, MsaSubsamplingMode::TopIdentity)?;
        assert_eq!(slab_no_reverify.len(), 2);
        Ok(())
    }
}
