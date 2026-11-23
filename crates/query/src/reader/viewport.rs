//! Virtualized 2D MSA Viewport Tiles & Construct Pinning (`pvault_query::reader::viewport`).

use crate::reader::conservation::{ColumnConservationStats, MIN_VIOLATION_NON_GAP_COUNT};
use crate::reader::{CentroidProfile, CladeConservationProfile, VaultReader};
use core::num::NonZeroU16;
use pvault_codec::delta_codec::{DeltaDecodeContext, decode_record_to_a3m_sliced_with_lut_into};
use pvault_core::blosum::{BLOSUM62_BG_PROBS, BLOSUM62_SCORES};
use pvault_core::prosite::mark_catalytic_and_cofactor_conserved_residues;
use pvault_core::search::align_query_to_centroid;
use pvault_core::types::{
    CentroidCol, CentroidCol0, CentroidColSpan0, ClusterId, ClusterMemberRole, ConstructDefect,
    ConstructSpan1, DeltaOp, FrameProjection, MemberSpan1, ModelAtom, ModelAtomIdx0, Percentage,
    QueryCol0, RawClusterMeta, Residue, RowWindow, SeqId, SequenceDelta, TaxId,
};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::sync::LazyLock;

/// 1-based aligned query span and slice-offset telemetry for a pinned construct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedQuerySpanMeta {
    pub aligned_span: ConstructSpan1,
    pub query_len: NonZeroU16,
    pub slice_query_offset: u16,
}

/// Local domain-envelope projection distinguishing anchored homologous domain columns
/// from unaligned paralog overhangs and terminal loop noise (`INV-WAVE3-DOMAIN-ENVELOPE-5`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlignedDomainEnvelope {
    pub anchored_col_mask: Vec<bool>,
    pub anchored_centroid_span: Option<(usize, usize)>,
    pub anchored_query_span: Option<(u16, u16)>,
    pub aligned_domain_residues: u16,
}

impl AlignedDomainEnvelope {
    /// Computes the local 9-column (`[c - 4 ..= c + 4]`) domain anchor mask for `query` against `centroid`.
    #[must_use]
    pub fn compute(
        centroid: &[Residue],
        query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
    ) -> Self {
        let c_len = centroid.len().min(query_at_centroid_col.len());
        if c_len == 0 {
            return Self {
                anchored_col_mask: Vec::new(),
                anchored_centroid_span: None,
                anchored_query_span: None,
                aligned_domain_residues: 0,
            };
        }
        let min_aligned = c_len.min(5);
        let mut anchored_col_mask = vec![false; c_len];
        let mut first_c = None;
        let mut last_c = None;
        let mut anchored_count = 0u16;

        for c in 0..c_len {
            if query_at_centroid_col[c].is_none() {
                continue;
            }
            let lo = c.saturating_sub(4);
            let hi = (c + 4).min(c_len - 1);
            let mut aligned = 0usize;
            let mut ident = 0usize;
            for w in lo..=hi {
                if let Some((_, q_aa)) = query_at_centroid_col[w] {
                    aligned += 1;
                    if q_aa == centroid[w] {
                        ident += 1;
                    }
                }
            }
            let mut indel_transitions = 0usize;
            for w in lo..hi {
                let is_transition = match (query_at_centroid_col[w], query_at_centroid_col[w + 1]) {
                    (Some((qa, _)), Some((qb, _))) => qb.get() != qa.get().saturating_add(1),
                    (None, None) => false,
                    _ => true,
                };
                if is_transition {
                    indel_transitions += 1;
                }
            }
            if aligned >= min_aligned && indel_transitions <= 1 && ident * 100 >= aligned * 35 {
                anchored_col_mask[c] = true;
                first_c.get_or_insert(c);
                last_c = Some(c);
                anchored_count = anchored_count.saturating_add(1);
            }
        }

        let anchored_centroid_span = first_c.zip(last_c);
        let anchored_query_span = anchored_centroid_span.and_then(|(fc, lc)| {
            let fq = query_at_centroid_col[fc]?.0.get();
            let lq = query_at_centroid_col[lc]?.0.get();
            Some((fq, lq))
        });
        Self {
            anchored_col_mask,
            anchored_centroid_span,
            anchored_query_span,
            aligned_domain_residues: anchored_count,
        }
    }
}

/// Borrowed input specification for unified clade-conservation + cofactor-contact violation evaluation.
#[derive(Clone, Copy, Debug)]
pub struct ConstructViolationEvalSpec<'a> {
    pub query: &'a [Residue],
    pub centroid: &'a [Residue],
    pub clade_profile: Option<&'a CladeConservationProfile>,
    /// Projected, sorted `0-based` cluster centroid columns (`CentroidCol0`) carrying `.p3d` cofactor contacts
    /// (`INV-COFACTOR-AND-ENTROPY-3D-PROJ-1`).
    pub contact_positions: &'a [CentroidCol0],
    pub is_exact_vault_member: bool,
    /// `true` when the caller anchored an explicit reference cluster/parent (`cluster_selector`,
    /// `batch_construct_seqs`, `dms_span`, or MSA viewport inspection); `false` for unanchored
    /// standalone FASTA construct audits (`INV-WAVE5-CLADE-ENTROPY-1`).
    pub has_explicit_reference_parent: bool,
}

/// Projects raw `.p3d` `0-based` `ModelAtom` `cofactor_contact_positions` onto `0-based` cluster
/// centroid columns (`CentroidCol0`) via [`FrameProjection<ModelAtom, CentroidCol>`]
/// (`INV-COFACTOR-AND-ENTROPY-3D-PROJ-1`).
#[must_use]
pub fn project_model_atom_contacts_to_centroid_cols(
    active_3d_residues: &[Residue],
    centroid_residues: &[Residue],
    raw_atom_contacts: &[u16],
) -> Vec<CentroidCol0> {
    if raw_atom_contacts.is_empty() || active_3d_residues.is_empty() || centroid_residues.is_empty()
    {
        return Vec::new();
    }
    let proj =
        FrameProjection::<ModelAtom, CentroidCol>::build(active_3d_residues, centroid_residues);
    let mut out: Vec<CentroidCol0> = raw_atom_contacts
        .iter()
        .filter_map(|&raw_atom| ModelAtomIdx0::new(raw_atom).and_then(|a| proj.project_0based(a)))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Minimum aligned residue pairs (`30`) required to trust a `ModelAtom -> CentroidCol` 3D core
/// burial projection (`INV-W3B-BURIED-CORE-DELETION-3`).
const MIN_3D_CORE_PROJECTION_ALIGNED_PAIRS: usize = 30;

/// Per-column 3D structural burial state projected from Kabsch-Sander (1983) DSSP, Hamelryck (2005)
/// `HSE-up`, and per-residue 3D quality (`pLDDT >= 70` / Carugo-Argos B-factor z-score)
/// (`INV-W3B-BURIED-CORE-DELETION-3`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum Centroid3dCoreState {
    /// Unmapped, low-confidence (`pLDDT < 70` / high B-factor), or DSSP `Coil`.
    #[default]
    None,
    /// Reliable DSSP `Helix`/`Sheet` with `HSE-up <= 12` (outer face of a folded element).
    StructuredExposed,
    /// Reliable DSSP `Helix`/`Sheet` with `HSE-up > 12` (buried hydrophobic core).
    StructuredBuried,
}

/// Projects per-atom 3D DSSP + `HSE-up` core states (`len == active_3d_residues.len()`) onto
/// `0-based` cluster centroid columns via [`FrameProjection<ModelAtom, CentroidCol>`], enforcing
/// strict length bijection and the `>= 30 aa && >= 40%` 1D identity homology floor
/// (`INV-W3B-BURIED-CORE-DELETION-3`).
#[must_use]
pub fn project_model_atom_core_states_to_centroid_cols(
    active_3d_residues: &[Residue],
    centroid_residues: &[Residue],
    atom_states: &[Centroid3dCoreState],
) -> Vec<Centroid3dCoreState> {
    if active_3d_residues.is_empty()
        || centroid_residues.is_empty()
        || active_3d_residues.len() != atom_states.len()
    {
        return Vec::new();
    }
    let proj =
        FrameProjection::<ModelAtom, CentroidCol>::build(active_3d_residues, centroid_residues);
    let mut aligned_pairs = 0usize;
    let mut exact_matches = 0usize;
    let mut out = vec![Centroid3dCoreState::None; centroid_residues.len()];
    for (a_idx, &a_res) in active_3d_residues.iter().enumerate() {
        let Some(c0) = ModelAtomIdx0::try_from_usize(a_idx).and_then(|a| proj.project_0based(a))
        else {
            continue;
        };
        let c = c0.as_usize();
        if let Some(&c_res) = centroid_residues.get(c) {
            aligned_pairs += 1;
            if a_res == c_res {
                exact_matches += 1;
            }
            if atom_states[a_idx] != Centroid3dCoreState::None {
                out[c] = atom_states[a_idx];
            }
        }
    }
    if aligned_pairs < MIN_3D_CORE_PROJECTION_ALIGNED_PAIRS
        || exact_matches.saturating_mul(5) < aligned_pairs.saturating_mul(2)
    {
        return Vec::new();
    }
    out
}

/// Unified domain-envelope alignment and violation report shared by `audit`, MCP, and viewport surfaces.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstructDomainEvaluation {
    pub pct_id_to_centroid: Percentage,
    pub cov_to_centroid: Percentage,
    pub aligned_cols: Vec<u8>,
    pub query_to_centroid_col: Vec<Option<CentroidCol0>>,
    pub envelope: AlignedDomainEnvelope,
    pub span_meta: Option<PinnedQuerySpanMeta>,
    pub violations: Vec<ConstructViolation>,
    /// Pre-truncation flag indicating whether at least one anchored, locally register-coherent
    /// substituted column satisfied the single-query unanchored evolutionary impossibility
    /// conjunction (`H_smooth <= 1.0 bits && occ >= 0.80 && neff >= 50.0 && Delta_h_i <= -5.0 nats`).
    pub has_unanchored_impossible_site: bool,
}

struct ProjectedQueryColumns {
    a3m_slice: Vec<u8>,
    aligned_cols: Vec<u8>,
    query_to_centroid_col: Vec<Option<CentroidCol0>>,
    envelope: AlignedDomainEnvelope,
    span_meta: Option<PinnedQuerySpanMeta>,
    violations: Vec<ConstructViolation>,
    has_unanchored_impossible_site: bool,
}

/// Severity tier for a clade-conservation or cofactor-contact column violation
/// (`1 byte`, non-zero niche; `INV-WAVE5-CLADE-ENTROPY-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ViolationSeverityTier {
    /// Blocking pre-flight `Error`: ultraconserved non-conservative substitution (`s <= 0`, `H_emp <= 0.15`,
    /// `H_smooth <= 0.25`) or functional-site mutation on an explicitly anchored parent, or a multi-residue
    /// internal conserved domain deletion (`>= 3` contiguous conserved columns).
    #[default]
    UltraconservedError = 1,
    /// Non-blocking pre-flight `Warning`: conserved substitution on an explicitly anchored parent.
    ConservativeWarning = 2,
    /// Informational note (`Info`): natural clade divergence against an auto-matched homolog cluster
    /// when no explicit reference parent was specified (`!has_explicit_reference_parent`).
    CladeDivergenceInfo = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ViolationSeverityTier>>() == 1);

/// Conserved-residue violation flagged when an engineered construct (`Q`) mutates or deletes a low-entropy column.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstructViolation {
    pub centroid_col: CentroidCol0,
    pub conserved_residue: Residue,
    pub defect: ConstructDefect,
    pub shannon_entropy_bits: f32,
    pub clade_occupancy: f32,
    pub severity_tier: ViolationSeverityTier,
}

/// Single decoded row inside a virtualized 2D MSA viewport.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewportMsaRow {
    pub seq_id: SeqId,
    pub accession: String,
    pub tax_id: Option<TaxId>,
    pub pct_id_to_centroid: Percentage,
    pub cov_to_centroid: Percentage,
    pub seq_len: u16,
    pub aligned_span: Option<MemberSpan1>,
    pub a3m_slice: Vec<u8>,
}

/// Domain query specification for virtualized 2D MSA viewport decoding.
#[derive(Clone, Debug)]
pub struct ViewportQuery<'a> {
    pub cluster_id: ClusterId,
    pub filtered_seqs: Option<&'a RoaringBitmap>,
    pub rows: RowWindow,
    pub cols: Option<CentroidColSpan0>,
    pub pinned_query: Option<&'a [Residue]>,
    pub clade_profile: Option<&'a CladeConservationProfile>,
}

/// Virtualized 2D MSA viewport tile returned in `< 0.5 ms` via `RoaringBitmap::select`.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewportMsaTile {
    pub cluster_id: ClusterId,
    pub total_matched_seqs: u32,
    pub rows: RowWindow,
    pub cols: CentroidColSpan0,
    pub pinned_query_a3m: Option<Vec<u8>>,
    pub pinned_query_aligned_cols: Option<Vec<u8>>,
    pub pinned_query_pct_id: Option<Percentage>,
    pub pinned_query_cov: Option<Percentage>,
    pub pinned_query_span: Option<PinnedQuerySpanMeta>,
    pub construct_violations: Vec<ConstructViolation>,
    pub member_rows: Vec<ViewportMsaRow>,
}

pub trait VaultViewportExt<S: VaultStorage> {
    fn reconstruct_cluster_viewport(
        &self,
        query: &ViewportQuery<'_>,
    ) -> anyhow::Result<ViewportMsaTile>;

    fn reconstruct_cluster_viewport_ordered(
        &self,
        query: &ViewportQuery<'_>,
        ordered_seq_ids: Option<&[u32]>,
    ) -> anyhow::Result<ViewportMsaTile>;

    fn project_member_aligned_cols(
        &self,
        cluster_id: ClusterId,
        seq_id: SeqId,
    ) -> anyhow::Result<Vec<u8>>;

    fn is_exact_cluster_member(
        &self,
        cluster_id: ClusterId,
        centroid: &[Residue],
        query: &[Residue],
    ) -> bool;
}

impl<S: VaultStorage> VaultViewportExt<S> for VaultReader<S> {
    /// Viewport-Virtualized MSA Tile + Transitive Construct Pinning (`< 0.5 ms`).
    fn reconstruct_cluster_viewport(
        &self,
        query: &ViewportQuery<'_>,
    ) -> anyhow::Result<ViewportMsaTile> {
        self.reconstruct_cluster_viewport_ordered(query, None)
    }

    /// Viewport-Virtualized MSA Tile with optional topological `ordered_seq_ids` slice.
    ///
    /// When `ordered_seq_ids` is `Some(seq_ids)`, `rows.offset..rows.end_offset()` is sliced directly
    /// from `seq_ids` in $O(1)$ time so the 2D MSA viewport renders rows in phylogenetic leaf order.
    fn reconstruct_cluster_viewport_ordered(
        &self,
        query: &ViewportQuery<'_>,
        ordered_seq_ids: Option<&[u32]>,
    ) -> anyhow::Result<ViewportMsaTile> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(query.cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", query.cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(query.cluster_id)?;
        let c_len = profile.residues.len();

        let cols = query
            .cols
            .or_else(|| {
                u16::try_from(c_len)
                    .ok()
                    .and_then(|n| CentroidColSpan0::from_raw(0, n))
            })
            .ok_or_else(|| anyhow::anyhow!("Empty centroid or column window"))?;

        let (total_matched_seqs, visible_raw_ids) = if let Some(ordered) = ordered_seq_ids {
            let seq_range = meta.seq_id_range();
            let total = u32::try_from(ordered.len()).unwrap_or(u32::MAX);
            let start_rank = (query.rows.offset.min(total)) as usize;
            let end_rank = (query.rows.end_offset().min(total)) as usize;
            let ids: Vec<u32> = ordered[start_rank..end_rank]
                .iter()
                .copied()
                .filter(|id| seq_range.contains(id))
                .collect();
            (total, ids)
        } else {
            select_viewport_seq_ids(&meta, query.filtered_seqs, query.rows)
        };

        let (
            pinned_query_a3m,
            pinned_query_aligned_cols,
            pinned_query_pct_id,
            pinned_query_cov,
            pinned_query_span,
            construct_violations,
        ) = match query.pinned_query {
            Some(q_res) => {
                let is_exact_vault_member = query.clade_profile.is_some()
                    && self.is_exact_cluster_member(query.cluster_id, &profile.residues, q_res);
                let eval_spec = ConstructViolationEvalSpec {
                    query: q_res,
                    centroid: &profile.residues,
                    clade_profile: query.clade_profile,
                    contact_positions: &[],
                    is_exact_vault_member,
                    has_explicit_reference_parent: true,
                };
                let aln = align_query_to_centroid(q_res, &profile.residues);
                let proj =
                    project_query_onto_centroid_columns(&eval_spec, &aln.query_to_centroid, cols);
                let pct_id = Percentage::new(aln.pct_id).unwrap_or(Percentage::ZERO);
                let cov = Percentage::new(aln.cov_query).unwrap_or(Percentage::ZERO);
                (
                    Some(proj.a3m_slice),
                    Some(proj.aligned_cols),
                    Some(pct_id),
                    Some(cov),
                    proj.span_meta,
                    proj.violations,
                )
            }
            None => (None, None, None, None, None, Vec::new()),
        };

        let member_rows = if visible_raw_ids.is_empty() {
            Vec::new()
        } else {
            let block_bytes =
                if visible_raw_ids.len() == 1 && visible_raw_ids[0] == meta.first_seq_id {
                    bytes::Bytes::new()
                } else {
                    let extent = meta
                        .delta_extent()
                        .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
                    self.storage().fetch_extent(extent)?
                };
            decode_viewport_rows(
                self,
                query.cluster_id,
                &meta,
                &profile,
                &block_bytes,
                &visible_raw_ids,
                cols,
            )?
        };

        Ok(ViewportMsaTile {
            cluster_id: query.cluster_id,
            total_matched_seqs,
            rows: query.rows,
            cols,
            pinned_query_a3m,
            pinned_query_aligned_cols,
            pinned_query_pct_id,
            pinned_query_cov,
            pinned_query_span,
            construct_violations,
            member_rows,
        })
    }

    /// Reconstructs a cluster member's 1-to-1 centroid-column alignment (`len == centroid_len`,
    /// where each byte is `'A'..'Z'` or `'-'`, stripping inline lowercase insertions).
    fn project_member_aligned_cols(
        &self,
        cluster_id: ClusterId,
        seq_id: SeqId,
    ) -> anyhow::Result<Vec<u8>> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;
        let c_len = profile.residues.len();
        let (entry, role) = view
            .resolve_cluster_member(cluster_id, &meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} not in cluster", seq_id.get()))?;

        match role {
            ClusterMemberRole::Centroid => Ok(profile
                .residues
                .iter()
                .map(|r| r.to_ascii_upper())
                .collect()),
            ClusterMemberRole::DeltaRecord { .. } => {
                let cols = u16::try_from(c_len)
                    .ok()
                    .and_then(|n| CentroidColSpan0::from_raw(0, n))
                    .ok_or_else(|| anyhow::anyhow!("Empty centroid column window"))?;
                let extent = meta
                    .delta_extent()
                    .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
                let block_bytes = self.storage().fetch_extent(extent)?;
                let rec = role
                    .slice_from_block(&block_bytes)
                    .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
                let ctx = DeltaDecodeContext {
                    tables: &view.header().global_rans_cdfs,
                    luts: self.decode_luts(),
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                let mut raw_a3m = Vec::with_capacity(c_len + 16);
                decode_record_to_a3m_sliced_with_lut_into(
                    &ctx,
                    rec,
                    entry.seq_len,
                    cols,
                    &mut raw_a3m,
                )?;
                raw_a3m.retain(|b| !b.is_ascii_lowercase());
                if raw_a3m.len() < c_len {
                    raw_a3m.resize(c_len, b'-');
                } else if raw_a3m.len() > c_len {
                    raw_a3m.truncate(c_len);
                }
                Ok(raw_a3m)
            }
        }
    }

    fn is_exact_cluster_member(
        &self,
        cluster_id: ClusterId,
        centroid: &[Residue],
        query: &[Residue],
    ) -> bool {
        if query.is_empty() {
            return false;
        }
        if query == centroid {
            return true;
        }
        let view = self.index_view();
        let Some(meta) = view.cluster_meta(cluster_id) else {
            return false;
        };
        let mut cluster_cache = None;
        let mut scratch = Vec::new();
        let mut checked = 0usize;
        for raw_id in meta.seq_id_range().skip(1) {
            let Some(sid) = SeqId::new(raw_id) else {
                continue;
            };
            if view
                .seq_entry(sid)
                .is_none_or(|e| usize::from(e.seq_len) != query.len())
            {
                continue;
            }
            if self
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut scratch)
                .is_ok()
                && scratch == query
            {
                return true;
            }
            checked += 1;
            if checked >= 64 {
                break;
            }
        }
        false
    }
}

fn select_viewport_seq_ids(
    meta: &RawClusterMeta,
    filtered_seqs: Option<&RoaringBitmap>,
    rows: RowWindow,
) -> (u32, Vec<u32>) {
    if let Some(bm) = filtered_seqs {
        let seq_range = meta.seq_id_range();
        let total = u32::try_from(bm.range_cardinality(seq_range.clone())).unwrap_or(u32::MAX);
        let start_rank = rows.offset.min(total);
        let end_rank = rows.end_offset().min(total);
        let window_len = (end_rank - start_rank) as usize;
        let ids: Vec<u32> = bm
            .range(seq_range)
            .skip(start_rank as usize)
            .take(window_len)
            .collect();
        (total, ids)
    } else {
        let total = meta.member_count;
        let start_rank = rows.offset.min(total);
        let end_rank = rows.end_offset().min(total);
        let ids: Vec<u32> =
            ((meta.first_seq_id + start_rank)..(meta.first_seq_id + end_rank)).collect();
        (total, ids)
    }
}

fn decode_viewport_rows<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    meta: &RawClusterMeta,
    profile: &CentroidProfile,
    block_bytes: &[u8],
    visible_raw_ids: &[u32],
    cols: CentroidColSpan0,
) -> anyhow::Result<Vec<ViewportMsaRow>> {
    let view = reader.index_view();
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();
    let meta_index = reader.metadata();
    let col_slice_range = cols.clamp_to_len(profile.residues.len());

    visible_raw_ids
        .par_iter()
        .map(|&raw_id| {
            let seq_id =
                SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
            let (entry, role) = view
                .resolve_cluster_member(cluster_id, meta, seq_id)
                .ok_or_else(|| anyhow::anyhow!("SeqId {raw_id} out of bounds"))?;

            let mut a3m_slice = Vec::with_capacity(col_slice_range.len() + 8);
            let aligned_span = match role {
                ClusterMemberRole::Centroid => {
                    pvault_core::simd::extend_residues_ascii_upper(
                        &mut a3m_slice,
                        &profile.residues[col_slice_range.clone()],
                    );
                    pvault_core::types::AlignedCoreSpan::full_length(entry.seq_len)
                        .as_member_span1()
                }
                ClusterMemberRole::DeltaRecord { .. } => {
                    let rec = role
                        .slice_from_block(block_bytes)
                        .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
                    let ctx = DeltaDecodeContext {
                        tables,
                        luts,
                        centroid: &profile.residues,
                        col_entropy_bins: &profile.entropy_bins,
                        pct_id_to_centroid: entry.pct_id_to_centroid,
                    };
                    let (core_span, _) = decode_record_to_a3m_sliced_with_lut_into(
                        &ctx,
                        rec,
                        entry.seq_len,
                        cols,
                        &mut a3m_slice,
                    )?;
                    core_span.as_member_span1()
                }
            };

            let accession = meta_index
                .get_accession(seq_id)
                .unwrap_or_else(|_| format!("seq_{raw_id}"));
            let tax_id = meta_index.seq_tax_id(seq_id);

            Ok(ViewportMsaRow {
                seq_id,
                accession,
                tax_id,
                pct_id_to_centroid: Percentage::new(entry.pct_id_to_centroid)
                    .unwrap_or(Percentage::FULL),
                cov_to_centroid: Percentage::new(entry.cov_to_centroid).unwrap_or(Percentage::FULL),
                seq_len: entry.seq_len,
                aligned_span,
                a3m_slice,
            })
        })
        .collect()
}

fn project_query_onto_centroid_columns(
    spec: &ConstructViolationEvalSpec<'_>,
    q_to_c: &SequenceDelta,
    cols: CentroidColSpan0,
) -> ProjectedQueryColumns {
    project_query_onto_centroid_columns_with_3d_core(spec, q_to_c, cols, Vec::new)
}

fn project_query_onto_centroid_columns_with_3d_core(
    spec: &ConstructViolationEvalSpec<'_>,
    q_to_c: &SequenceDelta,
    cols: CentroidColSpan0,
    buried_core_provider: impl FnOnce() -> Vec<Centroid3dCoreState>,
) -> ProjectedQueryColumns {
    let query = spec.query;
    let centroid = spec.centroid;
    let c_len = centroid.len();
    let col_slice_range = cols.clamp_to_len(c_len);
    let mut query_at_centroid_col: Vec<Option<(QueryCol0, Residue)>> = vec![None; c_len];
    let mut a3m_slice = Vec::with_capacity(col_slice_range.len() + 8);
    let mut q_pos = usize::from(q_to_c.start_pos).min(query.len());
    let mut c_pos = 0usize;
    let mut slice_q_offset: Option<usize> = (col_slice_range.start == 0).then_some(0);

    if col_slice_range.start == 0 && q_pos > 0 {
        for &r in &query[0..q_pos] {
            a3m_slice.push(r.to_ascii_lower());
        }
    }

    for op in &q_to_c.ops {
        if let Some(steps) = match op {
            DeltaOp::Match { len } => Some(len.get() as usize),
            DeltaOp::Substitute { ranks } => Some(ranks.len()),
            DeltaOp::Insert { .. } | DeltaOp::Delete { .. } => None,
        } {
            for _ in 0..steps {
                if col_slice_range.contains(&c_pos) {
                    slice_q_offset.get_or_insert(q_pos);
                }
                if c_pos < c_len && q_pos < query.len() {
                    let q_aa = query[q_pos];
                    if let Some(qp0) = QueryCol0::try_from_usize(q_pos) {
                        query_at_centroid_col[c_pos] = Some((qp0, q_aa));
                    }
                    if col_slice_range.contains(&c_pos) {
                        a3m_slice.push(q_aa.to_ascii_upper());
                    }
                } else if col_slice_range.contains(&c_pos) {
                    a3m_slice.push(b'-');
                }
                q_pos += 1;
                c_pos += 1;
            }
        } else {
            apply_indel_op_to_slice(
                op,
                query,
                &col_slice_range,
                &mut q_pos,
                &mut c_pos,
                &mut slice_q_offset,
                &mut a3m_slice,
            );
        }
    }

    while c_pos < col_slice_range.end {
        if c_pos >= col_slice_range.start {
            slice_q_offset.get_or_insert(q_pos);
            a3m_slice.push(b'-');
        }
        c_pos += 1;
    }

    let envelope = AlignedDomainEnvelope::compute(centroid, &query_at_centroid_col);
    let (violations, has_unanchored_impossible_site) = collect_construct_violations_with_3d_core(
        &query_at_centroid_col,
        &envelope,
        spec,
        buried_core_provider,
    );
    let aligned_cols: Vec<u8> = query_at_centroid_col
        .iter()
        .map(|entry| entry.map_or(b'-', |(_, r)| r.to_ascii_upper()))
        .collect();
    let query_to_centroid_col =
        build_query_to_centroid_col_map(&query_at_centroid_col, &envelope, query.len());
    let span_meta = compute_pinned_query_span_meta(
        &query_at_centroid_col,
        query.len(),
        slice_q_offset.unwrap_or(q_pos),
    );

    ProjectedQueryColumns {
        a3m_slice,
        aligned_cols,
        query_to_centroid_col,
        envelope,
        span_meta,
        violations,
        has_unanchored_impossible_site,
    }
}

fn apply_indel_op_to_slice(
    op: &DeltaOp,
    query: &[Residue],
    col_slice_range: &core::ops::Range<usize>,
    q_pos: &mut usize,
    c_pos: &mut usize,
    slice_q_offset: &mut Option<usize>,
    a3m_slice: &mut Vec<u8>,
) {
    match op {
        DeltaOp::Insert { residues } => {
            for _ in 0..residues.len() {
                if col_slice_range.contains(c_pos) {
                    slice_q_offset.get_or_insert(*q_pos);
                    a3m_slice.push(b'-');
                }
                *c_pos += 1;
            }
        }
        DeltaOp::Delete { len } => {
            let emit_ins = *c_pos > col_slice_range.start && *c_pos <= col_slice_range.end;
            for _ in 0..(len.get() as usize) {
                if emit_ins && *q_pos < query.len() {
                    a3m_slice.push(query[*q_pos].to_ascii_lower());
                }
                *q_pos += 1;
            }
        }
        DeltaOp::Match { .. } | DeltaOp::Substitute { .. } => {}
    }
}

fn build_query_to_centroid_col_map(
    query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
    envelope: &AlignedDomainEnvelope,
    query_len: usize,
) -> Vec<Option<CentroidCol0>> {
    let mut out = vec![None; query_len];
    for (c, &opt_q) in query_at_centroid_col.iter().enumerate() {
        if envelope.anchored_col_mask.get(c).copied().unwrap_or(false)
            && let Some((qp, _)) = opt_q
            && let Some(c0) = CentroidCol0::try_from_usize(c)
            && let Some(slot) = out.get_mut(qp.as_usize())
        {
            *slot = Some(c0);
        }
    }
    out
}

fn classify_column_defect(
    c: usize,
    c_len: usize,
    dominant_residue: Residue,
    query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
    envelope: &AlignedDomainEnvelope,
    spec: &ConstructViolationEvalSpec<'_>,
) -> Option<ConstructDefect> {
    if let Some((query_pos, actual)) = query_at_centroid_col.get(c).copied().flatten() {
        if actual == dominant_residue {
            return None;
        }
        return envelope
            .anchored_col_mask
            .get(c)
            .copied()
            .unwrap_or(false)
            .then_some(ConstructDefect::Substituted { query_pos, actual });
    }

    match envelope.anchored_centroid_span {
        Some((first_c, last_c)) if c > first_c && c < last_c => {
            let junction_query_pos = query_at_centroid_col[..c]
                .iter()
                .rev()
                .find_map(|entry| entry.map(|(qp, _)| qp));
            Some(ConstructDefect::Deleted { junction_query_pos })
        }
        Some((first_c, _)) if c < first_c => {
            if spec.is_exact_vault_member
                || first_c >= 25
                || spec.query.first() == Some(&Residue::M)
            {
                return None;
            }
            let junction_query_pos = (!spec.query.is_empty()).then_some(QueryCol0::ZERO);
            Some(ConstructDefect::Deleted { junction_query_pos })
        }
        Some((_, last_c)) => {
            let tail_unaligned = c_len.saturating_sub(1).saturating_sub(last_c);
            if spec.is_exact_vault_member || tail_unaligned >= 25 {
                return None;
            }
            let junction_query_pos = spec
                .query
                .len()
                .checked_sub(1)
                .and_then(QueryCol0::try_from_usize);
            Some(ConstructDefect::Deleted { junction_query_pos })
        }
        None => {
            if spec.is_exact_vault_member || c_len >= 25 || spec.query.first() == Some(&Residue::M)
            {
                return None;
            }
            let junction_query_pos = (!spec.query.is_empty()).then_some(QueryCol0::ZERO);
            Some(ConstructDefect::Deleted { junction_query_pos })
        }
    }
}

/// Calibrated BLOSUM62 pseudocount weight $\beta = 0.60$ tuned to [`compute_weighted_neff`]'s
/// asymptotic upper bound ($\sim [45, 95]$ on conserved globular families; `INV-WAVE4-CLADE-LOG-ODDS-TOLERANCE-3`).
const CLADE_PSEUDOCOUNT_BETA: f32 = 0.60;

static BLOSUM62_CONDITIONAL_TARGET_20: LazyLock<[[f32; 20]; 20]> = LazyLock::new(|| {
    let mut out = [[0.0f32; 20]; 20];
    for (c_star, row) in out.iter_mut().enumerate() {
        let mut z = 0.0f32;
        for (a, slot) in row.iter_mut().enumerate() {
            let s = f32::from(BLOSUM62_SCORES[a][c_star]);
            let w = BLOSUM62_BG_PROBS[a] * (0.5 * s).exp2();
            *slot = w;
            z += w;
        }
        if z > 0.0 {
            let inv_z = 1.0 / z;
            for slot in row.iter_mut() {
                *slot *= inv_z;
            }
        }
    }
    out
});

fn compute_blosum62_regularized_entropy_bits(col_stat: &ColumnConservationStats, neff: f32) -> f32 {
    let neff_col = (neff * col_stat.occupancy).max(1.0);
    let denom = neff_col + CLADE_PSEUDOCOUNT_BETA;
    let c_idx = col_stat.dominant_residue.as_usize();
    let prior: &[f32] = if c_idx < 20 {
        &BLOSUM62_CONDITIONAL_TARGET_20[c_idx]
    } else {
        &BLOSUM62_BG_PROBS[..20]
    };
    let f_sum: f32 = col_stat.aa_frequencies.iter().sum();
    let f_scale = if f_sum > 0.0 && (f_sum - 1.0).abs() > 1e-4 {
        1.0 / f_sum
    } else {
        1.0
    };
    let mut h_q = 0.0f32;
    for (&f_a, &g_a) in col_stat.aa_frequencies.iter().zip(prior.iter()) {
        let q_a = (neff_col * (f_a * f_scale) + CLADE_PSEUDOCOUNT_BETA * g_a) / denom;
        if q_a > 0.0 {
            h_q -= q_a * q_a.log2();
        }
    }
    h_q.max(0.0)
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum ReferenceAnchorMode {
    ExplicitParent { impossible_site: bool },
    AutoMatchedClade { impossible_site: bool },
}

impl ReferenceAnchorMode {
    #[inline]
    const fn from_flags(has_explicit: bool, impossible_site: bool) -> Self {
        if has_explicit {
            Self::ExplicitParent { impossible_site }
        } else {
            Self::AutoMatchedClade { impossible_site }
        }
    }
}

#[derive(Copy, Clone)]
struct ViolationSeverityContext {
    neff: f32,
    anchor_mode: ReferenceAnchorMode,
    is_functional_site: bool,
    is_exact_vault_member: bool,
    in_multi_col_internal_deletion: bool,
}

/// Maximum empirical and Dirichlet-smoothed column Shannon entropy (`1.20 bits`, equivalent to
/// `>= 3.12 bits` information content relative to `log2(20) = 4.32 bits`; Schneider & Stephens
/// 1990; Capra & Singh 2007) required for a structural cofactor-contact or functional-site
/// annotation to escalate a substitution to [`ViolationSeverityTier::UltraconservedError`]
/// (`INV-W1C-3`).
const MAX_FUNCTIONAL_SITE_ESCALATION_ENTROPY_BITS: f32 = 1.20;
/// Minimum clade column occupancy (`>= 0.85`) required for structural cofactor-contact or
/// functional-site escalation (`INV-W1C-3`).
const MIN_FUNCTIONAL_SITE_ESCALATION_OCCUPANCY: f32 = 0.85;

#[inline]
fn passes_functional_site_conservation_floor(col_stat: &ColumnConservationStats) -> bool {
    col_stat.non_gap_count >= MIN_VIOLATION_NON_GAP_COUNT
        && col_stat.shannon_entropy_bits.is_finite()
        && col_stat.smoothed_entropy_bits.is_finite()
        && col_stat.occupancy.is_finite()
        && col_stat.shannon_entropy_bits <= MAX_FUNCTIONAL_SITE_ESCALATION_ENTROPY_BITS
        && col_stat.smoothed_entropy_bits <= MAX_FUNCTIONAL_SITE_ESCALATION_ENTROPY_BITS
        && col_stat.occupancy >= MIN_FUNCTIONAL_SITE_ESCALATION_OCCUPANCY
}

fn classify_violation_severity(
    defect: ConstructDefect,
    dominant_residue: Residue,
    col_stat: &ColumnConservationStats,
    ctx: ViolationSeverityContext,
) -> Option<ViolationSeverityTier> {
    let conserved_functional_site =
        ctx.is_functional_site && passes_functional_site_conservation_floor(col_stat);
    let impossible_site = match ctx.anchor_mode {
        ReferenceAnchorMode::AutoMatchedClade { impossible_site } => {
            return match defect {
                ConstructDefect::Deleted { .. } => ctx
                    .in_multi_col_internal_deletion
                    .then_some(ViolationSeverityTier::UltraconservedError),
                ConstructDefect::Substituted { actual, .. } => {
                    let s = BLOSUM62_SCORES[actual.as_usize()][dominant_residue.as_usize()];
                    if impossible_site && conserved_functional_site {
                        Some(ViolationSeverityTier::UltraconservedError)
                    } else if impossible_site && s <= 0 {
                        Some(ViolationSeverityTier::ConservativeWarning)
                    } else if ctx.is_exact_vault_member && s > 0 {
                        None
                    } else {
                        Some(ViolationSeverityTier::CladeDivergenceInfo)
                    }
                }
            };
        }
        ReferenceAnchorMode::ExplicitParent { impossible_site } => impossible_site,
    };

    let is_ultra = col_stat.is_ultraconserved();
    match defect {
        ConstructDefect::Deleted { .. } => {
            if conserved_functional_site || is_ultra || ctx.in_multi_col_internal_deletion {
                Some(ViolationSeverityTier::UltraconservedError)
            } else {
                Some(ViolationSeverityTier::ConservativeWarning)
            }
        }
        ConstructDefect::Substituted { actual, .. } => {
            if conserved_functional_site {
                return Some(ViolationSeverityTier::UltraconservedError);
            }
            let s = BLOSUM62_SCORES[actual.as_usize()][dominant_residue.as_usize()];
            if s <= 0 {
                if is_ultra {
                    Some(ViolationSeverityTier::UltraconservedError)
                } else {
                    Some(ViolationSeverityTier::ConservativeWarning)
                }
            } else if impossible_site {
                Some(ViolationSeverityTier::ConservativeWarning)
            } else if ctx.is_exact_vault_member {
                None
            } else {
                let h_q = compute_blosum62_regularized_entropy_bits(col_stat, ctx.neff);
                (h_q <= 0.25).then_some(ViolationSeverityTier::ConservativeWarning)
            }
        }
    }
}

#[inline]
fn passes_smoothed_clade_conservation_gate(col_stat: &ColumnConservationStats) -> bool {
    col_stat.non_gap_count >= MIN_VIOLATION_NON_GAP_COUNT
        && col_stat.occupancy >= 0.50
        && col_stat.dominant_frequency() >= 0.90
        && col_stat.smoothed_entropy_bits <= 0.58
}

fn has_local_register_coherence(
    c: usize,
    c_len: usize,
    centroid: &[Residue],
    prof: &CladeConservationProfile,
    query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
) -> bool {
    if c_len <= 1 {
        return true;
    }
    let lo = c.saturating_sub(4);
    let hi = (c + 4).min(c_len - 1);
    let mut aligned_flanks = 0usize;
    let mut positive_flanks = 0usize;
    for w in lo..=hi {
        if w == c {
            continue;
        }
        if let Some((_, q_aa)) = query_at_centroid_col[w] {
            aligned_flanks += 1;
            let dom_match = prof
                .columns
                .get(w)
                .is_some_and(|st| q_aa == st.dominant_residue);
            if dom_match || BLOSUM62_SCORES[q_aa.as_usize()][centroid[w].as_usize()] > 0 {
                positive_flanks += 1;
            }
        }
    }
    aligned_flanks > 0 && positive_flanks >= 2.min(aligned_flanks)
}

/// Minimum unbroken internal deletion run length (`3 aa`: shortest β-strand segment or ~1 α-helix
/// turn) required to activate 3D DSSP + HSE-up buried core deletion detection
/// (`INV-W3B-BURIED-CORE-DELETION-3`).
const MIN_3D_BURIED_CORE_DEL_RUN_LEN: usize = 3;
/// Minimum buried, structured, non-gapped core columns inside one unbroken `>= 3 aa` internal
/// deletion run required to escalate to `UltraconservedError` (`INV-W3B-BURIED-CORE-DELETION-3`).
const MIN_3D_BURIED_CORE_DEL_COLS: usize = 2;
/// Minimum evolutionary clade occupancy (`>= 0.85`) proving natural homologs do not delete the
/// buried core element (`INV-W3B-BURIED-CORE-DELETION-3`).
const MIN_3D_BURIED_CORE_DEL_OCCUPANCY: f32 = 0.85;
/// Minimum clade effective depth (`Neff > 1.5`, non-singleton) required before evolutionary
/// non-gappability can corroborate a 3D buried core deletion.
const MIN_3D_BURIED_CORE_DEL_NEFF: f32 = 1.5;

#[inline]
fn passes_3d_core_del_clade_gate(col_stat: &ColumnConservationStats) -> bool {
    col_stat.non_gap_count >= MIN_VIOLATION_NON_GAP_COUNT
        && col_stat.occupancy >= MIN_3D_BURIED_CORE_DEL_OCCUPANCY
}

fn has_candidate_3d_buried_deletion_run(
    c_len: usize,
    prof: &CladeConservationProfile,
    query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
    envelope: &AlignedDomainEnvelope,
) -> bool {
    if prof.neff <= MIN_3D_BURIED_CORE_DEL_NEFF {
        return false;
    }
    let Some((first_c, last_c)) = envelope.anchored_centroid_span else {
        return false;
    };
    if last_c <= first_c + MIN_3D_BURIED_CORE_DEL_RUN_LEN {
        return false;
    }
    let mut col = first_c + 1;
    while col < last_c {
        if query_at_centroid_col[col].is_some() {
            col += 1;
            continue;
        }
        let run_start = col;
        while col < last_c && query_at_centroid_col[col].is_none() {
            col += 1;
        }
        if col - run_start < MIN_3D_BURIED_CORE_DEL_RUN_LEN {
            continue;
        }
        let non_gapped_count = (run_start..col)
            .filter(|&c| {
                c < c_len
                    && prof
                        .columns
                        .get(c)
                        .is_some_and(passes_3d_core_del_clade_gate)
            })
            .count();
        if non_gapped_count >= MIN_3D_BURIED_CORE_DEL_COLS {
            return true;
        }
    }
    false
}

#[cfg(test)]
fn build_multi_col_internal_deletion_mask(
    c_len: usize,
    prof: &CladeConservationProfile,
    query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
    envelope: &AlignedDomainEnvelope,
) -> Vec<bool> {
    build_multi_col_internal_deletion_mask_with_3d(
        c_len,
        prof,
        query_at_centroid_col,
        envelope,
        None,
    )
}

fn build_multi_col_internal_deletion_mask_with_3d(
    c_len: usize,
    prof: &CladeConservationProfile,
    query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
    envelope: &AlignedDomainEnvelope,
    core_states: Option<&[Centroid3dCoreState]>,
) -> Vec<bool> {
    let mut mask = vec![false; c_len];
    let Some((first_c, last_c)) = envelope.anchored_centroid_span else {
        return mask;
    };
    if last_c <= first_c + 3 {
        return mask;
    }
    // INV-D2-GLOCAL-HMM-AND-CORE-DEL-7 & INV-W3B-BURIED-CORE-DELETION-3: within each unbroken
    // internal deletion run strictly inside `(first_c + 1)..last_c`, escalate either:
    // (1) `>= 3` conserved core columns (`occupancy >= 0.70 && passes_smoothed_clade_conservation_gate`), or
    // (2) when the run has `>= 3` residues and `core_states` is active (`neff > 1.5`, non-exempt),
    //     either `>= 2` buried structured non-gapped core columns (`StructuredBuried`), OR an entire
    //     deleted structured element segment (`>= 3` non-gapped `Structured*` columns) anchored to
    //     at least `1` buried hydrophobic core residue (`StructuredBuried`), capturing amphipathic
    //     α-helix turn deletions even under repeat-induced SW gap shifts.
    let active_core =
        core_states.filter(|s| !s.is_empty() && prof.neff > MIN_3D_BURIED_CORE_DEL_NEFF);
    let mut col = first_c + 1;
    while col < last_c {
        if query_at_centroid_col[col].is_some() {
            col += 1;
            continue;
        }
        let run_start = col;
        while col < last_c && query_at_centroid_col[col].is_none() {
            col += 1;
        }
        let run_len = col - run_start;
        let conserved_count = (run_start..col)
            .filter(|&c| {
                prof.columns.get(c).is_some_and(|st| {
                    st.occupancy >= 0.70 && passes_smoothed_clade_conservation_gate(st)
                })
            })
            .count();
        if conserved_count >= 3 {
            for (c, slot) in mask.iter_mut().enumerate().take(col).skip(run_start) {
                if prof.columns.get(c).is_some_and(|st| {
                    st.occupancy >= 0.70 && passes_smoothed_clade_conservation_gate(st)
                }) {
                    *slot = true;
                }
            }
        }
        if run_len >= MIN_3D_BURIED_CORE_DEL_RUN_LEN
            && let Some(states) = active_core
        {
            let mut buried_core_count = 0usize;
            let mut structured_count = 0usize;
            for c in run_start..col {
                if !prof
                    .columns
                    .get(c)
                    .is_some_and(passes_3d_core_del_clade_gate)
                {
                    continue;
                }
                match states.get(c).copied().unwrap_or(Centroid3dCoreState::None) {
                    Centroid3dCoreState::StructuredBuried => {
                        buried_core_count += 1;
                        structured_count += 1;
                    }
                    Centroid3dCoreState::StructuredExposed => {
                        structured_count += 1;
                    }
                    Centroid3dCoreState::None => {}
                }
            }
            if buried_core_count >= MIN_3D_BURIED_CORE_DEL_COLS
                || (buried_core_count >= 1 && structured_count >= MIN_3D_BURIED_CORE_DEL_RUN_LEN)
            {
                for (c, slot) in mask.iter_mut().enumerate().take(col).skip(run_start) {
                    if states.get(c).copied() == Some(Centroid3dCoreState::StructuredBuried)
                        && prof
                            .columns
                            .get(c)
                            .is_some_and(passes_3d_core_del_clade_gate)
                    {
                        *slot = true;
                    }
                }
            }
        }
    }
    mask
}

#[inline]
fn is_anchored_impossible_site(
    c: usize,
    col_stat: &ColumnConservationStats,
    neff: f32,
    query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
    envelope: &AlignedDomainEnvelope,
) -> bool {
    envelope.anchored_col_mask.get(c).copied().unwrap_or(false)
        && query_at_centroid_col[c].is_some_and(|(_, actual)| {
            super::conservation::is_single_query_evolutionary_impossibility(col_stat, neff, actual)
        })
}

#[cfg(test)]
fn collect_construct_violations(
    query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
    envelope: &AlignedDomainEnvelope,
    spec: &ConstructViolationEvalSpec<'_>,
) -> (Vec<ConstructViolation>, bool) {
    collect_construct_violations_with_3d_core(query_at_centroid_col, envelope, spec, Vec::new)
}

fn collect_construct_violations_with_3d_core(
    query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
    envelope: &AlignedDomainEnvelope,
    spec: &ConstructViolationEvalSpec<'_>,
    buried_core_provider: impl FnOnce() -> Vec<Centroid3dCoreState>,
) -> (Vec<ConstructViolation>, bool) {
    let mut violations = Vec::new();
    let Some(prof) = spec.clade_profile else {
        return (violations, false);
    };
    let c_len = spec.centroid.len().min(query_at_centroid_col.len());
    let mut centroid_functional_mask = vec![false; spec.centroid.len()];
    mark_catalytic_and_cofactor_conserved_residues(spec.centroid, &mut centroid_functional_mask);
    let allow_3d_core = !spec.is_exact_vault_member || spec.has_explicit_reference_parent;
    let lazy_buried_core = (allow_3d_core
        && has_candidate_3d_buried_deletion_run(c_len, prof, query_at_centroid_col, envelope))
    .then(buried_core_provider);
    let internal_del_mask = build_multi_col_internal_deletion_mask_with_3d(
        c_len,
        prof,
        query_at_centroid_col,
        envelope,
        lazy_buried_core.as_deref(),
    );
    let mut has_unanchored_impossible_site = false;

    for col_stat in &prof.columns {
        let c = col_stat.col_idx.as_usize();
        if c >= c_len {
            continue;
        }
        let in_cofactor = spec.contact_positions.contains(&col_stat.col_idx);
        let col_coherent = query_at_centroid_col[c].is_none()
            || has_local_register_coherence(c, c_len, spec.centroid, prof, query_at_centroid_col);
        if !col_coherent {
            continue;
        }
        let is_functional_site =
            in_cofactor || centroid_functional_mask.get(c).copied().unwrap_or(false);
        let conserved_functional_site =
            is_functional_site && passes_functional_site_conservation_floor(col_stat);
        let conserved_cofactor = in_cofactor && passes_functional_site_conservation_floor(col_stat);
        let col_impossible =
            is_anchored_impossible_site(c, col_stat, prof.neff, query_at_centroid_col, envelope);
        let is_unanchored_nonconservative_or_functional_impossible = col_impossible
            && !spec.has_explicit_reference_parent
            && (conserved_functional_site
                || query_at_centroid_col[c].is_none_or(|(_, actual)| {
                    BLOSUM62_SCORES[actual.as_usize()][col_stat.dominant_residue.as_usize()] <= 0
                }));
        if is_unanchored_nonconservative_or_functional_impossible {
            has_unanchored_impossible_site = true;
        }
        if !passes_smoothed_clade_conservation_gate(col_stat)
            && !conserved_cofactor
            && !col_impossible
            && !internal_del_mask[c]
        {
            continue;
        }
        if let Some(defect) = classify_column_defect(
            c,
            c_len,
            col_stat.dominant_residue,
            query_at_centroid_col,
            envelope,
            spec,
        ) && let Some(severity_tier) = classify_violation_severity(
            defect,
            col_stat.dominant_residue,
            col_stat,
            ViolationSeverityContext {
                neff: prof.neff,
                anchor_mode: ReferenceAnchorMode::from_flags(
                    spec.has_explicit_reference_parent,
                    col_impossible,
                ),
                is_functional_site,
                is_exact_vault_member: spec.is_exact_vault_member,
                in_multi_col_internal_deletion: internal_del_mask[c],
            },
        ) {
            violations.push(ConstructViolation {
                centroid_col: col_stat.col_idx,
                conserved_residue: col_stat.dominant_residue,
                defect,
                shannon_entropy_bits: col_stat.smoothed_entropy_bits,
                clade_occupancy: col_stat.occupancy,
                severity_tier,
            });
        }
    }

    append_extra_cofactor_contact_violations(
        prof,
        query_at_centroid_col,
        envelope,
        &internal_del_mask,
        spec,
        &mut violations,
        &mut has_unanchored_impossible_site,
    );

    sort_viewport_violations_by_priority(&mut violations, spec.contact_positions);
    (violations, has_unanchored_impossible_site)
}

fn sort_viewport_violations_by_priority(
    violations: &mut [ConstructViolation],
    contact_positions: &[CentroidCol0],
) {
    violations.sort_by(|a, b| {
        let a_cof = contact_positions.contains(&a.centroid_col);
        let b_cof = contact_positions.contains(&b.centroid_col);
        let a_h = if a.shannon_entropy_bits.is_finite() {
            a.shannon_entropy_bits
        } else {
            f32::INFINITY
        };
        let b_h = if b.shannon_entropy_bits.is_finite() {
            b.shannon_entropy_bits
        } else {
            f32::INFINITY
        };
        a.severity_tier
            .cmp(&b.severity_tier)
            .then_with(|| a_h.total_cmp(&b_h))
            .then_with(|| (!a_cof).cmp(&(!b_cof)))
            .then_with(|| a.centroid_col.cmp(&b.centroid_col))
    });
}

fn append_extra_cofactor_contact_violations(
    prof: &CladeConservationProfile,
    query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
    envelope: &AlignedDomainEnvelope,
    internal_del_mask: &[bool],
    spec: &ConstructViolationEvalSpec<'_>,
    violations: &mut Vec<ConstructViolation>,
    has_unanchored_impossible_site: &mut bool,
) {
    let c_len = spec.centroid.len().min(query_at_centroid_col.len());
    for &col0 in spec.contact_positions {
        let c = col0.as_usize();
        if c >= c_len || violations.iter().any(|v| v.centroid_col == col0) {
            continue;
        }
        if query_at_centroid_col[c].is_some()
            && !has_local_register_coherence(c, c_len, spec.centroid, prof, query_at_centroid_col)
        {
            continue;
        }
        let Some(col_stat) = prof.columns.get(c) else {
            continue;
        };
        if !passes_functional_site_conservation_floor(col_stat) {
            continue;
        }
        let col_impossible =
            is_anchored_impossible_site(c, col_stat, prof.neff, query_at_centroid_col, envelope);
        if col_impossible && !spec.has_explicit_reference_parent {
            *has_unanchored_impossible_site = true;
        }
        if let Some(defect) = classify_column_defect(
            c,
            c_len,
            col_stat.dominant_residue,
            query_at_centroid_col,
            envelope,
            spec,
        ) && let Some(severity_tier) = classify_violation_severity(
            defect,
            col_stat.dominant_residue,
            col_stat,
            ViolationSeverityContext {
                neff: prof.neff,
                anchor_mode: ReferenceAnchorMode::from_flags(
                    spec.has_explicit_reference_parent,
                    col_impossible,
                ),
                is_functional_site: true,
                is_exact_vault_member: spec.is_exact_vault_member,
                in_multi_col_internal_deletion: internal_del_mask[c],
            },
        ) {
            violations.push(ConstructViolation {
                centroid_col: col0,
                conserved_residue: col_stat.dominant_residue,
                defect,
                shannon_entropy_bits: col_stat.smoothed_entropy_bits,
                clade_occupancy: col_stat.occupancy,
                severity_tier,
            });
        }
    }
}

fn compute_pinned_query_span_meta(
    query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
    query_len_raw: usize,
    raw_slice_offset: usize,
) -> Option<PinnedQuerySpanMeta> {
    let first_q = query_at_centroid_col
        .iter()
        .find_map(|entry| entry.map(|(qp, _)| qp.get()))?;
    let last_q = query_at_centroid_col
        .iter()
        .rev()
        .find_map(|entry| entry.map(|(qp, _)| qp.get()))?;
    let aligned_span =
        ConstructSpan1::from_raw_1based(first_q.saturating_add(1), last_q.saturating_add(1))?;
    let q_len_u16 = u16::try_from(query_len_raw).unwrap_or(u16::MAX);
    let query_len = NonZeroU16::new(q_len_u16.max(aligned_span.end_1based()))?;
    let clamped_offset = raw_slice_offset.min(query_len_raw);
    let slice_query_offset = u16::try_from(clamped_offset).unwrap_or(u16::MAX);
    Some(PinnedQuerySpanMeta {
        aligned_span,
        query_len,
        slice_query_offset,
    })
}

/// Evaluates unified clade-conservation + cofactor-contact violations and local domain-envelope
/// column projection for an engineered construct (`INV-WAVE3-DOMAIN-ENVELOPE-5`).
#[must_use]
pub fn evaluate_construct_domain_violations(
    spec: &ConstructViolationEvalSpec<'_>,
) -> Option<ConstructDomainEvaluation> {
    evaluate_construct_domain_violations_with_3d_core(spec, Vec::new)
}

/// Evaluates unified clade-conservation, cofactor-contact, and lazy 3D buried structured core
/// internal deletion violations (`INV-WAVE3-DOMAIN-ENVELOPE-5`, `INV-W3B-BURIED-CORE-DELETION-3`).
///
/// `buried_core_provider` is invoked at most once and strictly when an unbroken internal deletion
/// run of length `>= 3` inside the aligned domain envelope passes evolutionary non-gappability
/// (`neff > 1.5`, `>= 2` columns with `non_gap_count >= 5 && occupancy >= 0.85`).
#[must_use]
pub fn evaluate_construct_domain_violations_with_3d_core(
    spec: &ConstructViolationEvalSpec<'_>,
    buried_core_provider: impl FnOnce() -> Vec<Centroid3dCoreState>,
) -> Option<ConstructDomainEvaluation> {
    let cols = u16::try_from(spec.centroid.len())
        .ok()
        .and_then(|n| CentroidColSpan0::from_raw(0, n))?;
    let aln = align_query_to_centroid(spec.query, spec.centroid);
    let proj = project_query_onto_centroid_columns_with_3d_core(
        spec,
        &aln.query_to_centroid,
        cols,
        buried_core_provider,
    );
    let pct_id_to_centroid = Percentage::new(aln.pct_id).unwrap_or(Percentage::ZERO);
    let cov_to_centroid = Percentage::new(aln.cov_query).unwrap_or(Percentage::ZERO);
    Some(ConstructDomainEvaluation {
        pct_id_to_centroid,
        cov_to_centroid,
        aligned_cols: proj.aligned_cols,
        query_to_centroid_col: proj.query_to_centroid_col,
        envelope: proj.envelope,
        span_meta: proj.span_meta,
        violations: proj.violations,
        has_unanchored_impossible_site: proj.has_unanchored_impossible_site,
    })
}

#[cfg(test)]
mod wave5_occupancy_tests {
    use super::*;

    #[test]
    fn gappy_column_below_070_occupancy_never_escalates_to_ultraconserved_error() {
        let mut counts = [0u32; Residue::COUNT];
        counts[Residue::W.as_usize()] = 6;
        let col3 = CentroidCol0::new(3).expect("valid CentroidCol0");
        let qpos3 = QueryCol0::new(3).expect("valid QueryCol0");
        // 6 non-gap / 10 matched sequences => accessory-domain occupancy = 0.60 in [0.50, 0.70):
        // passes moderate clade gate (so multi-domain KINB2 CBM truncations emit ConservativeWarning),
        // but NEVER satisfies is_ultraconserved() or emits UltraconservedError!
        let accessory_col = ColumnConservationStats::from_counts(col3, &counts, 10, Residue::W);
        assert!(!accessory_col.is_ultraconserved());
        assert!(passes_smoothed_clade_conservation_gate(&accessory_col));
        let tier = classify_violation_severity(
            ConstructDefect::Substituted {
                actual: Residue::A,
                query_pos: qpos3,
            },
            Residue::W,
            &accessory_col,
            ViolationSeverityContext {
                neff: 25.0,
                anchor_mode: ReferenceAnchorMode::from_flags(true, false),
                is_functional_site: false,
                is_exact_vault_member: false,
                in_multi_col_internal_deletion: false,
            },
        );
        assert_eq!(tier, Some(ViolationSeverityTier::ConservativeWarning));

        // 6 non-gap / 15 matched sequences => occupancy = 0.40 < 0.50 => rejected completely
        let sparse_col = ColumnConservationStats::from_counts(col3, &counts, 15, Residue::W);
        assert!(!passes_smoothed_clade_conservation_gate(&sparse_col));

        // 6 non-gap / 8 matched sequences => occupancy = 0.75 >= 0.70 => ultraconserved
        let dense_col = ColumnConservationStats::from_counts(col3, &counts, 8, Residue::W);
        assert!(dense_col.is_ultraconserved());
        assert!(passes_smoothed_clade_conservation_gate(&dense_col));
    }

    #[test]
    fn unanchored_impossible_site_respects_functional_site_escalation() {
        let mut counts = [0u32; Residue::COUNT];
        counts[Residue::W.as_usize()] = 100;
        let col3 = CentroidCol0::new(3).expect("valid CentroidCol0");
        let qpos3 = QueryCol0::new(3).expect("valid QueryCol0");
        let col_stat = ColumnConservationStats::from_counts(col3, &counts, 100, Residue::W);
        let defect = ConstructDefect::Substituted {
            actual: Residue::D,
            query_pos: qpos3,
        };
        let non_func = classify_violation_severity(
            defect,
            Residue::W,
            &col_stat,
            ViolationSeverityContext {
                neff: 100.0,
                anchor_mode: ReferenceAnchorMode::AutoMatchedClade {
                    impossible_site: true,
                },
                is_functional_site: false,
                is_exact_vault_member: false,
                in_multi_col_internal_deletion: false,
            },
        );
        assert_eq!(non_func, Some(ViolationSeverityTier::ConservativeWarning));

        let func = classify_violation_severity(
            defect,
            Residue::W,
            &col_stat,
            ViolationSeverityContext {
                neff: 100.0,
                anchor_mode: ReferenceAnchorMode::AutoMatchedClade {
                    impossible_site: true,
                },
                is_functional_site: true,
                is_exact_vault_member: false,
                in_multi_col_internal_deletion: false,
            },
        );
        assert_eq!(func, Some(ViolationSeverityTier::UltraconservedError));
    }

    #[test]
    fn test_wave_d2_interleaved_internal_deletion_run_escalates_conserved_core_columns() {
        // 20-column centroid; unbroken internal deletion across columns 5..=12 where 3 conserved
        // columns (5, 7, 10) are interleaved with non-conserved columns inside one deletion run.
        let mut cols = Vec::with_capacity(20);
        let mut counts_conserved = [0u32; Residue::COUNT];
        counts_conserved[0] = 100;
        let mut counts_variable = [0u32; Residue::COUNT];
        for slot in counts_variable.iter_mut().take(20) {
            *slot = 5;
        }
        for c in 0..20u16 {
            let col0 = CentroidCol0::new(c).expect("col0");
            let is_cons = matches!(c, 5 | 7 | 10);
            let cnt = if is_cons {
                &counts_conserved
            } else {
                &counts_variable
            };
            cols.push(ColumnConservationStats::from_counts(
                col0,
                cnt,
                100,
                Residue::A,
            ));
        }
        let prof = CladeConservationProfile {
            cluster_id: ClusterId::new(1).expect("cid"),
            total_cluster_seqs: 100,
            matched_seq_count: 100,
            neff: 80.0,
            neff_per_sqrt_len: 80.0 / 20.0_f32.sqrt(),
            foldability_tier: crate::reader::FoldabilityTier::AlphaFold3Ready,
            centroid_residues: vec![Residue::A; 20],
            columns: cols,
        };
        let mut query_at_col: Vec<Option<(QueryCol0, Residue)>> = (0..20u16)
            .map(|c| Some((QueryCol0::new(c).expect("q"), Residue::A)))
            .collect();
        for slot in &mut query_at_col[5..=12] {
            *slot = None;
        }
        let envelope = AlignedDomainEnvelope {
            anchored_col_mask: (0..20).map(|c| !(5..=12).contains(&c)).collect(),
            anchored_centroid_span: Some((0, 19)),
            anchored_query_span: Some((0, 19)),
            aligned_domain_residues: 12,
        };
        let mask = build_multi_col_internal_deletion_mask(20, &prof, &query_at_col, &envelope);
        assert!(
            mask[5] && mask[7] && mask[10],
            "Interleaved >=3 conserved core deletion run must escalate"
        );
        assert!(
            !mask[6],
            "Non-conserved deleted column must remain unmarked"
        );
        assert!(
            !mask[0] && !mask[19],
            "Aligned flanking columns must remain unmarked"
        );
    }

    fn make_s86_t14_impossible_col(col_idx: CentroidCol0) -> ColumnConservationStats {
        let mut counts = [0u32; Residue::COUNT];
        counts[Residue::S.as_usize()] = 86;
        counts[Residue::T.as_usize()] = 14;
        ColumnConservationStats::from_counts(col_idx, &counts, 100, Residue::S)
    }

    fn assert_explicit_not_weaker(
        defect: ConstructDefect,
        dom: Residue,
        stat: &ColumnConservationStats,
        base_ctx: ViolationSeverityContext,
    ) {
        let impossible = match base_ctx.anchor_mode {
            ReferenceAnchorMode::ExplicitParent { impossible_site }
            | ReferenceAnchorMode::AutoMatchedClade { impossible_site } => impossible_site,
        };
        let auto_ctx = ViolationSeverityContext {
            anchor_mode: ReferenceAnchorMode::from_flags(false, impossible),
            ..base_ctx
        };
        let explicit_ctx = ViolationSeverityContext {
            anchor_mode: ReferenceAnchorMode::from_flags(true, impossible),
            ..base_ctx
        };
        let auto_tier = classify_violation_severity(defect, dom, stat, auto_ctx);
        let explicit_tier = classify_violation_severity(defect, dom, stat, explicit_ctx);
        match (explicit_tier, auto_tier) {
            (Some(e), Some(a)) => assert!(
                e <= a,
                "ExplicitParent ({e:?}) must be at least as strict as AutoMatchedClade ({a:?})"
            ),
            (Some(_) | None, None) => {}
            (None, Some(a)) => {
                panic!("ExplicitParent must never drop AutoMatchedClade violation ({a:?})")
            }
        }
    }

    #[test]
    fn p1_2_unanchored_exact_member_conservative_impossible_site_returns_none_and_no_lockstep() {
        let col7 = CentroidCol0::new(7).expect("col7");
        let mut counts_v95_i5 = [0u32; Residue::COUNT];
        counts_v95_i5[Residue::V.as_usize()] = 95;
        counts_v95_i5[Residue::I.as_usize()] = 5;
        let stat_vm = ColumnConservationStats::from_counts(col7, &counts_v95_i5, 100, Residue::V);
        assert!(
            super::super::conservation::is_single_query_evolutionary_impossibility(
                &stat_vm,
                120.0,
                Residue::M
            ),
            "M (0% clade freq, BLOSUM62(M,V)=+1) triggers impossible_site at Neff=120"
        );
        let sub_m = ConstructDefect::Substituted {
            query_pos: QueryCol0::new(7).expect("q7"),
            actual: Residue::M,
        };
        let exact_auto = ViolationSeverityContext {
            neff: 120.0,
            anchor_mode: ReferenceAnchorMode::from_flags(false, true),
            is_functional_site: false,
            is_exact_vault_member: true,
            in_multi_col_internal_deletion: false,
        };
        assert_eq!(
            classify_violation_severity(sub_m, Residue::V, &stat_vm, exact_auto),
            None,
            "P1-2: exact WT member with conservative BLOSUM62>0 at non-functional impossible_site must suppress violation"
        );
        let non_exact_auto = ViolationSeverityContext {
            is_exact_vault_member: false,
            ..exact_auto
        };
        assert_eq!(
            classify_violation_severity(sub_m, Residue::V, &stat_vm, non_exact_auto),
            Some(ViolationSeverityTier::CladeDivergenceInfo),
            "P1-2: non-exact unanchored conservative BLOSUM62>0 substitution must emit CladeDivergenceInfo"
        );

        let mut counts_noisy = [0u32; Residue::COUNT];
        counts_noisy[Residue::V.as_usize()] = 55;
        counts_noisy[Residue::I.as_usize()] = 20;
        counts_noisy[Residue::L.as_usize()] = 15;
        counts_noisy[Residue::A.as_usize()] = 10;
        let stat_noisy = ColumnConservationStats::from_counts(col7, &counts_noisy, 100, Residue::V);
        assert!(
            !passes_functional_site_conservation_floor(&stat_noisy),
            "H > 1.20 bits fails functional-site conservation floor"
        );
        let mut centroid = vec![Residue::A; 16];
        centroid[7] = Residue::V;
        let mut query = centroid.clone();
        query[7] = Residue::M;
        let cols: Vec<ColumnConservationStats> = (0..16u16)
            .map(|i| {
                let c = CentroidCol0::new(i).expect("c");
                if i == 7 {
                    stat_noisy.clone()
                } else {
                    let mut cnt = [0u32; Residue::COUNT];
                    cnt[Residue::A.as_usize()] = 100;
                    ColumnConservationStats::from_counts(c, &cnt, 100, Residue::A)
                }
            })
            .collect();
        let prof = CladeConservationProfile {
            cluster_id: ClusterId::new(1).expect("cid"),
            total_cluster_seqs: 120,
            matched_seq_count: 120,
            neff: 120.0,
            neff_per_sqrt_len: 120.0 / 16.0_f32.sqrt(),
            foldability_tier: crate::reader::FoldabilityTier::AlphaFold3Ready,
            centroid_residues: centroid.clone(),
            columns: cols,
        };
        let query_at_col: Vec<Option<(QueryCol0, Residue)>> = query
            .iter()
            .enumerate()
            .map(|(i, &r)| Some((QueryCol0::try_from_usize(i).expect("q"), r)))
            .collect();
        let envelope = AlignedDomainEnvelope::compute(&centroid, &query_at_col);
        let (_violations, has_unanchored_impossible_site) = collect_construct_violations(
            &query_at_col,
            &envelope,
            &ConstructViolationEvalSpec {
                query: &query,
                centroid: &centroid,
                clade_profile: Some(&prof),
                contact_positions: &[col7],
                is_exact_vault_member: true,
                has_explicit_reference_parent: false,
            },
        );
        assert!(
            !has_unanchored_impossible_site,
            "P1-2 lockstep: non-conserved functional-site mask with BLOSUM62>0 must not set has_unanchored_impossible_site"
        );
    }

    #[test]
    fn explicit_parent_severity_monotonicity_across_defect_kinds() {
        let col7 = CentroidCol0::new(7).expect("col7");
        let stat7 = make_s86_t14_impossible_col(col7);
        assert!(!passes_smoothed_clade_conservation_gate(&stat7));
        assert!(
            super::super::conservation::is_single_query_evolutionary_impossibility(
                &stat7,
                120.0,
                Residue::W
            )
        );

        let mut counts_a92_s8 = [0u32; Residue::COUNT];
        counts_a92_s8[Residue::A.as_usize()] = 92;
        counts_a92_s8[Residue::S.as_usize()] = 8;
        let col10 = CentroidCol0::new(10).expect("col10");
        let stat_del = ColumnConservationStats::from_counts(col10, &counts_a92_s8, 100, Residue::A);
        assert!(passes_smoothed_clade_conservation_gate(&stat_del));
        assert!(!stat_del.is_ultraconserved());

        let qpos7 = QueryCol0::new(7).expect("qpos7");
        let sub_w = ConstructDefect::Substituted {
            query_pos: qpos7,
            actual: Residue::W,
        };
        let sub_t = ConstructDefect::Substituted {
            query_pos: qpos7,
            actual: Residue::T,
        };
        let del_7 = ConstructDefect::Deleted {
            junction_query_pos: Some(qpos7),
        };
        let imp_ctx = ViolationSeverityContext {
            neff: 120.0,
            anchor_mode: ReferenceAnchorMode::from_flags(false, true),
            is_functional_site: false,
            is_exact_vault_member: false,
            in_multi_col_internal_deletion: false,
        };
        assert_explicit_not_weaker(sub_w, Residue::S, &stat7, imp_ctx);
        assert_explicit_not_weaker(
            sub_w,
            Residue::S,
            &stat7,
            ViolationSeverityContext {
                is_functional_site: true,
                ..imp_ctx
            },
        );
        assert_explicit_not_weaker(sub_t, Residue::S, &stat7, imp_ctx);
        assert_explicit_not_weaker(
            sub_t,
            Residue::S,
            &stat7,
            ViolationSeverityContext {
                is_exact_vault_member: true,
                ..imp_ctx
            },
        );
        assert_explicit_not_weaker(
            del_7,
            Residue::A,
            &stat_del,
            ViolationSeverityContext {
                anchor_mode: ReferenceAnchorMode::from_flags(false, false),
                in_multi_col_internal_deletion: true,
                ..imp_ctx
            },
        );
    }

    #[test]
    fn explicit_parent_never_skips_non_gate_impossible_site_end_to_end() {
        let col7 = CentroidCol0::new(7).expect("col7");
        let stat7 = make_s86_t14_impossible_col(col7);
        let mut centroid = vec![Residue::A; 16];
        centroid[7] = Residue::S;
        let mut query = centroid.clone();
        query[7] = Residue::W;

        let mut counts_a = [0u32; Residue::COUNT];
        counts_a[Residue::A.as_usize()] = 100;
        let cols: Vec<ColumnConservationStats> = (0..16u16)
            .map(|c| {
                let col0 = CentroidCol0::new(c).expect("col0");
                if c == 7 {
                    stat7.clone()
                } else {
                    ColumnConservationStats::from_counts(col0, &counts_a, 100, Residue::A)
                }
            })
            .collect();
        let prof = CladeConservationProfile {
            cluster_id: ClusterId::new(1).expect("cid"),
            total_cluster_seqs: 120,
            matched_seq_count: 120,
            neff: 120.0,
            neff_per_sqrt_len: 120.0 / 16.0_f32.sqrt(),
            foldability_tier: crate::reader::FoldabilityTier::AlphaFold3Ready,
            centroid_residues: centroid.clone(),
            columns: cols,
        };
        let query_at_col: Vec<Option<(QueryCol0, Residue)>> = query
            .iter()
            .enumerate()
            .map(|(i, &r)| Some((QueryCol0::try_from_usize(i).expect("q"), r)))
            .collect();
        let envelope = AlignedDomainEnvelope::compute(&centroid, &query_at_col);

        let (auto_v, auto_unanchored_imp) = collect_construct_violations(
            &query_at_col,
            &envelope,
            &ConstructViolationEvalSpec {
                query: &query,
                centroid: &centroid,
                clade_profile: Some(&prof),
                contact_positions: &[],
                is_exact_vault_member: false,
                has_explicit_reference_parent: false,
            },
        );
        let (exp_v, exp_unanchored_imp) = collect_construct_violations(
            &query_at_col,
            &envelope,
            &ConstructViolationEvalSpec {
                query: &query,
                centroid: &centroid,
                clade_profile: Some(&prof),
                contact_positions: &[],
                is_exact_vault_member: false,
                has_explicit_reference_parent: true,
            },
        );
        assert!(auto_unanchored_imp);
        assert!(
            !exp_unanchored_imp,
            "has_unanchored_impossible_site must remain false when has_explicit_reference_parent == true"
        );
        let auto_col7 = auto_v
            .iter()
            .find(|v| v.centroid_col == col7)
            .expect("auto mode must report impossible col 7");
        let exp_col7 = exp_v
            .iter()
            .find(|v| v.centroid_col == col7)
            .expect("explicit parent mode must NOT skip impossible col 7");
        assert!(
            exp_col7.severity_tier <= auto_col7.severity_tier,
            "explicit parent tier ({:?}) must be at least as strict as auto tier ({:?})",
            exp_col7.severity_tier,
            auto_col7.severity_tier
        );
    }

    fn make_hydrophobic_variable_clade(
        centroid: &[Residue],
        matched_seqs: u32,
        del_range: core::ops::Range<usize>,
        del_non_gap_count: u32,
        neff: f32,
    ) -> CladeConservationProfile {
        let cols: Vec<ColumnConservationStats> = centroid
            .iter()
            .enumerate()
            .map(|(c, &dom)| {
                let col0 = CentroidCol0::try_from_usize(c).expect("col0");
                let mut counts = [0u32; Residue::COUNT];
                if del_range.contains(&c) {
                    // Hydrophobic core variability (I/V/L/M): dominant freq ~45% < 90%,
                    // failing passes_smoothed_clade_conservation_gate while keeping high occupancy.
                    let q1 = (del_non_gap_count * 45) / 100;
                    let q2 = (del_non_gap_count * 30) / 100;
                    let q3 = del_non_gap_count.saturating_sub(q1 + q2);
                    counts[Residue::V.as_usize()] = q1;
                    counts[Residue::I.as_usize()] = q2;
                    counts[Residue::L.as_usize()] = q3;
                    ColumnConservationStats::from_counts(col0, &counts, matched_seqs, Residue::V)
                } else {
                    counts[dom.as_usize()] = matched_seqs;
                    ColumnConservationStats::from_counts(col0, &counts, matched_seqs, dom)
                }
            })
            .collect();
        CladeConservationProfile {
            cluster_id: ClusterId::new(1).expect("cid"),
            total_cluster_seqs: matched_seqs,
            matched_seq_count: matched_seqs,
            neff,
            neff_per_sqrt_len: neff / (centroid.len().max(1) as f32).sqrt(),
            foldability_tier: crate::reader::FoldabilityTier::ModerateConfidence,
            centroid_residues: centroid.to_vec(),
            columns: cols,
        }
    }

    #[test]
    fn wave3b_buried_core_deletion_catches_4aa_and_8aa_in_both_anchor_modes() {
        let centroid: Vec<Residue> = b"MKTAYIAKQRQISFVKSHVVIYTTGSQLEERLGLIEVQAPILSRVGDGTQ"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let mut q_del8 = centroid[..18].to_vec();
        q_del8.extend_from_slice(&centroid[26..]);
        let prof = make_hydrophobic_variable_clade(&centroid, 100, 18..26, 95, 25.0);
        let mut core_states = vec![Centroid3dCoreState::None; centroid.len()];
        core_states[18] = Centroid3dCoreState::StructuredBuried;
        core_states[19] = Centroid3dCoreState::StructuredBuried;
        core_states[20] = Centroid3dCoreState::StructuredBuried;

        let spec_auto = ConstructViolationEvalSpec {
            query: &q_del8,
            centroid: &centroid,
            clade_profile: Some(&prof),
            contact_positions: &[],
            is_exact_vault_member: false,
            has_explicit_reference_parent: false,
        };
        assert!(
            evaluate_construct_domain_violations(&spec_auto)
                .expect("eval")
                .violations
                .is_empty()
        );
        let eval_3d_auto =
            evaluate_construct_domain_violations_with_3d_core(&spec_auto, || core_states.clone())
                .expect("eval 3d auto");
        assert_eq!(eval_3d_auto.violations.len(), 3);
        assert!(eval_3d_auto.violations.iter().all(|v| {
            matches!(v.defect, ConstructDefect::Deleted { .. })
                && v.severity_tier == ViolationSeverityTier::UltraconservedError
        }));
        let eval_3d_exp = evaluate_construct_domain_violations_with_3d_core(
            &ConstructViolationEvalSpec {
                has_explicit_reference_parent: true,
                ..spec_auto
            },
            || core_states.clone(),
        )
        .expect("eval 3d exp");
        assert!(eval_3d_exp.violations.iter().all(|v| {
            matches!(v.defect, ConstructDefect::Deleted { .. })
                && v.severity_tier == ViolationSeverityTier::UltraconservedError
        }));

        // Amphipathic α-helix turn deletion (`PAAM` -> left-shifted `MPAA`): 1 buried + 2 exposed
        // structured residues in a 4-aa deletion run must escalate cleanly.
        let mut amphipathic_states = vec![Centroid3dCoreState::None; centroid.len()];
        amphipathic_states[19] = Centroid3dCoreState::StructuredBuried;
        amphipathic_states[20] = Centroid3dCoreState::StructuredExposed;
        amphipathic_states[21] = Centroid3dCoreState::StructuredExposed;
        let mut q_del4 = centroid[..18].to_vec();
        q_del4.extend_from_slice(&centroid[22..]);
        let eval_del4 = evaluate_construct_domain_violations_with_3d_core(
            &ConstructViolationEvalSpec {
                query: &q_del4,
                ..spec_auto
            },
            || amphipathic_states.clone(),
        )
        .expect("eval del4");
        assert_eq!(eval_del4.violations.len(), 1);
        assert!(
            eval_del4
                .violations
                .iter()
                .all(|v| v.severity_tier == ViolationSeverityTier::UltraconservedError)
        );
    }

    #[test]
    fn wave3b_buried_core_deletion_abstains_on_loops_and_exposed_helices() {
        let centroid: Vec<Residue> = b"MKTAYIAKQRQISFVKSHVVIYTTGSQLEERLGLIEVQAPILSRVGDGTQ"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let mut q_del8 = centroid[..18].to_vec();
        q_del8.extend_from_slice(&centroid[26..]);
        let prof = make_hydrophobic_variable_clade(&centroid, 100, 18..26, 95, 25.0);
        let spec_auto = ConstructViolationEvalSpec {
            query: &q_del8,
            centroid: &centroid,
            clade_profile: Some(&prof),
            contact_positions: &[],
            is_exact_vault_member: false,
            has_explicit_reference_parent: false,
        };
        assert!(
            evaluate_construct_domain_violations_with_3d_core(&spec_auto, || {
                vec![Centroid3dCoreState::None; centroid.len()]
            })
            .expect("eval coil")
            .violations
            .is_empty()
        );
        // Purely solvent-exposed helix/strand (`0` buried residues) must NOT falsely escalate.
        let mut exposed_only = vec![Centroid3dCoreState::None; centroid.len()];
        for s in &mut exposed_only[18..26] {
            *s = Centroid3dCoreState::StructuredExposed;
        }
        assert!(
            evaluate_construct_domain_violations_with_3d_core(&spec_auto, || exposed_only.clone())
                .expect("eval exposed helix")
                .violations
                .is_empty()
        );
    }

    #[test]
    fn wave3b_buried_core_deletion_abstains_on_gappy_short_wt_and_non_indel() {
        use core::cell::Cell;

        let centroid: Vec<Residue> = b"MKTAYIAKQRQISFVKSHVVIYTTGSQLEERLGLIEVQAPILSRVGDGTQ"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let mut q_del8 = centroid[..18].to_vec();
        q_del8.extend_from_slice(&centroid[26..]);
        let prof = make_hydrophobic_variable_clade(&centroid, 100, 18..26, 95, 25.0);
        let mut core_states = vec![Centroid3dCoreState::None; centroid.len()];
        core_states[18] = Centroid3dCoreState::StructuredBuried;
        core_states[19] = Centroid3dCoreState::StructuredBuried;
        core_states[20] = Centroid3dCoreState::StructuredBuried;
        let spec_auto = ConstructViolationEvalSpec {
            query: &q_del8,
            centroid: &centroid,
            clade_profile: Some(&prof),
            contact_positions: &[],
            is_exact_vault_member: false,
            has_explicit_reference_parent: false,
        };

        let prof_gappy = make_hydrophobic_variable_clade(&centroid, 100, 18..26, 70, 25.0);
        let called_gappy = Cell::new(false);
        assert!(
            evaluate_construct_domain_violations_with_3d_core(
                &ConstructViolationEvalSpec {
                    clade_profile: Some(&prof_gappy),
                    ..spec_auto
                },
                || {
                    called_gappy.set(true);
                    core_states.clone()
                },
            )
            .expect("eval gappy")
            .violations
            .is_empty()
        );
        assert!(!called_gappy.get());

        let mut q_del2 = centroid[..18].to_vec();
        q_del2.extend_from_slice(&centroid[20..]);
        let called_del2 = Cell::new(false);
        assert!(
            evaluate_construct_domain_violations_with_3d_core(
                &ConstructViolationEvalSpec {
                    query: &q_del2,
                    ..spec_auto
                },
                || {
                    called_del2.set(true);
                    core_states.clone()
                },
            )
            .expect("eval del2")
            .violations
            .is_empty()
        );
        assert!(!called_del2.get());

        let called_wt = Cell::new(false);
        assert!(
            evaluate_construct_domain_violations_with_3d_core(
                &ConstructViolationEvalSpec {
                    is_exact_vault_member: true,
                    has_explicit_reference_parent: false,
                    ..spec_auto
                },
                || {
                    called_wt.set(true);
                    core_states.clone()
                },
            )
            .expect("eval wt")
            .violations
            .is_empty()
        );
        assert!(!called_wt.get());

        let called_no_indel = Cell::new(false);
        assert!(
            evaluate_construct_domain_violations_with_3d_core(
                &ConstructViolationEvalSpec {
                    query: &centroid,
                    ..spec_auto
                },
                || {
                    called_no_indel.set(true);
                    core_states.clone()
                },
            )
            .expect("eval no indel")
            .violations
            .is_empty()
        );
        assert!(!called_no_indel.get());
    }

    #[test]
    fn wave3b_project_model_atom_core_states_enforces_bijection_and_homology_floor() {
        let centroid: Vec<Residue> = b"MKTAYIAKQRQISFVKSHVVIYTTGSQLEERLGLIEVQAPILSRVGDGTQ"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let mut core_states = vec![Centroid3dCoreState::None; centroid.len()];
        core_states[18] = Centroid3dCoreState::StructuredBuried;
        core_states[19] = Centroid3dCoreState::StructuredExposed;
        core_states[20] = Centroid3dCoreState::StructuredBuried;
        assert!(
            project_model_atom_core_states_to_centroid_cols(
                &centroid,
                &centroid,
                &[Centroid3dCoreState::StructuredBuried; 10]
            )
            .is_empty()
        );
        assert!(
            project_model_atom_core_states_to_centroid_cols(
                &vec![Residue::P; centroid.len()],
                &centroid,
                &core_states
            )
            .is_empty()
        );
        assert_eq!(
            project_model_atom_core_states_to_centroid_cols(&centroid, &centroid, &core_states),
            core_states
        );
    }

    #[test]
    fn wave1c_cofactor_contact_conservation_floor_and_monotonicity() {
        let col5 = CentroidCol0::new(5).expect("col5");
        let qpos5 = QueryCol0::new(5).expect("qpos5");
        let sub_a = ConstructDefect::Substituted {
            actual: Residue::A,
            query_pos: qpos5,
        };

        // 1. Conserved catalytic/coordinating site (H=0.00 bits, occ=1.00, non_gap=100 >= 5):
        //    passes floor and escalates to UltraconservedError under ExplicitParent & impossible Auto.
        let mut counts_cat = [0u32; Residue::COUNT];
        counts_cat[Residue::H.as_usize()] = 100;
        let stat_cat = ColumnConservationStats::from_counts(col5, &counts_cat, 100, Residue::H);
        assert!(passes_functional_site_conservation_floor(&stat_cat));
        let cat_ctx = ViolationSeverityContext {
            neff: 80.0,
            anchor_mode: ReferenceAnchorMode::from_flags(true, true),
            is_functional_site: true,
            is_exact_vault_member: false,
            in_multi_col_internal_deletion: false,
        };
        assert_eq!(
            classify_violation_severity(sub_a, Residue::H, &stat_cat, cat_ctx),
            Some(ViolationSeverityTier::UltraconservedError)
        );
        assert_explicit_not_weaker(sub_a, Residue::H, &stat_cat, cat_ctx);

        // 2. Hypervariable pocket-rim cofactor contact (H ~ 2.62 bits > 1.20, occ=1.00, non_gap=100):
        //    fails floor and MUST NOT escalate to UltraconservedError or pass cofactor bypass.
        let mut counts_var = [0u32; Residue::COUNT];
        for r in [
            Residue::S,
            Residue::K,
            Residue::T,
            Residue::N,
            Residue::Q,
            Residue::E,
            Residue::D,
        ] {
            counts_var[r.as_usize()] = 14;
        }
        counts_var[Residue::S.as_usize()] = 16;
        let stat_var = ColumnConservationStats::from_counts(col5, &counts_var, 100, Residue::S);
        assert!(stat_var.shannon_entropy_bits > 2.5);
        assert!(!passes_functional_site_conservation_floor(&stat_var));
        let var_ctx = ViolationSeverityContext {
            neff: 80.0,
            anchor_mode: ReferenceAnchorMode::from_flags(true, false),
            is_functional_site: true,
            is_exact_vault_member: false,
            in_multi_col_internal_deletion: false,
        };
        assert_ne!(
            classify_violation_severity(
                ConstructDefect::Substituted {
                    actual: Residue::K,
                    query_pos: qpos5,
                },
                Residue::S,
                &stat_var,
                var_ctx,
            ),
            Some(ViolationSeverityTier::UltraconservedError)
        );

        // 3. Low-occupancy cofactor contact (occ = 0.75 < 0.85) fails floor.
        let mut counts_low_occ = [0u32; Residue::COUNT];
        counts_low_occ[Residue::H.as_usize()] = 75;
        let stat_low_occ =
            ColumnConservationStats::from_counts(col5, &counts_low_occ, 100, Residue::H);
        assert!(!passes_functional_site_conservation_floor(&stat_low_occ));

        // 4. Small/shallow cluster (non_gap = 2 < 5, H = 0.00 bits, occ = 1.00): fails floor so
        //    cofactor contacts cannot bypass CladeEvalOutcome::ShallowClade via sample collapse!
        let mut counts_tiny = [0u32; Residue::COUNT];
        counts_tiny[Residue::H.as_usize()] = 2;
        let stat_tiny = ColumnConservationStats::from_counts(col5, &counts_tiny, 2, Residue::H);
        assert!(!passes_functional_site_conservation_floor(&stat_tiny));
        assert_ne!(
            classify_violation_severity(
                sub_a,
                Residue::H,
                &stat_tiny,
                ViolationSeverityContext {
                    neff: 1.4,
                    anchor_mode: ReferenceAnchorMode::from_flags(true, false),
                    is_functional_site: true,
                    is_exact_vault_member: false,
                    in_multi_col_internal_deletion: false,
                },
            ),
            Some(ViolationSeverityTier::UltraconservedError)
        );
    }

    fn build_16col_cofactor_profile(
        centroid: &[Residue],
        col5_counts: &[u32; Residue::COUNT],
        bg_count: u32,
        matched: u32,
        neff: f32,
    ) -> CladeConservationProfile {
        let mut counts_a = [0u32; Residue::COUNT];
        counts_a[Residue::A.as_usize()] = bg_count;
        let columns: Vec<ColumnConservationStats> = (0..16u16)
            .map(|c| {
                let col0 = CentroidCol0::new(c).expect("col0");
                if c == 5 {
                    ColumnConservationStats::from_counts(col0, col5_counts, matched, Residue::S)
                } else {
                    ColumnConservationStats::from_counts(col0, &counts_a, matched, Residue::A)
                }
            })
            .collect();
        CladeConservationProfile {
            cluster_id: ClusterId::new(1).expect("cid"),
            total_cluster_seqs: matched,
            matched_seq_count: matched,
            neff,
            neff_per_sqrt_len: neff / 16.0_f32.sqrt(),
            foldability_tier: crate::reader::FoldabilityTier::from_neff(neff),
            centroid_residues: centroid.to_vec(),
            columns,
        }
    }

    #[test]
    fn wave1c_hypervariable_and_small_clade_cofactor_contacts_emit_zero_violations_end_to_end() {
        let mut centroid = vec![Residue::A; 16];
        centroid[5] = Residue::S;
        let mut query = centroid.clone();
        query[5] = Residue::K;
        let query_at_col: Vec<Option<(QueryCol0, Residue)>> = query
            .iter()
            .enumerate()
            .map(|(i, &r)| Some((QueryCol0::try_from_usize(i).expect("q"), r)))
            .collect();
        let envelope = AlignedDomainEnvelope::compute(&centroid, &query_at_col);
        let col5 = CentroidCol0::new(5).expect("col5");

        let mut counts_var = [0u32; Residue::COUNT];
        for r in [
            Residue::S,
            Residue::K,
            Residue::T,
            Residue::N,
            Residue::Q,
            Residue::E,
            Residue::D,
        ] {
            counts_var[r.as_usize()] = 14;
        }
        counts_var[Residue::S.as_usize()] = 16;
        let prof_var = build_16col_cofactor_profile(&centroid, &counts_var, 100, 100, 80.0);
        let (viols_var, _) = collect_construct_violations(
            &query_at_col,
            &envelope,
            &ConstructViolationEvalSpec {
                query: &query,
                centroid: &centroid,
                clade_profile: Some(&prof_var),
                contact_positions: &[col5],
                is_exact_vault_member: false,
                has_explicit_reference_parent: true,
            },
        );
        assert!(
            viols_var.is_empty(),
            "Hypervariable pocket-rim cofactor contact must emit 0 violations: {viols_var:?}"
        );

        let mut counts_tiny_s = [0u32; Residue::COUNT];
        counts_tiny_s[Residue::S.as_usize()] = 2;
        let prof_tiny = build_16col_cofactor_profile(&centroid, &counts_tiny_s, 2, 2, 1.4);
        let (viols_tiny, _) = collect_construct_violations(
            &query_at_col,
            &envelope,
            &ConstructViolationEvalSpec {
                query: &query,
                centroid: &centroid,
                clade_profile: Some(&prof_tiny),
                contact_positions: &[col5],
                is_exact_vault_member: false,
                has_explicit_reference_parent: true,
            },
        );
        assert!(
            viols_tiny.is_empty(),
            "2-seq shallow cluster cofactor contact must emit 0 violations (never bypass ShallowClade): {viols_tiny:?}"
        );
    }
}
