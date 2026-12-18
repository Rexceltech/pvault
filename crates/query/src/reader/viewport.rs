//! Virtualized 2D MSA Viewport Tiles & Construct Pinning (`pvault_query::reader::viewport`).

use crate::reader::conservation::{ColumnConservationStats, MIN_VIOLATION_NON_GAP_COUNT};
use crate::reader::{CentroidProfile, CladeConservationProfile, VaultReader};
use core::num::NonZeroU16;
use pvault_codec::delta_codec::{DeltaDecodeContext, decode_record_to_a3m_sliced_with_lut_into};
use pvault_core::blosum::{BLOSUM62_BG_PROBS, BLOSUM62_SCORES};
use pvault_core::prosite::mark_catalytic_and_cofactor_conserved_residues;
use pvault_core::search::align_query_to_centroid;
use pvault_core::types::{
    CentroidCol, CentroidCol0, CentroidColSpan0, ClusterId, ClusterMemberRole, Construct,
    ConstructDefect, ConstructSpan1, DeltaOp, FrameProjection, MemberSpan1, ModelAtom,
    ModelAtomIdx0, Percentage, QueryCol0, QueryColSpan0, RawClusterMeta, Residue, RowWindow, SeqId,
    SequenceDelta, TaxId,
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
    pub anchored_centroid_span: Option<CentroidColSpan0>,
    pub anchored_query_span: Option<QueryColSpan0>,
    pub aligned_domain_residues: u16,
}

const _: () = assert!(core::mem::size_of::<Option<CentroidColSpan0>>() == 4);
const _: () = assert!(core::mem::size_of::<Option<QueryColSpan0>>() == 4);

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

        let anchored_centroid_span = first_c
            .zip(last_c)
            .and_then(|(fc, lc)| CentroidColSpan0::from_half_open_usize(fc, lc.saturating_add(1)));
        let anchored_query_span = anchored_centroid_span.and_then(|span| {
            let fq = query_at_centroid_col[span.start_usize()]?.0.as_usize();
            let lq = query_at_centroid_col[span.end_usize() - 1]?.0.as_usize();
            QueryColSpan0::from_half_open_usize(fq, lq.saturating_add(1))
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
    /// `true` when the caller anchored an explicit reference cluster/viewport (`cluster_selector`,
    /// `batch_construct_seqs`, `dms_span`, or MSA viewport inspection); `false` for unanchored
    /// standalone FASTA construct audits (`INV-WAVE5-CLADE-ENTROPY-1`).
    pub has_explicit_reference_parent: bool,
    /// Optional bounded explicit parent sequence (`INV-PR3-PARENT-EXACT-DIFF-5`). When `Some`,
    /// centroid columns inside `parent`'s aligned envelope activate explicit-parent escalation,
    /// override `is_exact_vault_member` when `query` differs from `parent`, and exempt both shared
    /// substitutions and shared lineage deletions relative to the cluster centroid.
    pub explicit_parent_residues: Option<&'a [Residue]>,
    /// Optional full residue sequence of a high-identity matched cluster member (e.g., from
    /// `ClusterParentMatch::HighIdentityMember`) for Guard-2 aligned-span identity and per-column
    /// wild-type consensus verification (`INV-PR3-UNANCHORED-ACTIVE-SITE-4`).
    pub best_parent_member_residues: Option<&'a [Residue]>,
    /// Optional matched `.p3d` structural template residue sequence (`active_3d_residues`) for
    /// Guard-2 aligned-span identity and per-column wild-type consensus verification
    /// (`INV-PR3-UNANCHORED-ACTIVE-SITE-4`).
    pub reference_3d_residues: Option<&'a [Residue]>,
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

        let (total_matched_seqs, visible_raw_ids) = match ordered_seq_ids {
            Some(ordered) => select_ordered_viewport_seq_ids(&meta, ordered, query.rows),
            None => select_viewport_seq_ids(&meta, query.filtered_seqs, query.rows),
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
                    explicit_parent_residues: None,
                    best_parent_member_residues: None,
                    reference_3d_residues: None,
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

fn select_ordered_viewport_seq_ids(
    meta: &RawClusterMeta,
    ordered: &[u32],
    rows: RowWindow,
) -> (u32, Vec<u32>) {
    let seq_range = meta.seq_id_range();
    let total = u32::try_from(ordered.len()).unwrap_or(u32::MAX);
    let start_rank = (rows.offset.min(total)) as usize;
    let end_rank = (rows.end_offset().min(total)) as usize;
    let ids = ordered[start_rank..end_rank]
        .iter()
        .copied()
        .filter(|id| seq_range.contains(id))
        .collect();
    (total, ids)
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
    query: &[Residue],
    is_exact_vault_member: bool,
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
        Some(span) if c > span.start_usize() && c < span.end_usize() - 1 => {
            let junction_query_pos = query_at_centroid_col[..c]
                .iter()
                .rev()
                .find_map(|entry| entry.map(|(qp, _)| qp));
            Some(ConstructDefect::Deleted { junction_query_pos })
        }
        Some(span) if c < span.start_usize() => {
            let first_c = span.start_usize();
            if is_exact_vault_member || first_c >= 25 || query.first() == Some(&Residue::M) {
                return None;
            }
            let junction_query_pos = (!query.is_empty()).then_some(QueryCol0::ZERO);
            Some(ConstructDefect::Deleted { junction_query_pos })
        }
        Some(span) => {
            let last_c = span.end_usize() - 1;
            let tail_unaligned = c_len.saturating_sub(1).saturating_sub(last_c);
            if is_exact_vault_member || tail_unaligned >= 25 {
                return None;
            }
            let junction_query_pos = query
                .len()
                .checked_sub(1)
                .and_then(QueryCol0::try_from_usize);
            Some(ConstructDefect::Deleted { junction_query_pos })
        }
        None => {
            if is_exact_vault_member || c_len >= 25 || query.first() == Some(&Residue::M) {
                return None;
            }
            let junction_query_pos = (!query.is_empty()).then_some(QueryCol0::ZERO);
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

/// Minimum effective best-clade sequence identity (`50.0%`) required for an unanchored
/// auto-matched clade to qualify as [`UnanchoredCladeConfidence::HighConfidence`]
/// (`INV-COF-UNANCHORED-CAP-2`).
const MIN_UNANCHORED_HIGH_CONF_PCT_ID: f32 = 50.0;
/// Minimum effective MSA depth (`Neff >= 10.0`) required for an unanchored auto-matched clade
/// to qualify as [`UnanchoredCladeConfidence::HighConfidence`] (`INV-COF-UNANCHORED-CAP-2`).
const MIN_UNANCHORED_HIGH_CONF_NEFF: f32 = 10.0;
/// Minimum observed clade allele frequency (`>= 0.05`) establishing a natural clade-supported
/// polymorphism on moderate-entropy columns (`!passes_smoothed_clade_conservation_gate`;
/// `INV-COF-ANCHORED-SUPPORT-3`).
const CLADE_SUPPORTED_POLYMORPHISM_MIN_FREQ: f32 = 0.05;
/// Maximum Dirichlet-smoothed entropy (`2.00 bits`) over the monotone severe vetted-cofactor
/// pocket substitution domain (`INV-COF-ANCHORED-SUPPORT-3`).
const MAX_EXPLICIT_COFACTOR_SEVERE_SUB_ENTROPY_BITS: f32 = 2.00;

/// Minimum aligned-span columns (`30 aa`) required by Guard 2 for near-identical mutant
/// active-site escalation (`INV-PR3-UNANCHORED-ACTIVE-SITE-4`).
const MIN_NEAR_IDENTICAL_ALIGNED_COLS: usize = 30;
/// Minimum aligned-span sequence identity (`>= 92.0%`) satisfying Guard 2
/// (`INV-PR3-UNANCHORED-ACTIVE-SITE-4`).
const MIN_NEAR_IDENTICAL_ALIGNED_PCT_ID: f32 = 92.0;
/// Alternative Guard-2 floor for longer domains (`>= 50 aa` aligned with `<= 5` substitutions)
/// (`INV-PR3-UNANCHORED-ACTIVE-SITE-4`).
const MIN_NEAR_IDENTICAL_LOW_SUB_ALIGNED_COLS: usize = 50;
const MAX_NEAR_IDENTICAL_ALIGNED_SUBS: usize = 5;
/// Strict Guard-3 empirical entropy ceiling (`<= 0.05 bits`) for unanchored active-site /
/// cofactor-ligand knockout escalation (`INV-PR3-UNANCHORED-ACTIVE-SITE-4`).
const MAX_UNANCHORED_KNOCKOUT_EMP_ENTROPY_BITS: f32 = 0.05;
/// Strict Guard-3 Dirichlet-smoothed entropy ceiling (`<= 0.25 bits`) for unanchored active-site /
/// cofactor-ligand knockout escalation (`INV-PR3-UNANCHORED-ACTIVE-SITE-4`).
const MAX_UNANCHORED_KNOCKOUT_SMOOTH_ENTROPY_BITS: f32 = 0.25;
/// Strict Guard-3 clade occupancy floor (`>= 0.95`) for unanchored active-site / cofactor-ligand
/// knockout escalation (`INV-PR3-UNANCHORED-ACTIVE-SITE-4`).
const MIN_UNANCHORED_KNOCKOUT_OCCUPANCY: f32 = 0.95;
/// Deep-clade Guard-3 ceilings for large heterogeneous clades (e.g., `uniref30_2601` where 10-15%
/// partial fragments raise empirical entropy and slightly lower occupancy even on invariant Zn/
/// active-site ligands; strictly gated behind `NearIdenticalMutant` Guards 1+2, `neff >= 10.0`,
/// `dominant_freq >= 0.90`, `occupancy >= MIN_FUNCTIONAL_SITE_ESCALATION_OCCUPANCY (0.85)` to
/// preserve `ExplicitParent >= AutoMatchedClade` monotonicity, `BLOSUM62 <= 0`, and `aa_freq < 0.02`).
const MIN_UNANCHORED_DEEP_KNOCKOUT_NON_GAP: u32 = 10;
const MIN_UNANCHORED_DEEP_KNOCKOUT_DOM_FREQ: f32 = 0.90;
const MIN_UNANCHORED_DEEP_KNOCKOUT_OCCUPANCY: f32 = MIN_FUNCTIONAL_SITE_ESCALATION_OCCUPANCY;
const MAX_UNANCHORED_DEEP_KNOCKOUT_EMP_ENTROPY_BITS: f32 = 0.50;
const MAX_UNANCHORED_DEEP_KNOCKOUT_SMOOTH_ENTROPY_BITS: f32 = 0.58;
const MAX_UNANCHORED_DEEP_KNOCKOUT_ACTUAL_FREQ: f32 = 0.02;

/// Closed 1-byte confidence classification for unanchored auto-matched clades
/// (`size_of::<Option<UnanchoredCladeConfidence>>() == 1`, `INV-COF-UNANCHORED-CAP-2`,
/// `INV-PR3-UNANCHORED-ACTIVE-SITE-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum UnanchoredCladeConfidence {
    /// Effective clade identity `< 50.0%` OR `Neff < 10.0` (remote / shallow / *de novo* clades):
    /// all substitutions and internal deletions cap at `CladeDivergenceInfo` (never `Warning`/`Error`).
    LowConfidenceOrRemote = 1,
    /// Effective clade identity `>= 50.0%` AND `Neff >= 10.0`: high-confidence active-site /
    /// impossible-site knockouts and multi-column core deletions cap at `ConservativeWarning`.
    HighConfidence = 2,
    /// Passes Guards 1 and 2 (`!is_exact_vault_member` AND high aligned-span identity to a
    /// consensus-carrying reference at this column): permits `UltraconservedError` strictly when
    /// Guard 3 holds, otherwise falls back to `HighConfidence` (`Neff >= 10`) or
    /// `LowConfidenceOrRemote` (`Neff < 10`).
    NearIdenticalMutant = 3,
}

const _: () = assert!(core::mem::size_of::<Option<UnanchoredCladeConfidence>>() == 1);

impl UnanchoredCladeConfidence {
    #[inline]
    fn classify(
        aligned_pct_id_to_centroid: f32,
        best_parent_member_pct_id: Option<f32>,
        is_exact_vault_member: bool,
        neff: f32,
    ) -> Self {
        if !neff.is_finite() || neff < MIN_UNANCHORED_HIGH_CONF_NEFF {
            return Self::LowConfidenceOrRemote;
        }
        let centroid_id = if aligned_pct_id_to_centroid.is_finite() {
            aligned_pct_id_to_centroid
        } else {
            0.0
        };
        let member_id = best_parent_member_pct_id
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        let exact_id = if is_exact_vault_member { 100.0 } else { 0.0 };
        let effective_pct_id = centroid_id.max(member_id).max(exact_id);
        if effective_pct_id >= MIN_UNANCHORED_HIGH_CONF_PCT_ID {
            Self::HighConfidence
        } else {
            Self::LowConfidenceOrRemote
        }
    }

    #[inline]
    fn is_high_confidence_for_neff(self, neff: f32) -> bool {
        match self {
            Self::LowConfidenceOrRemote => false,
            Self::HighConfidence => true,
            Self::NearIdenticalMutant => neff.is_finite() && neff >= MIN_UNANCHORED_HIGH_CONF_NEFF,
        }
    }
}

#[inline]
fn passes_unanchored_active_site_knockout_guard(
    defect: ConstructDefect,
    dominant_residue: Residue,
    col_stat: &ColumnConservationStats,
    neff: f32,
    is_functional_site: bool,
) -> bool {
    if !is_functional_site
        || col_stat.non_gap_count < MIN_VIOLATION_NON_GAP_COUNT
        || !neff.is_finite()
        || neff <= MIN_CLADE_DEL_NEFF
        || !col_stat.shannon_entropy_bits.is_finite()
        || !col_stat.smoothed_entropy_bits.is_finite()
        || !col_stat.occupancy.is_finite()
    {
        return false;
    }
    if col_stat.shannon_entropy_bits <= MAX_UNANCHORED_KNOCKOUT_EMP_ENTROPY_BITS
        && col_stat.smoothed_entropy_bits <= MAX_UNANCHORED_KNOCKOUT_SMOOTH_ENTROPY_BITS
        && col_stat.occupancy >= MIN_UNANCHORED_KNOCKOUT_OCCUPANCY
    {
        return true;
    }
    let dom_freq = col_stat.dominant_frequency();
    if neff < MIN_UNANCHORED_HIGH_CONF_NEFF
        || col_stat.non_gap_count < MIN_UNANCHORED_DEEP_KNOCKOUT_NON_GAP
        || !dom_freq.is_finite()
        || dom_freq < MIN_UNANCHORED_DEEP_KNOCKOUT_DOM_FREQ
        || col_stat.occupancy < MIN_UNANCHORED_DEEP_KNOCKOUT_OCCUPANCY
        || col_stat.shannon_entropy_bits > MAX_UNANCHORED_DEEP_KNOCKOUT_EMP_ENTROPY_BITS
        || col_stat.smoothed_entropy_bits > MAX_UNANCHORED_DEEP_KNOCKOUT_SMOOTH_ENTROPY_BITS
    {
        return false;
    }
    match defect {
        ConstructDefect::Deleted { .. } => true,
        ConstructDefect::Substituted { actual, .. } => {
            let actual_idx = actual.as_usize();
            let dom_idx = dominant_residue.as_usize();
            actual_idx < 20
                && dom_idx < 20
                && BLOSUM62_SCORES[actual_idx][dom_idx] <= 0
                && col_stat.aa_frequencies[actual_idx].is_finite()
                && col_stat.aa_frequencies[actual_idx] < MAX_UNANCHORED_DEEP_KNOCKOUT_ACTUAL_FREQ
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum ReferenceAnchorMode {
    ExplicitParent {
        impossible_site: bool,
    },
    AutoMatchedClade {
        impossible_site: bool,
        confidence: UnanchoredCladeConfidence,
    },
}

impl ReferenceAnchorMode {
    #[inline]
    const fn from_flags(
        has_explicit: bool,
        impossible_site: bool,
        confidence: UnanchoredCladeConfidence,
    ) -> Self {
        if has_explicit {
            Self::ExplicitParent { impossible_site }
        } else {
            Self::AutoMatchedClade {
                impossible_site,
                confidence,
            }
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

/// Returns `true` iff `actual` is a canonical, clade-supported polymorphism (`p(actual) >= 0.05`)
/// on a moderate-entropy column (`!passes_smoothed_clade_conservation_gate`;
/// `INV-COF-ANCHORED-SUPPORT-3`).
#[inline]
fn is_clade_supported_polymorphism(col_stat: &ColumnConservationStats, actual: Residue) -> bool {
    let actual_idx = actual.as_usize();
    actual_idx < 20
        && !passes_smoothed_clade_conservation_gate(col_stat)
        && col_stat.aa_frequencies[actual_idx].is_finite()
        && col_stat.aa_frequencies[actual_idx] >= CLADE_SUPPORTED_POLYMORPHISM_MIN_FREQ
}

fn classify_violation_severity(
    defect: ConstructDefect,
    dominant_residue: Residue,
    col_stat: &ColumnConservationStats,
    ctx: ViolationSeverityContext,
) -> Option<ViolationSeverityTier> {
    let strict_conserved = passes_smoothed_clade_conservation_gate(col_stat);
    // INV-COF-ANCHORED-SUPPORT-3: unified clade-supported polymorphism abstention across BOTH
    // anchor modes prevents BLOSUM62 <= 0 fall-through on natural polymorphisms and guarantees
    // permutation invariance on ~50/50 allele ties plus `ExplicitParent >= AutoMatchedClade`.
    if let ConstructDefect::Substituted { actual, .. } = defect
        && is_clade_supported_polymorphism(col_stat, actual)
    {
        return None;
    }
    let conserved_functional_site =
        ctx.is_functional_site && passes_functional_site_conservation_floor(col_stat);
    let impossible_site = match ctx.anchor_mode {
        ReferenceAnchorMode::AutoMatchedClade {
            impossible_site,
            confidence,
        } => {
            // INV-PR3-UNANCHORED-ACTIVE-SITE-4: when Guards 1 + 2 (`NearIdenticalMutant`) AND
            // Guard 3 (`is_functional_site`, `H_emp <= 0.05`, `H_smooth <= 0.25`, `occ >= 0.95`,
            // `non_gap >= 5`, `neff > 1.5`) all hold simultaneously, escalate unanchored
            // active-site / cofactor-ligand substitutions and deletions to `UltraconservedError`.
            if confidence == UnanchoredCladeConfidence::NearIdenticalMutant
                && passes_unanchored_active_site_knockout_guard(
                    defect,
                    dominant_residue,
                    col_stat,
                    ctx.neff,
                    ctx.is_functional_site,
                )
            {
                return Some(ViolationSeverityTier::UltraconservedError);
            }
            let is_high_conf = confidence.is_high_confidence_for_neff(ctx.neff);
            // INV-COF-UNANCHORED-CAP-2: otherwise `HighConfidence` caps at `ConservativeWarning`,
            // while `LowConfidenceOrRemote` caps at `CladeDivergenceInfo`.
            return match defect {
                ConstructDefect::Deleted { .. } => {
                    if !ctx.in_multi_col_internal_deletion {
                        None
                    } else if is_high_conf {
                        Some(ViolationSeverityTier::ConservativeWarning)
                    } else {
                        Some(ViolationSeverityTier::CladeDivergenceInfo)
                    }
                }
                ConstructDefect::Substituted { actual, .. } => {
                    let s = BLOSUM62_SCORES[actual.as_usize()][dominant_residue.as_usize()];
                    if impossible_site && (conserved_functional_site || s <= 0) {
                        if is_high_conf {
                            Some(ViolationSeverityTier::ConservativeWarning)
                        } else {
                            Some(ViolationSeverityTier::CladeDivergenceInfo)
                        }
                    } else if s > 0
                        && (ctx.is_exact_vault_member
                            || (!impossible_site
                                && (!strict_conserved
                                    || (!conserved_functional_site
                                        && compute_blosum62_regularized_entropy_bits(
                                            col_stat, ctx.neff,
                                        ) > 0.25))))
                    {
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
            let s = BLOSUM62_SCORES[actual.as_usize()][dominant_residue.as_usize()];
            let actual_idx = actual.as_usize();
            let rare_nonconservative = actual_idx < 20
                && col_stat.aa_frequencies[actual_idx].is_finite()
                && col_stat.aa_frequencies[actual_idx] < CLADE_SUPPORTED_POLYMORPHISM_MIN_FREQ
                && s <= 0;
            if conserved_functional_site && (strict_conserved || rare_nonconservative) {
                return Some(ViolationSeverityTier::UltraconservedError);
            }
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
/// Maximum raw and Dirichlet-smoothed column Shannon entropy (`1.50 bits`) permitted unconditionally
/// for 3D buried-core deletion escalation (`P0-1`).
const MAX_3D_CORE_DEL_ENTROPY_BITS: f32 = 1.50;
/// Extended raw Shannon entropy ceiling (`2.00 bits = log2(4)`) permitted ONLY for chemically
/// conserved buried hydrophobic core columns (`>= 85%` `{I, L, V, M, F, W, Y, A}`, e.g. aliphatic
/// `V/I/L/M` core exchange in `INV-W3B-BURIED-CORE-DELETION-3`), never hypervariable columns.
const MAX_3D_HYDROPHOBIC_CORE_DEL_ENTROPY_BITS: f32 = 2.00;
/// Minimum hydrophobic-core residue fraction (`>= 85%` across `{I, L, V, M, F, W, Y, A}`) required
/// to qualify for the `1.50 < H_raw <= 2.00` conservative hydrophobic-core exchange band.
const MIN_3D_HYDROPHOBIC_CORE_FRAC: f32 = 0.85;
/// Minimum clade effective depth (`Neff > 1.5`, non-singleton) required before evolutionary
/// non-gappability or 1D conservation can escalate an internal deletion (`P0-1`, `P0-2`).
const MIN_CLADE_DEL_NEFF: f32 = 1.5;
/// Minimum clade effective depth (`Neff >= 5.0`) required for explicit-reference-parent severe
/// substitution warning admission in the `0.25 < H_smooth <= 1.20` regime (`P0-7`).
const MIN_EXPLICIT_PARENT_SUB_NEFF: f32 = 5.0;
/// Maximum Dirichlet-smoothed entropy (`1.20 bits`) for explicit-parent severe substitution
/// warning admission (`P0-7`).
const MAX_EXPLICIT_PARENT_SUB_ENTROPY_BITS: f32 = 1.20;
/// Maximum observed clade allele frequency (`< 0.01`, matching `RADICAL_BURIED_CORE_MAX_AA_FREQ`)
/// for explicit-parent severe substitution warning admission (`P0-7`).
const MAX_EXPLICIT_PARENT_SUB_AA_FREQ: f32 = 0.01;
/// Severe evolutionary log-odds threshold (`<= -4.0 bits`) for explicit-parent substitution
/// warning admission (`P0-7`).
const MAX_EXPLICIT_PARENT_SUB_DELTA_BITS: f32 = -4.0;
/// Minimum contiguous homopolymer length (`8 aa`) for Wootton & Federhen (1993) low-complexity
/// deletion exemption (`P0-2`).
const MIN_HOMOPOLYMER_TRACT_LEN: usize = 8;
/// Canonical Wootton & Federhen (1993) SEG context window width (`12 aa`) guarding short `3..=7 aa`
/// deletions so genuine buried hydrophobic helix deletions (`LLL`, `LLLA`) are never exempted.
const SEG_LOW_COMPLEXITY_WINDOW_LEN: usize = 12;

/// Single-source-of-truth conservation & low-complexity gate governing `ULTRACONSERVED_VIOLATION`
/// and `CONSERVED_COLUMN_VIOLATION` admission across 1D multi-column deletions, 3D buried-core
/// deletions, and explicit-reference-parent substitutions (`P0-1`, `P0-2`, `P0-7`).
#[derive(Copy, Clone, Debug)]
struct ConservationGate {
    neff: f32,
}

impl ConservationGate {
    #[inline]
    const fn new(neff: f32) -> Self {
        Self { neff }
    }

    #[inline]
    fn has_non_singleton_depth(self) -> bool {
        self.neff.is_finite() && self.neff > MIN_CLADE_DEL_NEFF
    }

    #[inline]
    fn passes_1d_core_del_col(self, col_stat: &ColumnConservationStats) -> bool {
        self.has_non_singleton_depth()
            && col_stat.occupancy >= 0.70
            && passes_smoothed_clade_conservation_gate(col_stat)
    }

    #[inline]
    fn passes_3d_core_del_col(self, col_stat: &ColumnConservationStats) -> bool {
        if !self.has_non_singleton_depth()
            || col_stat.non_gap_count < MIN_VIOLATION_NON_GAP_COUNT
            || !col_stat.occupancy.is_finite()
            || col_stat.occupancy < MIN_3D_BURIED_CORE_DEL_OCCUPANCY
            || !col_stat.shannon_entropy_bits.is_finite()
            || !col_stat.smoothed_entropy_bits.is_finite()
        {
            return false;
        }
        if col_stat.shannon_entropy_bits <= MAX_3D_CORE_DEL_ENTROPY_BITS
            && col_stat.smoothed_entropy_bits <= MAX_3D_CORE_DEL_ENTROPY_BITS
        {
            return true;
        }
        if col_stat.shannon_entropy_bits <= MAX_3D_HYDROPHOBIC_CORE_DEL_ENTROPY_BITS {
            const HYDRO_CORE: [Residue; 8] = [
                Residue::A,
                Residue::F,
                Residue::I,
                Residue::L,
                Residue::M,
                Residue::V,
                Residue::W,
                Residue::Y,
            ];
            let hydro_frac: f32 = HYDRO_CORE
                .iter()
                .map(|r| col_stat.aa_frequencies[r.as_usize()])
                .sum();
            return hydro_frac.is_finite() && hydro_frac >= MIN_3D_HYDROPHOBIC_CORE_FRAC;
        }
        false
    }

    /// Evaluates whether an explicit-reference-parent point substitution in the moderate-entropy
    /// regime (`0.25 < H_smooth <= 1.20`) qualifies for `ConservativeWarning` admission (`P0-7`),
    /// or over the monotone vetted-cofactor pocket domain (`H_smooth <= 2.00`, `p < 0.05`,
    /// `BLOSUM62 <= 0`, `delta_bits <= -4.0`; `INV-COF-ANCHORED-SUPPORT-3`).
    fn passes_explicit_parent_severe_sub_warning(
        self,
        col_stat: &ColumnConservationStats,
        actual: Residue,
        in_cofactor: bool,
    ) -> bool {
        let max_entropy = if in_cofactor {
            MAX_EXPLICIT_COFACTOR_SEVERE_SUB_ENTROPY_BITS
        } else {
            MAX_EXPLICIT_PARENT_SUB_ENTROPY_BITS
        };
        let max_aa_freq = if in_cofactor {
            CLADE_SUPPORTED_POLYMORPHISM_MIN_FREQ
        } else {
            MAX_EXPLICIT_PARENT_SUB_AA_FREQ
        };
        if !self.neff.is_finite()
            || self.neff < MIN_EXPLICIT_PARENT_SUB_NEFF
            || col_stat.non_gap_count < MIN_VIOLATION_NON_GAP_COUNT
            || !col_stat.occupancy.is_finite()
            || col_stat.occupancy < 0.70
            || !col_stat.smoothed_entropy_bits.is_finite()
            || col_stat.smoothed_entropy_bits > max_entropy
            || actual == col_stat.dominant_residue
        {
            return false;
        }
        let actual_idx = actual.as_usize();
        let dom_idx = col_stat.dominant_residue.as_usize();
        if actual_idx >= 20 || dom_idx >= 20 {
            return false;
        }
        if !col_stat.aa_frequencies[actual_idx].is_finite()
            || col_stat.aa_frequencies[actual_idx] >= max_aa_freq
        {
            return false;
        }
        if BLOSUM62_SCORES[actual_idx][dom_idx] > 0 {
            return false;
        }
        let m_eff = (self.neff * col_stat.occupancy).max(1.0);
        let delta_bits = pvault_core::blosum::blosum62_dirichlet_column_delta_e(
            &col_stat.aa_frequencies,
            m_eff,
            col_stat.dominant_residue,
        )[actual_idx];
        delta_bits.is_finite() && delta_bits <= MAX_EXPLICIT_PARENT_SUB_DELTA_BITS
    }

    /// Returns `true` iff the centroid deletion run `run_start..run_end` lies within a
    /// low-complexity homopolymer tract (Wootton & Federhen 1993 SEG-window guarded):
    /// 1. Majority of deleted columns lie inside a contiguous `>= 8 aa` single-residue run, OR
    /// 2. The deleted run itself has `len >= 8` with `>= 75%` single-residue dominance or
    ///    composition Shannon entropy `< 0.5 bits`, OR
    /// 3. The enclosing `>= 12 aa` centroid window (`W = 12` SEG window) has `>= 75%`
    ///    single-residue dominance or composition Shannon entropy `< 0.5 bits`.
    fn is_low_complexity_homopolymer_deletion(
        centroid: &[Residue],
        run_start: usize,
        run_end: usize,
    ) -> bool {
        let len = centroid.len();
        if run_start >= run_end || run_end > len {
            return false;
        }
        let run_len = run_end - run_start;
        // Condition (a): majority of deleted columns sit inside a >= 8 aa contiguous homopolymer run.
        let mut in_homopolymer = 0usize;
        let mut idx = run_start;
        while idx < run_end {
            let aa = centroid[idx];
            let mut left = idx;
            while left > 0 && centroid[left - 1] == aa {
                left -= 1;
            }
            let mut right = idx + 1;
            while right < len && centroid[right] == aa {
                right += 1;
            }
            let overlap_end = right.min(run_end);
            if right - left >= MIN_HOMOPOLYMER_TRACT_LEN {
                in_homopolymer += overlap_end - idx;
            }
            idx = overlap_end;
        }
        if in_homopolymer * 2 > run_len {
            return true;
        }
        // Condition (b): deleted span itself >= 8 aa with >= 75% dominance or H < 0.5 bits.
        if run_len >= MIN_HOMOPOLYMER_TRACT_LEN
            && is_low_complexity_slice(&centroid[run_start..run_end])
        {
            return true;
        }
        // Condition (c): enclosing W = 12 SEG centroid window has >= 75% dominance or H < 0.5 bits.
        if len >= SEG_LOW_COMPLEXITY_WINDOW_LEN {
            let needed = SEG_LOW_COMPLEXITY_WINDOW_LEN.saturating_sub(run_len);
            let pad_left = needed / 2;
            let pad_right = needed - pad_left;
            let mut win_start = run_start.saturating_sub(pad_left);
            let mut win_end = (run_end + pad_right).min(len);
            if win_end - win_start < SEG_LOW_COMPLEXITY_WINDOW_LEN {
                if win_start == 0 {
                    win_end = SEG_LOW_COMPLEXITY_WINDOW_LEN.min(len);
                } else {
                    win_start = win_end.saturating_sub(SEG_LOW_COMPLEXITY_WINDOW_LEN);
                }
            }
            if win_end - win_start >= SEG_LOW_COMPLEXITY_WINDOW_LEN
                && is_low_complexity_slice(&centroid[win_start..win_end])
            {
                return true;
            }
        }
        false
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Low-complexity window lengths <= 16_384 fit losslessly in f32 mantissa"
)]
fn is_low_complexity_slice(slice: &[Residue]) -> bool {
    let n = slice.len();
    if n == 0 {
        return false;
    }
    let mut counts = [0u32; 26];
    let mut max_count = 0u32;
    for &r in slice {
        let idx = r.as_usize().min(25);
        counts[idx] += 1;
        if counts[idx] > max_count {
            max_count = counts[idx];
        }
    }
    if usize::try_from(max_count).unwrap_or(0) * 4 >= n * 3 {
        return true;
    }
    let n_f = n as f32;
    let mut entropy = 0.0f32;
    for &c in &counts {
        if c > 0 {
            let p = (c as f32) / n_f;
            entropy -= p * p.log2();
        }
    }
    entropy < 0.50
}

fn has_candidate_3d_buried_deletion_run(
    centroid: &[Residue],
    c_len: usize,
    prof: &CladeConservationProfile,
    query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
    envelope: &AlignedDomainEnvelope,
) -> bool {
    let gate = ConservationGate::new(prof.neff);
    if !gate.has_non_singleton_depth() {
        return false;
    }
    let Some(span) = envelope.anchored_centroid_span else {
        return false;
    };
    let (first_c, last_c) = (span.start_usize(), span.end_usize() - 1);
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
        if ConservationGate::is_low_complexity_homopolymer_deletion(centroid, run_start, col) {
            continue;
        }
        let non_gapped_count = (run_start..col)
            .filter(|&c| {
                c < c_len
                    && prof
                        .columns
                        .get(c)
                        .is_some_and(|st| gate.passes_3d_core_del_col(st))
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
        &prof.centroid_residues,
        c_len,
        prof,
        query_at_centroid_col,
        envelope,
        None,
    )
}

fn build_multi_col_internal_deletion_mask_with_3d(
    centroid: &[Residue],
    c_len: usize,
    prof: &CladeConservationProfile,
    query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
    envelope: &AlignedDomainEnvelope,
    core_states: Option<&[Centroid3dCoreState]>,
) -> Vec<bool> {
    let mut mask = vec![false; c_len];
    let gate = ConservationGate::new(prof.neff);
    if !gate.has_non_singleton_depth() {
        return mask;
    }
    let Some(span) = envelope.anchored_centroid_span else {
        return mask;
    };
    let (first_c, last_c) = (span.start_usize(), span.end_usize() - 1);
    if last_c <= first_c + 3 {
        return mask;
    }
    // INV-D2-GLOCAL-HMM-AND-CORE-DEL-7 & INV-W3B-BURIED-CORE-DELETION-3: within each unbroken
    // non-low-complexity internal deletion run strictly inside `(first_c + 1)..last_c` with
    // `prof.neff > 1.5`, escalate either:
    // (1) `>= 3` conserved core columns (`ConservationGate::passes_1d_core_del_col`), or
    // (2) when the run has `>= 3` residues and `core_states` is active, either `>= 2` buried
    //     structured non-gapped core columns (`StructuredBuried` passing `passes_3d_core_del_col`
    //     including `H <= 1.50 bits`), OR an entire deleted structured element segment (`>= 3`
    //     non-gapped `Structured*` columns) anchored to at least `1` buried hydrophobic core residue.
    let active_core = core_states.filter(|s| !s.is_empty());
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
        if ConservationGate::is_low_complexity_homopolymer_deletion(centroid, run_start, col) {
            continue;
        }
        let conserved_count = (run_start..col)
            .filter(|&c| {
                prof.columns
                    .get(c)
                    .is_some_and(|st| gate.passes_1d_core_del_col(st))
            })
            .count();
        if conserved_count >= 3 {
            for (c, slot) in mask.iter_mut().enumerate().take(col).skip(run_start) {
                if prof
                    .columns
                    .get(c)
                    .is_some_and(|st| gate.passes_1d_core_del_col(st))
                {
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
                    .is_some_and(|st| gate.passes_3d_core_del_col(st))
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
                            .is_some_and(|st| gate.passes_3d_core_del_col(st))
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

#[expect(
    clippy::cast_precision_loss,
    reason = "Aligned column counts <= 65_535 fit losslessly in f32 mantissa"
)]
fn is_near_identical_aligned_span(aligned_cols: usize, exact_matches: usize) -> (f32, bool) {
    if aligned_cols == 0 {
        return (0.0, false);
    }
    let pct_id = (exact_matches as f32) * 100.0 / (aligned_cols as f32);
    let subs = aligned_cols.saturating_sub(exact_matches);
    let qualifies = aligned_cols >= MIN_NEAR_IDENTICAL_ALIGNED_COLS
        && (pct_id >= MIN_NEAR_IDENTICAL_ALIGNED_PCT_ID
            || (aligned_cols >= MIN_NEAR_IDENTICAL_LOW_SUB_ALIGNED_COLS
                && subs <= MAX_NEAR_IDENTICAL_ALIGNED_SUBS));
    (pct_id, qualifies)
}

fn compute_centroid_aligned_span_stats(
    centroid: &[Residue],
    query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
) -> (f32, bool) {
    let mut aligned = 0usize;
    let mut exact = 0usize;
    for (&c_aa, &slot) in centroid.iter().zip(query_at_centroid_col.iter()) {
        if let Some((_, q_aa)) = slot {
            aligned += 1;
            if q_aa == c_aa {
                exact += 1;
            }
        }
    }
    is_near_identical_aligned_span(aligned, exact)
}

struct ProjectedRefProof {
    aligned_pct_id: f32,
    qualifies_near_identical: bool,
    residues_at_col: Vec<Option<Residue>>,
    aligned_centroid_span: Option<(usize, usize)>,
}

impl ProjectedRefProof {
    fn build(query: &[Residue], reference: &[Residue], centroid: &[Residue], c_len: usize) -> Self {
        if query.is_empty() || reference.is_empty() {
            return Self {
                aligned_pct_id: 0.0,
                qualifies_near_identical: false,
                residues_at_col: Vec::new(),
                aligned_centroid_span: None,
            };
        }
        let q_to_ref = FrameProjection::<Construct, Construct>::build(query, reference);
        let mut aligned_cols = 0usize;
        let mut exact_matches = 0usize;
        for (qi, &q_aa) in query.iter().enumerate() {
            if let Some(r0) = q_to_ref.project_raw_0based(qi)
                && let Some(&r_aa) = reference.get(r0.as_usize())
            {
                aligned_cols += 1;
                if q_aa == r_aa {
                    exact_matches += 1;
                }
            }
        }
        let (aligned_pct_id, qualifies_near_identical) =
            is_near_identical_aligned_span(aligned_cols, exact_matches);
        let (residues_at_col, aligned_centroid_span) =
            if qualifies_near_identical && !centroid.is_empty() && c_len > 0 {
                let cols = project_residues_onto_centroid_cols(reference, centroid, c_len);
                let mut first = None;
                let mut last = None;
                for (idx, &aa) in cols.iter().enumerate() {
                    if aa.is_some() {
                        first.get_or_insert(idx);
                        last = Some(idx);
                    }
                }
                (cols, first.zip(last))
            } else {
                (Vec::new(), None)
            };
        Self {
            aligned_pct_id,
            qualifies_near_identical,
            residues_at_col,
            aligned_centroid_span,
        }
    }

    #[inline]
    fn carries_consensus_at(&self, col: usize, dominant_residue: Residue) -> bool {
        self.qualifies_near_identical
            && self.residues_at_col.get(col).copied().flatten() == Some(dominant_residue)
    }

    /// Matches a query substitution (`Some(q_aa)`) against a 3D crystal template residue at `col`.
    /// Never treats `None == None` as agreement because missing crystal coordinates reflect
    /// unmodeled density or cropped `.p3d` chains rather than biological deletion.
    #[inline]
    fn matches_query_substitution_at(
        &self,
        col: usize,
        query_slot: Option<(QueryCol0, Residue)>,
    ) -> bool {
        self.qualifies_near_identical
            && query_slot.is_some_and(|(_, q_aa)| {
                self.residues_at_col.get(col).copied().flatten() == Some(q_aa)
            })
    }

    /// Matches a query residue/gap against a full-sequence vault member at `col`. A shared gap
    /// (`None == None`) counts ONLY when `col` is strictly interior to the member's aligned
    /// centroid span `(lo + 1)..hi` (proving an actual internal deletion rather than truncation).
    #[inline]
    fn matches_query_member_at(
        &self,
        col: usize,
        query_slot: Option<(QueryCol0, Residue)>,
    ) -> bool {
        if !self.qualifies_near_identical {
            return false;
        }
        let ref_aa = self.residues_at_col.get(col).copied().flatten();
        match query_slot {
            Some((_, q_aa)) => ref_aa == Some(q_aa),
            None => {
                ref_aa.is_none()
                    && self
                        .aligned_centroid_span
                        .is_some_and(|(lo, hi)| col > lo && col < hi)
            }
        }
    }
}

fn project_residues_onto_centroid_cols(
    seq: &[Residue],
    centroid: &[Residue],
    c_len: usize,
) -> Vec<Option<Residue>> {
    let proj = FrameProjection::<Construct, CentroidCol>::build(seq, centroid);
    let mut out = vec![None; c_len];
    for (si, &aa) in seq.iter().enumerate() {
        if let Some(c0) = proj.project_raw_0based(si)
            && let Some(slot) = out.get_mut(c0.as_usize())
        {
            *slot = Some(aa);
        }
    }
    out
}

struct ExplicitParentProjection {
    parent_at_col: Vec<Option<Residue>>,
    envelope_span: Option<(usize, usize)>,
    differs_from_query: bool,
}

impl ExplicitParentProjection {
    fn build(
        parent_res: &[Residue],
        centroid: &[Residue],
        query_at_centroid_col: &[Option<(QueryCol0, Residue)>],
        c_len: usize,
    ) -> Self {
        let parent_at_col = project_residues_onto_centroid_cols(parent_res, centroid, c_len);
        let mut first_c = None;
        let mut last_c = None;
        for (c, &p_aa) in parent_at_col.iter().enumerate() {
            if p_aa.is_some() {
                first_c.get_or_insert(c);
                last_c = Some(c);
            }
        }
        let envelope_span = first_c.zip(last_c);
        let differs_from_query = envelope_span.is_some_and(|(lo, hi)| {
            (lo..=hi).any(|c| {
                let q_aa = query_at_centroid_col.get(c).and_then(|s| s.map(|(_, r)| r));
                q_aa != parent_at_col[c]
            })
        });
        Self {
            parent_at_col,
            envelope_span,
            differs_from_query,
        }
    }

    #[inline]
    fn col_in_envelope(&self, c: usize) -> bool {
        self.envelope_span
            .is_some_and(|(lo, hi)| c >= lo && c <= hi)
    }

    #[inline]
    fn is_col_exempt(&self, c: usize, query_slot: Option<(QueryCol0, Residue)>) -> bool {
        self.col_in_envelope(c)
            && query_slot.map(|(_, aa)| aa) == self.parent_at_col.get(c).copied().flatten()
    }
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
    let (aligned_pct_id, centroid_qualifies_near_identical) =
        compute_centroid_aligned_span_stats(spec.centroid, query_at_centroid_col);
    let best_member_proof = spec
        .best_parent_member_residues
        .map(|m| ProjectedRefProof::build(spec.query, m, spec.centroid, c_len));
    let ref_3d_proof = spec
        .reference_3d_residues
        .map(|r| ProjectedRefProof::build(spec.query, r, spec.centroid, c_len));
    let explicit_parent_proj = spec
        .explicit_parent_residues
        .map(|p| ExplicitParentProjection::build(p, spec.centroid, query_at_centroid_col, c_len));
    let best_member_pct_id = best_member_proof.as_ref().map(|p| p.aligned_pct_id);
    let base_unanchored_confidence = UnanchoredCladeConfidence::classify(
        aligned_pct_id,
        best_member_pct_id,
        spec.is_exact_vault_member,
        prof.neff,
    );
    let mut centroid_functional_mask = vec![false; spec.centroid.len()];
    mark_catalytic_and_cofactor_conserved_residues(spec.centroid, &mut centroid_functional_mask);
    let gate = ConservationGate::new(prof.neff);
    let allow_3d_core = !spec.is_exact_vault_member
        || spec.has_explicit_reference_parent
        || explicit_parent_proj
            .as_ref()
            .is_some_and(|p| p.differs_from_query);
    let lazy_buried_core = (allow_3d_core
        && has_candidate_3d_buried_deletion_run(
            spec.centroid,
            c_len,
            prof,
            query_at_centroid_col,
            envelope,
        ))
    .then(buried_core_provider);
    let internal_del_mask = build_multi_col_internal_deletion_mask_with_3d(
        spec.centroid,
        c_len,
        prof,
        query_at_centroid_col,
        envelope,
        lazy_buried_core.as_deref(),
    );
    let mut has_unanchored_impossible_site = false;
    let col_ctx = ColumnViolationEvalCtx {
        c_len,
        prof,
        gate,
        base_unanchored_confidence,
        centroid_qualifies_near_identical,
        best_member_proof: best_member_proof.as_ref(),
        ref_3d_proof: ref_3d_proof.as_ref(),
        explicit_parent_proj: explicit_parent_proj.as_ref(),
        query_at_centroid_col,
        envelope,
        centroid_functional_mask: &centroid_functional_mask,
        internal_del_mask: &internal_del_mask,
        spec,
    };
    for col_stat in &prof.columns {
        if let Some(viol) = evaluate_single_clade_column_violation(
            col_stat,
            &col_ctx,
            &mut has_unanchored_impossible_site,
        ) {
            violations.push(viol);
        }
    }

    append_extra_cofactor_contact_violations(
        &col_ctx,
        &mut violations,
        &mut has_unanchored_impossible_site,
    );

    sort_viewport_violations_by_priority(&mut violations, spec.contact_positions);
    (violations, has_unanchored_impossible_site)
}

struct ColumnViolationEvalCtx<'a> {
    c_len: usize,
    prof: &'a CladeConservationProfile,
    gate: ConservationGate,
    base_unanchored_confidence: UnanchoredCladeConfidence,
    centroid_qualifies_near_identical: bool,
    best_member_proof: Option<&'a ProjectedRefProof>,
    ref_3d_proof: Option<&'a ProjectedRefProof>,
    explicit_parent_proj: Option<&'a ExplicitParentProjection>,
    query_at_centroid_col: &'a [Option<(QueryCol0, Residue)>],
    envelope: &'a AlignedDomainEnvelope,
    centroid_functional_mask: &'a [bool],
    internal_del_mask: &'a [bool],
    spec: &'a ConstructViolationEvalSpec<'a>,
}

impl ColumnViolationEvalCtx<'_> {
    #[inline]
    fn col_anchor_state(&self, c: usize) -> (bool, bool, bool) {
        if let Some(parent_proj) = self.explicit_parent_proj {
            if parent_proj.col_in_envelope(c) {
                let exempt = parent_proj.is_col_exempt(c, self.query_at_centroid_col[c]);
                let col_is_exact =
                    self.spec.is_exact_vault_member && !parent_proj.differs_from_query;
                return (true, col_is_exact, exempt);
            }
            return (
                self.spec.has_explicit_reference_parent,
                self.spec.is_exact_vault_member,
                false,
            );
        }
        (
            self.spec.has_explicit_reference_parent,
            self.spec.is_exact_vault_member,
            false,
        )
    }

    #[inline]
    fn unanchored_confidence_for_col(
        &self,
        c: usize,
        dominant_residue: Residue,
        col_is_exact_vault_member: bool,
    ) -> UnanchoredCladeConfidence {
        if !col_is_exact_vault_member {
            let query_slot = self.query_at_centroid_col.get(c).copied().flatten();
            // If a qualifying (`>= 92%` ID / `<= 5` subs) vault member or 3D crystal reference
            // already carries the query's own residue (or a strictly interior member deletion) at
            // column `c`, NEVER escalate to `NearIdenticalMutant` (`INV-PR3-UNANCHORED-ACTIVE-SITE-4`).
            let natural_ref_agrees_with_query = self
                .best_member_proof
                .is_some_and(|p| p.matches_query_member_at(c, query_slot))
                || self
                    .ref_3d_proof
                    .is_some_and(|p| p.matches_query_substitution_at(c, query_slot));
            if !natural_ref_agrees_with_query {
                let centroid_ok = self.centroid_qualifies_near_identical
                    && self.spec.centroid.get(c) == Some(&dominant_residue);
                let member_ok = self
                    .best_member_proof
                    .is_some_and(|p| p.carries_consensus_at(c, dominant_residue));
                let p3d_ok = self
                    .ref_3d_proof
                    .is_some_and(|p| p.carries_consensus_at(c, dominant_residue));
                if centroid_ok || member_ok || p3d_ok {
                    return UnanchoredCladeConfidence::NearIdenticalMutant;
                }
            }
        }
        self.base_unanchored_confidence
    }
    #[inline]
    fn col_is_functional(&self, c: usize, in_cofactor: bool) -> bool {
        in_cofactor
            || self
                .centroid_functional_mask
                .get(c)
                .copied()
                .unwrap_or(false)
    }

    #[inline]
    fn col_has_explicit_parent_severe_sub(
        &self,
        c: usize,
        col_stat: &ColumnConservationStats,
        col_has_explicit_parent: bool,
        in_cofactor: bool,
    ) -> bool {
        col_has_explicit_parent
            && self
                .envelope
                .anchored_col_mask
                .get(c)
                .copied()
                .unwrap_or(false)
            && self.query_at_centroid_col[c].is_some_and(|(_, actual)| {
                self.gate
                    .passes_explicit_parent_severe_sub_warning(col_stat, actual, in_cofactor)
            })
    }

    #[inline]
    fn col_has_local_coherence(&self, c: usize) -> bool {
        self.query_at_centroid_col[c].is_none()
            || has_local_register_coherence(
                c,
                self.c_len,
                self.spec.centroid,
                self.prof,
                self.query_at_centroid_col,
            )
    }
}

fn evaluate_single_clade_column_violation(
    col_stat: &ColumnConservationStats,
    ctx: &ColumnViolationEvalCtx<'_>,
    has_unanchored_impossible_site: &mut bool,
) -> Option<ConstructViolation> {
    let c = col_stat.col_idx.as_usize();
    if c >= ctx.c_len {
        return None;
    }
    let (col_has_explicit_parent, col_is_exact_vault_member, exempt_by_parent) =
        ctx.col_anchor_state(c);
    if exempt_by_parent || !ctx.col_has_local_coherence(c) {
        return None;
    }
    let in_cofactor = ctx.spec.contact_positions.contains(&col_stat.col_idx);
    let is_functional_site = ctx.col_is_functional(c, in_cofactor);
    let passes_func_floor = passes_functional_site_conservation_floor(col_stat);
    let conserved_functional_site = is_functional_site && passes_func_floor;
    let conserved_cofactor = in_cofactor && passes_func_floor;
    let col_impossible = is_anchored_impossible_site(
        c,
        col_stat,
        ctx.prof.neff,
        ctx.query_at_centroid_col,
        ctx.envelope,
    );
    let effective_explicit_parent = col_has_explicit_parent && !col_is_exact_vault_member;
    let explicit_parent_severe_sub =
        ctx.col_has_explicit_parent_severe_sub(c, col_stat, effective_explicit_parent, in_cofactor);
    let col_unanchored_confidence =
        ctx.unanchored_confidence_for_col(c, col_stat.dominant_residue, col_is_exact_vault_member);
    if !effective_explicit_parent
        && is_unanchored_impossible_column_signal(
            col_impossible,
            col_unanchored_confidence,
            ctx.prof.neff,
            conserved_functional_site,
            ctx.query_at_centroid_col[c],
            col_stat.dominant_residue,
        )
    {
        *has_unanchored_impossible_site = true;
    }
    if !passes_smoothed_clade_conservation_gate(col_stat)
        && !conserved_cofactor
        && !col_impossible
        && !explicit_parent_severe_sub
        && !ctx.internal_del_mask[c]
    {
        return None;
    }
    let defect = classify_column_defect(
        c,
        ctx.c_len,
        col_stat.dominant_residue,
        ctx.query_at_centroid_col,
        ctx.envelope,
        ctx.spec.query,
        col_is_exact_vault_member,
    )?;
    let severity_tier = classify_violation_severity(
        defect,
        col_stat.dominant_residue,
        col_stat,
        ViolationSeverityContext {
            neff: ctx.prof.neff,
            anchor_mode: ReferenceAnchorMode::from_flags(
                effective_explicit_parent,
                col_impossible,
                col_unanchored_confidence,
            ),
            is_functional_site,
            is_exact_vault_member: col_is_exact_vault_member,
            in_multi_col_internal_deletion: ctx.internal_del_mask[c],
        },
    )?;
    Some(ConstructViolation {
        centroid_col: col_stat.col_idx,
        conserved_residue: col_stat.dominant_residue,
        defect,
        shannon_entropy_bits: col_stat.smoothed_entropy_bits,
        clade_occupancy: col_stat.occupancy,
        severity_tier,
    })
}

#[inline]
fn is_unanchored_impossible_column_signal(
    col_impossible: bool,
    confidence: UnanchoredCladeConfidence,
    neff: f32,
    conserved_functional_site: bool,
    query_slot: Option<(QueryCol0, Residue)>,
    dominant_residue: Residue,
) -> bool {
    col_impossible
        && confidence.is_high_confidence_for_neff(neff)
        && (conserved_functional_site
            || query_slot.is_none_or(|(_, actual)| {
                BLOSUM62_SCORES[actual.as_usize()][dominant_residue.as_usize()] <= 0
            }))
}

fn sort_viewport_violations_by_priority(
    violations: &mut [ConstructViolation],
    contact_positions: &[CentroidCol0],
) {
    violations.sort_by(|a, b| {
        let a_cof = contact_positions.contains(&a.centroid_col);
        let b_cof = contact_positions.contains(&b.centroid_col);
        pvault_core::epistasis::cmp_violation_priority_key(
            (a.severity_tier, a.shannon_entropy_bits, a_cof),
            (b.severity_tier, b.shannon_entropy_bits, b_cof),
        )
        .then_with(|| a.centroid_col.cmp(&b.centroid_col))
    });
}

fn append_extra_cofactor_contact_violations(
    ctx: &ColumnViolationEvalCtx<'_>,
    violations: &mut Vec<ConstructViolation>,
    has_unanchored_impossible_site: &mut bool,
) {
    let spec = ctx.spec;
    let prof = ctx.prof;
    let c_len = ctx.c_len;
    for &col0 in spec.contact_positions {
        let c = col0.as_usize();
        if c >= c_len || violations.iter().any(|v| v.centroid_col == col0) {
            continue;
        }
        let (col_has_explicit_parent, col_is_exact_vault_member, exempt_by_parent) =
            ctx.col_anchor_state(c);
        if exempt_by_parent {
            continue;
        }
        if ctx.query_at_centroid_col[c].is_some()
            && !has_local_register_coherence(
                c,
                c_len,
                spec.centroid,
                prof,
                ctx.query_at_centroid_col,
            )
        {
            continue;
        }
        let Some(col_stat) = prof.columns.get(c) else {
            continue;
        };
        if !passes_functional_site_conservation_floor(col_stat) {
            continue;
        }
        let col_impossible = is_anchored_impossible_site(
            c,
            col_stat,
            prof.neff,
            ctx.query_at_centroid_col,
            ctx.envelope,
        );
        let col_unanchored_confidence = ctx.unanchored_confidence_for_col(
            c,
            col_stat.dominant_residue,
            col_is_exact_vault_member,
        );
        let effective_explicit_parent = col_has_explicit_parent && !col_is_exact_vault_member;
        if col_impossible
            && !effective_explicit_parent
            && col_unanchored_confidence.is_high_confidence_for_neff(prof.neff)
        {
            *has_unanchored_impossible_site = true;
        }
        if let Some(defect) = classify_column_defect(
            c,
            c_len,
            col_stat.dominant_residue,
            ctx.query_at_centroid_col,
            ctx.envelope,
            spec.query,
            col_is_exact_vault_member,
        ) && let Some(severity_tier) = classify_violation_severity(
            defect,
            col_stat.dominant_residue,
            col_stat,
            ViolationSeverityContext {
                neff: prof.neff,
                anchor_mode: ReferenceAnchorMode::from_flags(
                    effective_explicit_parent,
                    col_impossible,
                    col_unanchored_confidence,
                ),
                is_functional_site: true,
                is_exact_vault_member: col_is_exact_vault_member,
                in_multi_col_internal_deletion: ctx.internal_del_mask[c],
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
                anchor_mode: ReferenceAnchorMode::from_flags(
                    true,
                    false,
                    UnanchoredCladeConfidence::HighConfidence,
                ),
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
    fn unanchored_impossible_site_caps_at_warning_and_never_emits_error() {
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
                    confidence: UnanchoredCladeConfidence::HighConfidence,
                },
                is_functional_site: false,
                is_exact_vault_member: false,
                in_multi_col_internal_deletion: false,
            },
        );
        assert_eq!(non_func, Some(ViolationSeverityTier::ConservativeWarning));

        // INV-COF-SSOT-UNANCHORED-2: even at functional sites on a high-confidence unanchored
        // clade, unanchored queries cap at ConservativeWarning and never emit UltraconservedError.
        let func = classify_violation_severity(
            defect,
            Residue::W,
            &col_stat,
            ViolationSeverityContext {
                neff: 100.0,
                anchor_mode: ReferenceAnchorMode::AutoMatchedClade {
                    impossible_site: true,
                    confidence: UnanchoredCladeConfidence::HighConfidence,
                },
                is_functional_site: true,
                is_exact_vault_member: false,
                in_multi_col_internal_deletion: false,
            },
        );
        assert_eq!(func, Some(ViolationSeverityTier::ConservativeWarning));

        // Low-confidence / remote / de novo unanchored clade caps strictly at CladeDivergenceInfo.
        let remote = classify_violation_severity(
            defect,
            Residue::W,
            &col_stat,
            ViolationSeverityContext {
                neff: 4.0,
                anchor_mode: ReferenceAnchorMode::AutoMatchedClade {
                    impossible_site: true,
                    confidence: UnanchoredCladeConfidence::LowConfidenceOrRemote,
                },
                is_functional_site: true,
                is_exact_vault_member: false,
                in_multi_col_internal_deletion: false,
            },
        );
        assert_eq!(remote, Some(ViolationSeverityTier::CladeDivergenceInfo));
    }

    #[test]
    fn test_wave_d2_interleaved_internal_deletion_run_escalates_conserved_core_columns() {
        // 20-column globular centroid; unbroken internal deletion across columns 5..=12 where 3
        // conserved columns (5, 7, 10) are interleaved with non-conserved columns inside one run.
        let centroid_seq: Vec<Residue> = b"MKTAYIAKQRQISFVKSHFS"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let mut cols = Vec::with_capacity(20);
        let mut counts_variable = [0u32; Residue::COUNT];
        for slot in counts_variable.iter_mut().take(20) {
            *slot = 5;
        }
        for (c_usize, &dom) in centroid_seq.iter().enumerate() {
            let c = u16::try_from(c_usize).expect("c");
            let col0 = CentroidCol0::new(c).expect("col0");
            let is_cons = matches!(c, 5 | 7 | 10);
            let mut counts_conserved = [0u32; Residue::COUNT];
            counts_conserved[dom.as_usize()] = 100;
            let cnt = if is_cons {
                &counts_conserved
            } else {
                &counts_variable
            };
            cols.push(ColumnConservationStats::from_counts(col0, cnt, 100, dom));
        }
        let prof = CladeConservationProfile {
            cluster_id: ClusterId::new(1).expect("cid"),
            total_cluster_seqs: 100,
            matched_seq_count: 100,
            neff: 80.0,
            neff_per_sqrt_len: 80.0 / 20.0_f32.sqrt(),
            foldability_tier: crate::reader::FoldabilityTier::AlphaFold3Ready,
            centroid_residues: centroid_seq.clone(),
            columns: cols,
        };
        let mut query_at_col: Vec<Option<(QueryCol0, Residue)>> = centroid_seq
            .iter()
            .enumerate()
            .map(|(c, &r)| Some((QueryCol0::try_from_usize(c).expect("q"), r)))
            .collect();
        for slot in &mut query_at_col[5..=12] {
            *slot = None;
        }
        let envelope = AlignedDomainEnvelope {
            anchored_col_mask: (0..20).map(|c| !(5..=12).contains(&c)).collect(),
            anchored_centroid_span: CentroidColSpan0::from_raw(0, 20),
            anchored_query_span: QueryColSpan0::from_raw(0, 20),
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
            | ReferenceAnchorMode::AutoMatchedClade {
                impossible_site, ..
            } => impossible_site,
        };
        for conf in [
            UnanchoredCladeConfidence::HighConfidence,
            UnanchoredCladeConfidence::LowConfidenceOrRemote,
        ] {
            let auto_ctx = ViolationSeverityContext {
                anchor_mode: ReferenceAnchorMode::from_flags(false, impossible, conf),
                ..base_ctx
            };
            let explicit_ctx = ViolationSeverityContext {
                anchor_mode: ReferenceAnchorMode::from_flags(true, impossible, conf),
                ..base_ctx
            };
            let auto_tier = classify_violation_severity(defect, dom, stat, auto_ctx);
            let explicit_tier = classify_violation_severity(defect, dom, stat, explicit_ctx);
            assert_ne!(
                auto_tier,
                Some(ViolationSeverityTier::UltraconservedError),
                "AutoMatchedClade must NEVER emit UltraconservedError"
            );
            match (explicit_tier, auto_tier) {
                (Some(e), Some(a)) => assert!(
                    e <= a,
                    "ExplicitParent ({e:?}) must be at least as strict as AutoMatchedClade ({a:?}) for {conf:?}"
                ),
                (Some(_) | None, None) => {}
                (None, Some(a)) => {
                    panic!(
                        "ExplicitParent must never drop AutoMatchedClade violation ({a:?}) for {conf:?}"
                    )
                }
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
            anchor_mode: ReferenceAnchorMode::from_flags(
                false,
                true,
                UnanchoredCladeConfidence::HighConfidence,
            ),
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
        assert!(!passes_functional_site_conservation_floor(&stat_noisy));
        let mut centroid = vec![Residue::A; 16];
        centroid[7] = Residue::V;
        let mut query = centroid.clone();
        query[7] = Residue::M;
        let mut cnt_a = [0u32; Residue::COUNT];
        cnt_a[Residue::A.as_usize()] = 100;
        let cols = (0..16u16)
            .map(|i| {
                let c = CentroidCol0::new(i).expect("c");
                if i == 7 {
                    stat_noisy.clone()
                } else {
                    ColumnConservationStats::from_counts(c, &cnt_a, 100, Residue::A)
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
                explicit_parent_residues: None,
                best_parent_member_residues: None,
                reference_3d_residues: None,
            },
        );
        assert!(!has_unanchored_impossible_site);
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
            anchor_mode: ReferenceAnchorMode::from_flags(
                false,
                true,
                UnanchoredCladeConfidence::HighConfidence,
            ),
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
                anchor_mode: ReferenceAnchorMode::from_flags(
                    false,
                    false,
                    UnanchoredCladeConfidence::HighConfidence,
                ),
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
                explicit_parent_residues: None,
                best_parent_member_residues: None,
                reference_3d_residues: None,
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
                explicit_parent_residues: None,
                best_parent_member_residues: None,
                reference_3d_residues: None,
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
            explicit_parent_residues: None,
            best_parent_member_residues: None,
            reference_3d_residues: None,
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
                && v.severity_tier == ViolationSeverityTier::ConservativeWarning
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
        // structured residues in a 4-aa deletion run must escalate cleanly (Warning when unanchored,
        // Error when explicitly anchored).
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
                .all(|v| v.severity_tier == ViolationSeverityTier::ConservativeWarning)
        );
        let eval_del4_exp = evaluate_construct_domain_violations_with_3d_core(
            &ConstructViolationEvalSpec {
                query: &q_del4,
                has_explicit_reference_parent: true,
                ..spec_auto
            },
            || amphipathic_states.clone(),
        )
        .expect("eval del4 exp");
        assert_eq!(eval_del4_exp.violations.len(), 1);
        assert!(
            eval_del4_exp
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
            explicit_parent_residues: None,
            best_parent_member_residues: None,
            reference_3d_residues: None,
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
            explicit_parent_residues: None,
            best_parent_member_residues: None,
            reference_3d_residues: None,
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
            anchor_mode: ReferenceAnchorMode::from_flags(
                true,
                true,
                UnanchoredCladeConfidence::HighConfidence,
            ),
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
            anchor_mode: ReferenceAnchorMode::from_flags(
                true,
                false,
                UnanchoredCladeConfidence::HighConfidence,
            ),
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
                    anchor_mode: ReferenceAnchorMode::from_flags(
                        true,
                        false,
                        UnanchoredCladeConfidence::LowConfidenceOrRemote,
                    ),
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
                explicit_parent_residues: None,
                best_parent_member_residues: None,
                reference_3d_residues: None,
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
                explicit_parent_residues: None,
                best_parent_member_residues: None,
                reference_3d_residues: None,
            },
        );
        assert!(
            viols_tiny.is_empty(),
            "2-seq shallow cluster cofactor contact must emit 0 violations (never bypass ShallowClade): {viols_tiny:?}"
        );
    }

    fn build_pass1_test_profile(
        centroid: &[Residue],
        neff: f32,
        col_counts: &[[u32; Residue::COUNT]],
    ) -> CladeConservationProfile {
        let columns: Vec<ColumnConservationStats> = centroid
            .iter()
            .enumerate()
            .map(|(c, &dom)| {
                let col0 = CentroidCol0::try_from_usize(c).expect("col0");
                let total: u32 = col_counts[c].iter().sum();
                ColumnConservationStats::from_counts(col0, &col_counts[c], total, dom)
            })
            .collect();
        CladeConservationProfile {
            cluster_id: ClusterId::new(1).expect("cid"),
            total_cluster_seqs: 100,
            matched_seq_count: 100,
            neff,
            neff_per_sqrt_len: neff / (centroid.len() as f32).sqrt(),
            foldability_tier: crate::reader::FoldabilityTier::from_neff(neff),
            centroid_residues: centroid.to_vec(),
            columns,
        }
    }

    #[test]
    fn pass1_conservation_gate_neff_and_seg_window_homopolymer_guards() {
        let globular_24: Vec<Residue> = b"ACDEFGHIKVIKLLLDGFMNPQRS"
            .iter()
            .map(|&b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let mut conserved_counts = vec![[0u32; Residue::COUNT]; globular_24.len()];
        for (c, &r) in globular_24.iter().enumerate() {
            conserved_counts[c][r.as_usize()] = 100;
        }
        let mut q_del_lll: Vec<Option<(QueryCol0, Residue)>> =
            Vec::with_capacity(globular_24.len());
        let mut q_idx = 0usize;
        for (c, &r) in globular_24.iter().enumerate() {
            if (12..15).contains(&c) {
                q_del_lll.push(None);
            } else {
                q_del_lll.push(Some((QueryCol0::try_from_usize(q_idx).expect("q"), r)));
                q_idx += 1;
            }
        }
        let env_lll = AlignedDomainEnvelope::compute(&globular_24, &q_del_lll);
        let prof_shallow = build_pass1_test_profile(&globular_24, 1.0, &conserved_counts);
        let mask_shallow = build_multi_col_internal_deletion_mask_with_3d(
            &globular_24,
            globular_24.len(),
            &prof_shallow,
            &q_del_lll,
            &env_lll,
            None,
        );
        assert!(mask_shallow.iter().all(|&b| !b));

        let prof_deep = build_pass1_test_profile(&globular_24, 25.0, &conserved_counts);
        let mask_lll_deep = build_multi_col_internal_deletion_mask_with_3d(
            &globular_24,
            globular_24.len(),
            &prof_deep,
            &q_del_lll,
            &env_lll,
            None,
        );
        assert!(mask_lll_deep[12] && mask_lll_deep[13] && mask_lll_deep[14]);

        let poly_q_44 = vec![Residue::Q; 44];
        let mut poly_q_counts = vec![[0u32; Residue::COUNT]; 44];
        for slot in &mut poly_q_counts {
            slot[Residue::Q.as_usize()] = 100;
        }
        let mut q_del_polyq: Vec<Option<(QueryCol0, Residue)>> = Vec::with_capacity(44);
        let mut pq_i = 0usize;
        for c in 0..44 {
            if (20..23).contains(&c) {
                q_del_polyq.push(None);
            } else {
                q_del_polyq.push(Some((
                    QueryCol0::try_from_usize(pq_i).expect("q"),
                    Residue::Q,
                )));
                pq_i += 1;
            }
        }
        let env_polyq = AlignedDomainEnvelope::compute(&poly_q_44, &q_del_polyq);
        let prof_polyq = build_pass1_test_profile(&poly_q_44, 25.0, &poly_q_counts);
        let mask_polyq = build_multi_col_internal_deletion_mask_with_3d(
            &poly_q_44,
            44,
            &prof_polyq,
            &q_del_polyq,
            &env_polyq,
            None,
        );
        assert!(mask_polyq.iter().all(|&b| !b));
    }

    #[test]
    fn pass1_conservation_gate_3d_buried_core_hypervariable_entropy_ceiling() {
        let globular_24: Vec<Residue> = b"ACDEFGHIKVIKLLLDGFMNPQRS"
            .iter()
            .map(|&b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let mut hypervar_counts = vec![[0u32; Residue::COUNT]; globular_24.len()];
        for (c, &r) in globular_24.iter().enumerate() {
            hypervar_counts[c][r.as_usize()] = 100;
        }
        for slot in hypervar_counts.iter_mut().take(15).skip(12) {
            *slot = [0u32; Residue::COUNT];
            for r in [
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
            ] {
                slot[r.as_usize()] = 10;
            }
        }
        let mut q_del_lll: Vec<Option<(QueryCol0, Residue)>> =
            Vec::with_capacity(globular_24.len());
        let mut q_idx = 0usize;
        for (c, &r) in globular_24.iter().enumerate() {
            if (12..15).contains(&c) {
                q_del_lll.push(None);
            } else {
                q_del_lll.push(Some((QueryCol0::try_from_usize(q_idx).expect("q"), r)));
                q_idx += 1;
            }
        }
        let env_lll = AlignedDomainEnvelope::compute(&globular_24, &q_del_lll);
        let prof_hypervar = build_pass1_test_profile(&globular_24, 25.0, &hypervar_counts);
        assert!(prof_hypervar.columns[12].shannon_entropy_bits > 3.0);
        let buried_states = vec![Centroid3dCoreState::StructuredBuried; globular_24.len()];
        let mask_3d_hypervar = build_multi_col_internal_deletion_mask_with_3d(
            &globular_24,
            globular_24.len(),
            &prof_hypervar,
            &q_del_lll,
            &env_lll,
            Some(&buried_states),
        );
        assert!(mask_3d_hypervar.iter().all(|&b| !b));
    }

    #[test]
    fn rw2_kras_s17_and_gs_50_50_tie_clade_support_abstain_and_monotonicity() {
        let col16 = CentroidCol0::new(16).expect("col16");
        let qpos16 = QueryCol0::new(16).expect("qpos16");

        // 1. KRAS Ser17-like: 51% T, 49% S (H = 1.00 bits, BLOSUM62(S,T) = +1 > 0, p(S) = 0.49 >= 0.05)
        let mut counts_st = [0u32; Residue::COUNT];
        counts_st[Residue::T.as_usize()] = 51;
        counts_st[Residue::S.as_usize()] = 49;
        let stat_st = ColumnConservationStats::from_counts(col16, &counts_st, 100, Residue::T);
        let sub_s = ConstructDefect::Substituted {
            actual: Residue::S,
            query_pos: qpos16,
        };
        let base_ctx = ViolationSeverityContext {
            neff: 80.0,
            anchor_mode: ReferenceAnchorMode::ExplicitParent {
                impossible_site: false,
            },
            is_functional_site: true,
            is_exact_vault_member: false,
            in_multi_col_internal_deletion: false,
        };
        assert_eq!(
            classify_violation_severity(sub_s, Residue::T, &stat_st, base_ctx),
            None,
            "KRAS Ser17 S<->T polymorphism must abstain under ExplicitParent"
        );
        assert_explicit_not_weaker(sub_s, Residue::T, &stat_st, base_ctx);

        // 2. 50/50 G/S tie (BLOSUM62(G,S) = 0 <= 0): permutation-invariant abstention for BOTH alleles
        //    across BOTH anchor modes!
        let mut counts_gs = [0u32; Residue::COUNT];
        counts_gs[Residue::G.as_usize()] = 50;
        counts_gs[Residue::S.as_usize()] = 50;
        let stat_g_dom = ColumnConservationStats::from_counts(col16, &counts_gs, 100, Residue::G);
        let stat_s_dom = ColumnConservationStats::from_counts(col16, &counts_gs, 100, Residue::S);
        let sub_g = ConstructDefect::Substituted {
            actual: Residue::G,
            query_pos: qpos16,
        };
        assert_eq!(
            classify_violation_severity(sub_s, Residue::G, &stat_g_dom, base_ctx),
            None
        );
        assert_eq!(
            classify_violation_severity(sub_g, Residue::S, &stat_s_dom, base_ctx),
            None
        );
        assert_explicit_not_weaker(sub_s, Residue::G, &stat_g_dom, base_ctx);
        assert_explicit_not_weaker(sub_g, Residue::S, &stat_s_dom, base_ctx);
    }

    #[test]
    fn rw2_moderate_entropy_rare_conservative_entropy_and_identity_monotonicity() {
        let col5 = CentroidCol0::new(5).expect("col5");
        let qpos5 = QueryCol0::new(5).expect("qpos5");

        // 1. Moderate entropy (H_smooth ~ 0.85, occ = 0.90) rare conservative (aa_freq = 0.02 < 0.05,
        //    BLOSUM62(S,T) = +1 > 0, !is_exact_vault_member): universal anchor monotonicity!
        let mut counts_mod = [0u32; Residue::COUNT];
        counts_mod[Residue::T.as_usize()] = 75;
        counts_mod[Residue::A.as_usize()] = 13;
        counts_mod[Residue::S.as_usize()] = 2;
        let stat_mod = ColumnConservationStats::from_counts(col5, &counts_mod, 100, Residue::T);
        assert!(stat_mod.shannon_entropy_bits > 0.58 && stat_mod.shannon_entropy_bits <= 1.20);
        let sub_s = ConstructDefect::Substituted {
            actual: Residue::S,
            query_pos: qpos5,
        };
        assert_explicit_not_weaker(
            sub_s,
            Residue::T,
            &stat_mod,
            ViolationSeverityContext {
                neff: 25.0,
                anchor_mode: ReferenceAnchorMode::ExplicitParent {
                    impossible_site: false,
                },
                is_functional_site: true,
                is_exact_vault_member: false,
                in_multi_col_internal_deletion: false,
            },
        );

        // 2. Entropy monotonicity across H_smooth in {0.50, 1.15, 1.25, 1.80} with occ = 0.80,
        //    aa_freq(D) = 0.03: severity must be non-increasing as entropy rises.
        let profiles: &[(u32, u32, u32, u32)] = &[
            (74, 3, 0, 3),   // low H (~0.45)
            (58, 19, 0, 3),  // mid-low H (~1.05)
            (52, 20, 5, 3),  // mid-high H (~1.30)
            (38, 22, 17, 3), // high H (~1.75)
        ];
        let mut prev_rank: Option<u8> = None;
        let sub_d = ConstructDefect::Substituted {
            actual: Residue::D,
            query_pos: qpos5,
        };
        for &(c_g, c_a, c_v, c_d) in profiles {
            let mut cnt = [0u32; Residue::COUNT];
            cnt[Residue::G.as_usize()] = c_g;
            cnt[Residue::A.as_usize()] = c_a;
            cnt[Residue::V.as_usize()] = c_v;
            cnt[Residue::D.as_usize()] = c_d;
            let st = ColumnConservationStats::from_counts(col5, &cnt, 100, Residue::G);
            let tier = classify_violation_severity(
                sub_d,
                Residue::G,
                &st,
                ViolationSeverityContext {
                    neff: 80.0,
                    anchor_mode: ReferenceAnchorMode::ExplicitParent {
                        impossible_site: false,
                    },
                    is_functional_site: true,
                    is_exact_vault_member: false,
                    in_multi_col_internal_deletion: false,
                },
            );
            let rank = match tier {
                Some(ViolationSeverityTier::UltraconservedError) => 3,
                Some(ViolationSeverityTier::ConservativeWarning) => 2,
                Some(ViolationSeverityTier::CladeDivergenceInfo) => 1,
                None => 0,
            };
            if let Some(prev) = prev_rank {
                assert!(
                    rank <= prev,
                    "Severity must be non-increasing with entropy: prev={prev} cur={rank} at H={}",
                    st.shannon_entropy_bits
                );
            }
            prev_rank = Some(rank);
        }

        // 3. UnanchoredCladeConfidence identity monotonicity: ExactMember (100%) and
        //    HighIdentityMember (>= 90%) with < 50% centroid id both yield HighConfidence.
        assert_eq!(
            UnanchoredCladeConfidence::classify(38.0, None, true, 25.0),
            UnanchoredCladeConfidence::HighConfidence
        );
        assert_eq!(
            UnanchoredCladeConfidence::classify(38.0, Some(94.0), false, 25.0),
            UnanchoredCladeConfidence::HighConfidence
        );
        assert_eq!(
            UnanchoredCladeConfidence::classify(38.0, None, false, 25.0),
            UnanchoredCladeConfidence::LowConfidenceOrRemote
        );
        assert_eq!(
            UnanchoredCladeConfidence::classify(95.0, None, true, 4.0),
            UnanchoredCladeConfidence::LowConfidenceOrRemote
        );
    }

    #[test]
    fn rw2_kras_g12d_severe_pocket_sub_and_catalytic_d14e_error() {
        let mut centroid = vec![Residue::A; 16];
        centroid[5] = Residue::G;
        centroid[7] = Residue::D;
        let col5 = CentroidCol0::new(5).expect("col5");
        let col7 = CentroidCol0::new(7).expect("col7");

        // Col 5 (KRAS G12-like pocket): 65% G, 35% S (H ~ 0.93 bits), D absent (p(D) = 0, BLOSUM62(D,G) = -1)
        let mut counts_g12 = [0u32; Residue::COUNT];
        counts_g12[Residue::G.as_usize()] = 130;
        counts_g12[Residue::S.as_usize()] = 70;
        // Col 7 (strict catalytic D14-like): 100% D (H = 0.00 bits), D->E (BLOSUM62 = +2, catalytic!)
        let mut counts_d14 = [0u32; Residue::COUNT];
        counts_d14[Residue::D.as_usize()] = 200;
        let mut counts_bg = [0u32; Residue::COUNT];
        counts_bg[Residue::A.as_usize()] = 200;
        let cols: Vec<ColumnConservationStats> = (0..16u16)
            .map(|c| {
                let c0 = CentroidCol0::new(c).expect("c0");
                match c {
                    5 => ColumnConservationStats::from_counts(c0, &counts_g12, 200, Residue::G),
                    7 => ColumnConservationStats::from_counts(c0, &counts_d14, 200, Residue::D),
                    _ => ColumnConservationStats::from_counts(c0, &counts_bg, 200, Residue::A),
                }
            })
            .collect();
        let prof = CladeConservationProfile {
            cluster_id: ClusterId::new(1).expect("cid"),
            total_cluster_seqs: 200,
            matched_seq_count: 200,
            neff: 200.0,
            neff_per_sqrt_len: 50.0,
            foldability_tier: crate::reader::FoldabilityTier::AlphaFold3Ready,
            centroid_residues: centroid.clone(),
            columns: cols,
        };

        // 1. G12D under ExplicitParent surfaces at Warning (not silently dropped!)
        let mut q_g12d = centroid.clone();
        q_g12d[5] = Residue::D;
        let eval_g12d = evaluate_construct_domain_violations(&ConstructViolationEvalSpec {
            query: &q_g12d,
            centroid: &centroid,
            clade_profile: Some(&prof),
            contact_positions: &[col5, col7],
            is_exact_vault_member: false,
            has_explicit_reference_parent: true,
            explicit_parent_residues: None,
            best_parent_member_residues: None,
            reference_3d_residues: None,
        })
        .expect("eval g12d");
        let v_g12d = eval_g12d
            .violations
            .iter()
            .find(|v| v.centroid_col == col5)
            .expect("G12D must surface in violations[]");
        assert!(
            v_g12d.severity_tier <= ViolationSeverityTier::ConservativeWarning,
            "G12D must surface at Warning or stricter, got {:?}",
            v_g12d.severity_tier
        );

        // 2. Catalytic D14E under ExplicitParent emits UltraconservedError; unanchored caps at Warning!
        let mut q_d14e = centroid.clone();
        q_d14e[7] = Residue::E;
        let eval_d14e_exp = evaluate_construct_domain_violations(&ConstructViolationEvalSpec {
            query: &q_d14e,
            centroid: &centroid,
            clade_profile: Some(&prof),
            contact_positions: &[col5, col7],
            is_exact_vault_member: false,
            has_explicit_reference_parent: true,
            explicit_parent_residues: None,
            best_parent_member_residues: None,
            reference_3d_residues: None,
        })
        .expect("eval d14e exp");
        assert_eq!(
            eval_d14e_exp.violations[0].severity_tier,
            ViolationSeverityTier::UltraconservedError
        );
        let eval_d14e_auto = evaluate_construct_domain_violations(&ConstructViolationEvalSpec {
            query: &q_d14e,
            centroid: &centroid,
            clade_profile: Some(&prof),
            contact_positions: &[col5, col7],
            is_exact_vault_member: false,
            has_explicit_reference_parent: false,
            explicit_parent_residues: None,
            best_parent_member_residues: None,
            reference_3d_residues: None,
        })
        .expect("eval d14e auto");
        assert_eq!(
            eval_d14e_auto.violations[0].severity_tier,
            ViolationSeverityTier::ConservativeWarning
        );
    }

    #[test]
    fn rw2_strict_conserved_non_functional_conservative_anchor_monotonicity() {
        let col5 = CentroidCol0::new(5).expect("col5");
        let qpos5 = QueryCol0::new(5).expect("qpos5");
        // Strictly conserved non-functional column (`92% I, 8% V`, `0.25 < h_q <= 0.58`) with
        // conservative `BLOSUM62(V, I) = +3 > 0`: BOTH `ExplicitParent` and `AutoMatchedClade`
        // must return `None` (universal anchor monotonicity `INV-COF-ANCHORED-SUPPORT-3`).
        let mut counts_iv = [0u32; Residue::COUNT];
        counts_iv[Residue::I.as_usize()] = 92;
        counts_iv[Residue::V.as_usize()] = 8;
        let stat_iv = ColumnConservationStats::from_counts(col5, &counts_iv, 100, Residue::I);
        assert!(passes_smoothed_clade_conservation_gate(&stat_iv));
        assert!(compute_blosum62_regularized_entropy_bits(&stat_iv, 20.0) > 0.25);
        let sub_v = ConstructDefect::Substituted {
            actual: Residue::V,
            query_pos: qpos5,
        };
        let iv_ctx = ViolationSeverityContext {
            neff: 20.0,
            anchor_mode: ReferenceAnchorMode::ExplicitParent {
                impossible_site: false,
            },
            is_functional_site: false,
            is_exact_vault_member: false,
            in_multi_col_internal_deletion: false,
        };
        assert_eq!(
            classify_violation_severity(sub_v, Residue::I, &stat_iv, iv_ctx),
            None
        );
        assert_explicit_not_weaker(sub_v, Residue::I, &stat_iv, iv_ctx);
    }

    fn make_synthetic_clade_60(
        centroid: &[Residue],
        functional_col: usize,
        neff: f32,
        occ: f32,
    ) -> CladeConservationProfile {
        let mut columns = Vec::with_capacity(centroid.len());
        for (i, &r) in centroid.iter().enumerate() {
            let col0 = CentroidCol0::try_from_usize(i).expect("col");
            let mut counts = [0u32; Residue::COUNT];
            if i == functional_col {
                counts[r.as_usize()] = 100;
            } else {
                counts[r.as_usize()] = 60;
                let alt = if r == Residue::A {
                    Residue::V
                } else {
                    Residue::A
                };
                counts[alt.as_usize()] = 40;
            }
            let mut st = ColumnConservationStats::from_counts(col0, &counts, 100, r);
            if i == functional_col {
                st.occupancy = occ;
            }
            columns.push(st);
        }
        CladeConservationProfile {
            cluster_id: pvault_core::types::ClusterId::ZERO,
            matched_seq_count: 100,
            total_cluster_seqs: 100,
            neff,
            neff_per_sqrt_len: neff / (centroid.len() as f32).sqrt(),
            foldability_tier: crate::reader::FoldabilityTier::ModerateConfidence,
            centroid_residues: centroid.to_vec(),
            columns,
        }
    }

    fn mk_eval_spec<'a>(
        query: &'a [Residue],
        centroid: &'a [Residue],
        prof: &'a CladeConservationProfile,
        contacts: &'a [CentroidCol0],
    ) -> ConstructViolationEvalSpec<'a> {
        ConstructViolationEvalSpec {
            query,
            centroid,
            clade_profile: Some(prof),
            contact_positions: contacts,
            is_exact_vault_member: false,
            has_explicit_reference_parent: false,
            explicit_parent_residues: None,
            best_parent_member_residues: None,
            reference_3d_residues: None,
        }
    }

    fn pr3_centroid_80_with_c35() -> (Vec<Residue>, CladeConservationProfile, CentroidCol0) {
        let mut centroid: Vec<Residue> =
            b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPCLSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQ"
                .iter()
                .map(|&b| Residue::from_ascii(b).expect("aa"))
                .collect();
        centroid[35] = Residue::C;
        let prof = make_synthetic_clade_60(&centroid, 35, 25.0, 1.0);
        (centroid, prof, CentroidCol0::new(35).expect("col35"))
    }

    #[test]
    fn pr3_rw2_unanchored_active_site_knockout_true_positives() {
        let (centroid, prof, col35) = pr3_centroid_80_with_c35();
        let contacts = [col35];

        // 1. Cropped unanchored p53 DBD R175H+C242S analog (96.4% aligned-span ID, 2 <= 5 subs).
        let mut cropped_mut = centroid[10..65].to_vec();
        cropped_mut[25] = Residue::S;
        cropped_mut[5] = Residue::H;
        let eval_p53 = evaluate_construct_domain_violations(&mk_eval_spec(
            &cropped_mut,
            &centroid,
            &prof,
            &contacts,
        ))
        .expect("eval p53");
        assert_eq!(
            eval_p53
                .violations
                .iter()
                .find(|v| v.centroid_col == col35)
                .expect("C35S")
                .severity_tier,
            ViolationSeverityTier::UltraconservedError
        );

        // 2. Full-length Mpro C145A analog (98.8% aligned-span ID, 1 sub).
        let mut mpro_mut = centroid.clone();
        mpro_mut[35] = Residue::A;
        let eval_mpro = evaluate_construct_domain_violations(&mk_eval_spec(
            &mpro_mut, &centroid, &prof, &contacts,
        ))
        .expect("eval mpro");
        assert_eq!(
            eval_mpro
                .violations
                .iter()
                .find(|v| v.centroid_col == col35)
                .expect("C35A")
                .severity_tier,
            ViolationSeverityTier::UltraconservedError
        );

        // 3. Single-column verified active-site deletion.
        let mut del_c35 = centroid.clone();
        del_c35.remove(35);
        let eval_del = evaluate_construct_domain_violations(&mk_eval_spec(
            &del_c35, &centroid, &prof, &contacts,
        ))
        .expect("eval del");
        assert_eq!(
            eval_del
                .violations
                .iter()
                .find(|v| v.centroid_col == col35)
                .expect("del C35")
                .severity_tier,
            ViolationSeverityTier::UltraconservedError
        );
    }

    #[test]
    fn pr3_rw2_unanchored_active_site_knockout_zero_fpr_true_negatives() {
        let (centroid, prof, col35) = pr3_centroid_80_with_c35();
        let contacts = [col35];

        // 1. Natural pseudoenzyme / apo-paralog (~68% aligned-span ID, >5 subs).
        let mut pseudo = centroid.clone();
        pseudo[35] = Residue::S;
        for pos in (0..80).step_by(3) {
            if pos != 35 {
                pseudo[pos] = if pseudo[pos] == Residue::G {
                    Residue::P
                } else {
                    Residue::G
                };
            }
        }
        let eval_pseudo = evaluate_construct_domain_violations(&mk_eval_spec(
            &pseudo, &centroid, &prof, &contacts,
        ))
        .expect("eval pseudo");
        assert!(
            eval_pseudo
                .violations
                .iter()
                .all(|v| v.severity_tier != ViolationSeverityTier::UltraconservedError)
        );

        // 2. Exact WT vault member (`is_exact_vault_member: true`).
        let mut exact_mut = centroid.clone();
        exact_mut[35] = Residue::A;
        let mut exact_spec = mk_eval_spec(&exact_mut, &centroid, &prof, &contacts);
        exact_spec.is_exact_vault_member = true;
        let eval_exact_wt =
            evaluate_construct_domain_violations(&exact_spec).expect("eval exact wt");
        assert!(
            eval_exact_wt
                .violations
                .iter()
                .all(|v| v.severity_tier != ViolationSeverityTier::UltraconservedError)
        );

        // 3. Apo pseudoenzyme matching its own 100%-ID crystal (crystal carries `S` at col 35).
        let mut apo_crystal = centroid.clone();
        apo_crystal[35] = Residue::S;
        let mut apo_spec = mk_eval_spec(&apo_crystal, &centroid, &prof, &contacts);
        apo_spec.reference_3d_residues = Some(&apo_crystal);
        let eval_apo_3d = evaluate_construct_domain_violations(&apo_spec).expect("eval apo 3d");
        assert!(
            eval_apo_3d
                .violations
                .iter()
                .all(|v| v.severity_tier != ViolationSeverityTier::UltraconservedError)
        );

        // 4. 95%-ID ortholog of a vault pseudoenzyme member carrying `S` at col 35.
        let mut pseudo_ortholog = apo_crystal.clone();
        for pos in [2usize, 6usize] {
            pseudo_ortholog[pos] = if pseudo_ortholog[pos] == Residue::A {
                Residue::V
            } else {
                Residue::A
            };
        }
        let mut orth_spec = mk_eval_spec(&pseudo_ortholog, &centroid, &prof, &contacts);
        orth_spec.best_parent_member_residues = Some(&apo_crystal);
        let eval_orth = evaluate_construct_domain_violations(&orth_spec).expect("eval orth");
        assert!(
            eval_orth
                .violations
                .iter()
                .all(|v| v.severity_tier != ViolationSeverityTier::UltraconservedError)
        );
    }

    #[test]
    fn pr3_explicit_parent_envelope_shared_sub_del_exemption_and_exact_member_override() {
        let (mut centroid, mut prof, col35) = pr3_centroid_80_with_c35();
        centroid[15] = Residue::H;
        centroid[60] = Residue::D;
        for &c in &[15usize, 60usize] {
            let mut counts = [0u32; Residue::COUNT];
            counts[centroid[c].as_usize()] = 100;
            prof.columns[c] = ColumnConservationStats::from_counts(
                CentroidCol0::try_from_usize(c).expect("c"),
                &counts,
                100,
                centroid[c],
            );
        }
        let col60 = CentroidCol0::new(60).expect("c60");
        let c35 = [col35];

        // 1. Shared substitution (`query == parent != consensus`) -> exempted (`0` violations).
        let mut wt_lineage = centroid.clone();
        wt_lineage[35] = Residue::S;
        let mut s_sub = mk_eval_spec(&wt_lineage, &centroid, &prof, &c35);
        s_sub.has_explicit_reference_parent = true;
        s_sub.explicit_parent_residues = Some(&wt_lineage);
        assert!(
            evaluate_construct_domain_violations(&s_sub)
                .expect("sub")
                .violations
                .is_empty()
        );

        // 2. Shared deletion (`query` and `parent` both delete col 35) -> exempted (`0` violations).
        let mut wt_del = centroid.clone();
        wt_del.remove(35);
        let mut s_del = mk_eval_spec(&wt_del, &centroid, &prof, &c35);
        s_del.has_explicit_reference_parent = true;
        s_del.explicit_parent_residues = Some(&wt_del);
        assert!(
            evaluate_construct_domain_violations(&s_del)
                .expect("del")
                .violations
                .is_empty()
        );

        // 3a. Full-length WT differing outside cropped parent 20..70 (no `--cluster-id`) -> NOT escalated.
        let cropped_parent = centroid[20..70].to_vec();
        let mut full_wt = centroid.clone();
        full_wt[15] = Residue::A;
        let c35_60 = [col35, col60];
        let mut s_out = mk_eval_spec(&full_wt, &centroid, &prof, &c35_60);
        s_out.is_exact_vault_member = true;
        s_out.has_explicit_reference_parent = false;
        s_out.explicit_parent_residues = Some(&cropped_parent);
        assert!(
            evaluate_construct_domain_violations(&s_out)
                .expect("outside without cluster selector")
                .violations
                .iter()
                .all(|v| v.severity_tier != ViolationSeverityTier::UltraconservedError)
        );

        // 3b. Companion: when `--cluster-id` IS also passed (`has_explicit_reference_parent: true`,
        //     `is_exact_vault_member: false`), columns outside cropped parent preserve explicit cluster anchoring.
        let mut s_out_cid = mk_eval_spec(&full_wt, &centroid, &prof, &c35_60);
        s_out_cid.is_exact_vault_member = false;
        s_out_cid.has_explicit_reference_parent = true;
        s_out_cid.explicit_parent_residues = Some(&cropped_parent);
        let col15 = CentroidCol0::new(15).expect("c15");
        assert_eq!(
            evaluate_construct_domain_violations(&s_out_cid)
                .expect("outside with cluster selector")
                .violations
                .iter()
                .find(|v| v.centroid_col == col15)
                .expect("H15A")
                .severity_tier,
            ViolationSeverityTier::UltraconservedError
        );

        // 4. Exact vault member `A` vs. distinct parent `B` overrides exact-member bypass inside envelope.
        let mut member_a = centroid.clone();
        member_a[35] = Residue::A;
        let mut s_ab = mk_eval_spec(&member_a, &centroid, &prof, &c35);
        s_ab.is_exact_vault_member = true;
        s_ab.has_explicit_reference_parent = true;
        s_ab.explicit_parent_residues = Some(&centroid);
        let eval_ab = evaluate_construct_domain_violations(&s_ab).expect("A vs B");
        assert_eq!(
            eval_ab
                .violations
                .iter()
                .find(|v| v.centroid_col == col35)
                .expect("C35A")
                .severity_tier,
            ViolationSeverityTier::UltraconservedError
        );
    }

    #[test]
    fn pr3_rw2_active_site_deletion_escalates_even_when_3d_crystal_has_unmodeled_loop() {
        let (centroid, prof, col35) = pr3_centroid_80_with_c35();
        let contacts = [col35];
        // Query deletes active-site C35; crystal reference is cropped (`centroid[40..80]`) or
        // misses the active-site loop around col 35 -> `None == None` MUST NOT suppress Guard-3 ERROR!
        let mut del_c35 = centroid.clone();
        del_c35.remove(35);
        for ref_3d in [&centroid[40..80], del_c35.as_slice()] {
            let mut spec = mk_eval_spec(&del_c35, &centroid, &prof, &contacts);
            spec.reference_3d_residues = Some(ref_3d);
            let eval = evaluate_construct_domain_violations(&spec).expect("del with 3d gap");
            assert_eq!(
                eval.violations
                    .iter()
                    .find(|v| v.centroid_col == col35)
                    .expect("del C35 must escalate despite unmodeled 3D crystal loop")
                    .severity_tier,
                ViolationSeverityTier::UltraconservedError
            );
        }
    }

    #[test]
    fn pr5_deep_clade_unanchored_cofactor_knockout_escalates_while_pseudoenzyme_stays_info() {
        let (centroid, mut prof, col35) = pr3_centroid_80_with_c35();
        // Simulate a deep heterogeneous UniRef30 cluster (Neff = 181.9, 1336/1559 non-gap = 0.857
        // occupancy, 94% dominant Cys, H_emp = 0.325 bits, H_smooth = 0.35 bits, p(S) = 0.001).
        prof.neff = 181.9;
        let stat = &mut prof.columns[35];
        stat.non_gap_count = 1336;
        stat.occupancy = 0.857;
        stat.dominant_residue = Residue::C;
        stat.shannon_entropy_bits = 0.325;
        stat.smoothed_entropy_bits = 0.35;
        stat.aa_frequencies = [0.0; 20];
        stat.aa_frequencies[Residue::C.as_usize()] = 0.94;
        stat.aa_frequencies[Residue::H.as_usize()] = 0.059;
        stat.aa_frequencies[Residue::S.as_usize()] = 0.001;

        let contacts = [col35];
        let mut mut_c35s = centroid.clone();
        mut_c35s[35] = Residue::S;

        // 1. Engineered unanchored C35S knockout (centroid carries C, natural ref disagrees with S)
        //    MUST escalate to UltraconservedError on deep UniRef30 clade!
        let spec_ko = mk_eval_spec(&mut_c35s, &centroid, &prof, &contacts);
        let eval_ko = evaluate_construct_domain_violations(&spec_ko).expect("deep uniref ko");
        assert_eq!(
            eval_ko
                .violations
                .iter()
                .find(|v| v.centroid_col == col35)
                .expect("C35S violation")
                .severity_tier,
            ViolationSeverityTier::UltraconservedError
        );

        // 2. Natural pseudoenzyme (e.g. ERBB3_KD where 3D crystal/member already carries S at col 35)
        //    MUST NOT escalate — stays CladeDivergenceInfo!
        let mut spec_pseudo = mk_eval_spec(&mut_c35s, &centroid, &prof, &contacts);
        spec_pseudo.reference_3d_residues = Some(&mut_c35s);
        let eval_pseudo =
            evaluate_construct_domain_violations(&spec_pseudo).expect("pseudoenzyme neg");
        assert!(
            eval_pseudo
                .violations
                .iter()
                .all(|v| v.severity_tier != ViolationSeverityTier::UltraconservedError),
            "Natural pseudoenzyme agreeing with 3D reference must never emit UltraconservedError: {:?}",
            eval_pseudo.violations
        );

        // 3. Shallow clade (Neff = 4.0 < 10.0) at H_emp = 0.325 MUST NOT trigger deep-clade branch.
        let mut shallow_prof = prof.clone();
        shallow_prof.neff = 4.0;
        let spec_shallow = mk_eval_spec(&mut_c35s, &centroid, &shallow_prof, &contacts);
        let eval_shallow =
            evaluate_construct_domain_violations(&spec_shallow).expect("shallow neg");
        assert!(
            eval_shallow
                .violations
                .iter()
                .all(|v| v.severity_tier != ViolationSeverityTier::UltraconservedError),
            "Shallow clade at H=0.325 must not trigger deep-clade escalation"
        );

        // 4. Anchor monotonicity (`ExplicitParent >= AutoMatchedClade`) across occupancy [0.80, 0.90]
        //    including `NearIdenticalMutant`: supplying `--parent` must NEVER downgrade Error -> Warning.
        let rank = |tier: Option<ViolationSeverityTier>| match tier {
            None => 0u8,
            Some(ViolationSeverityTier::CladeDivergenceInfo) => 1,
            Some(ViolationSeverityTier::ConservativeWarning) => 2,
            Some(ViolationSeverityTier::UltraconservedError) => 3,
        };
        for occ in [0.80_f32, 0.82, 0.849, 0.85, 0.857, 0.90] {
            let mut p_occ = prof.clone();
            p_occ.columns[35].occupancy = occ;
            let auto_spec = mk_eval_spec(&mut_c35s, &centroid, &p_occ, &contacts);
            let mut exp_spec = mk_eval_spec(&mut_c35s, &centroid, &p_occ, &contacts);
            exp_spec.has_explicit_reference_parent = true;
            exp_spec.explicit_parent_residues = Some(&centroid);
            let auto_tier = evaluate_construct_domain_violations(&auto_spec)
                .expect("auto")
                .violations
                .iter()
                .find(|v| v.centroid_col == col35)
                .map(|v| v.severity_tier);
            let exp_tier = evaluate_construct_domain_violations(&exp_spec)
                .expect("explicit")
                .violations
                .iter()
                .find(|v| v.centroid_col == col35)
                .map(|v| v.severity_tier);
            assert!(
                rank(exp_tier) >= rank(auto_tier),
                "ExplicitParent ({exp_tier:?}) must be >= AutoMatchedClade ({auto_tier:?}) at occ={occ}"
            );
        }
    }
}
