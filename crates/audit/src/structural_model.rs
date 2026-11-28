//! Unified Stage 2–3 Domain Topology & Structural Model (`pvault_audit::structural_model`).
//!
//! Provides:
//! - [`DomainTopologySpan`]: internal Stage 2–3 closed ADT distinguishing contiguous domains from
//!   discontinuous domains split around `>= 45 aa` internal query insertions (e.g., GPCR-T4L ICL3
//!   chimeras) while keeping wire DTOs (`ProjectedDomainTemplateDto`) strictly per-segment.
//! - [`DomainResidueMap`]: flat, non-jagged bijection between compact domain-local indices
//!   `0..domain_len` and full construct coordinates (`Cow::Borrowed` zero-copy on contiguous
//!   domains; compact `<= 4`-segment offset table on discontinuous domains).
//! - [`ProjectedDomain3d`] and [`ChainStructuralModel`]: unified Stage 3 ownership model carrying
//!   `1-to-N` resolved 3D domains with their `VettedCofactorContacts`, `AtomConstructProjection`,
//!   per-residue `HSE/SAP` tracks, untruncated disulfide/redox Cys sets, and experimental coverage
//!   predicates (`INV-STAGE23-DOMAIN-MAP-TOTALITY`).

use crate::chain_eval::DomainCompleteness;
use crate::chain_eval::holo_propagate::{VerifiedHoloCofactor, VettedCofactorContactsBuf};
use crate::crop_3d::GlobularFoldAuthority;
use crate::dto::{ChainSurfaceAuditDto, ProjectedDomainTemplateDto};
use crate::projection::AtomConstructProjection;
use pvault_core::types::{
    CofactorCode, Construct, ConstructPos1, ConstructSpan1, FrameMask, ModelAtom, Residue,
    StructureSource,
};
use pvault_query::reader::search::spans1_overlap;
use pvault_query::service::discovery::PrecomputedCluster3d;
use std::borrow::Cow;
use std::sync::Arc;

/// Internal Stage 2–3 domain topology distinguishing contiguous domains from discontinuous domains
/// split across one or more `>= 45 aa` inserted domains (`RW-4`).
///
/// Strictly internal to Stage 2–3: wire DTOs (`ChainSurfaceAuditDto.projected_domains`) always
/// emit clean, sorted, non-overlapping per-segment [`ProjectedDomainTemplateDto`] entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DomainTopologySpan {
    /// Single contiguous 1-based inclusive construct span `[start..=end]`.
    Contiguous(ConstructSpan1),
    /// Discontinuous domain composed of `>= 2` strictly ordered, pairwise-disjoint 1-based spans
    /// (`segments[k].end_1based() < segments[k + 1].start_1based()`).
    Discontinuous(Vec<ConstructSpan1>),
}

impl DomainTopologySpan {
    /// Builds a canonical [`DomainTopologySpan`] from 0-based half-open `[s0, e0)` segments clamped
    /// to `0..seq_len`, returning `None` if no non-empty valid segments remain.
    #[must_use]
    pub(crate) fn from_segments_0based(raw: &[(usize, usize)], seq_len: usize) -> Option<Self> {
        let mut spans: Vec<ConstructSpan1> = Vec::with_capacity(raw.len());
        for &(raw_s0, raw_e0) in raw {
            let s0 = raw_s0.min(seq_len);
            let e0 = raw_e0.min(seq_len);
            if e0 <= s0 {
                continue;
            }
            let s1 = u16::try_from(s0.saturating_add(1)).ok()?;
            let e1 = u16::try_from(e0).ok()?;
            if let Some(sp) = ConstructSpan1::from_raw_1based(s1, e1) {
                spans.push(sp);
            }
        }
        if spans.is_empty() {
            return None;
        }
        spans.sort_unstable_by_key(|sp| (sp.start_1based(), sp.end_1based()));
        let mut merged: Vec<ConstructSpan1> = Vec::with_capacity(spans.len());
        for sp in spans {
            if let Some(prev) = merged.last_mut()
                && sp.start_1based() <= prev.end_1based()
            {
                let end = prev.end_1based().max(sp.end_1based());
                if let Some(u) = ConstructSpan1::from_raw_1based(prev.start_1based(), end) {
                    *prev = u;
                }
            } else {
                merged.push(sp);
            }
        }
        match merged.len() {
            0 => None,
            1 => Some(Self::Contiguous(merged[0])),
            _ => Some(Self::Discontinuous(merged)),
        }
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn is_discontinuous(&self) -> bool {
        matches!(self, Self::Discontinuous(_))
    }

    /// Returns the constituent 1-based inclusive spans in ascending construct order.
    #[inline]
    #[must_use]
    pub(crate) fn segments(&self) -> &[ConstructSpan1] {
        match self {
            Self::Contiguous(sp) => core::slice::from_ref(sp),
            Self::Discontinuous(segs) => segs.as_slice(),
        }
    }

    /// Total aligned residue count summed across all constituent segments.
    #[inline]
    #[must_use]
    pub(crate) fn total_len(&self) -> usize {
        self.segments()
            .iter()
            .map(pvault_core::types::Span1::len)
            .sum()
    }

    /// Minimum enclosing 1-based envelope across all constituent segments.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn envelope(&self) -> ConstructSpan1 {
        match self {
            Self::Contiguous(sp) => *sp,
            Self::Discontinuous(segs) => {
                let first = segs[0];
                let last = segs[segs.len() - 1];
                ConstructSpan1::from_raw_1based(first.start_1based(), last.end_1based())
                    .unwrap_or(first)
            }
        }
    }

    /// Segment-wise overlap check (`min_overlap` residues) between two topologies — never comparing
    /// outer envelopes so an inserted domain fits cleanly inside a discontinuous host domain.
    #[must_use]
    pub(crate) fn overlaps(&self, other: &Self, min_overlap: usize) -> bool {
        for &a in self.segments() {
            for &b in other.segments() {
                if spans1_overlap(a, b, min_overlap) {
                    return true;
                }
            }
        }
        false
    }

    /// Appends 0-based half-open `[s0, e0)` intervals clamped to `0..seq_len` into `out`.
    pub(crate) fn push_intervals_0based(&self, seq_len: usize, out: &mut Vec<(usize, usize)>) {
        for &sp in self.segments() {
            let s0 = usize::from(sp.start_1based().saturating_sub(1)).min(seq_len);
            let e0 = usize::from(sp.end_1based()).min(seq_len).max(s0);
            if e0 > s0 {
                out.push((s0, e0));
            }
        }
    }
}

/// One contiguous segment mapping compact domain-local indices `[local_start0..local_start0+len)`
/// onto construct indices `[construct_start0..construct_start0+len)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct DomainResidueSegment {
    pub(crate) local_start0: usize,
    pub(crate) construct_start0: usize,
    pub(crate) len: usize,
}

impl DomainResidueSegment {
    #[inline]
    #[must_use]
    pub(crate) const fn local_end0(self) -> usize {
        self.local_start0 + self.len
    }

    #[inline]
    #[must_use]
    pub(crate) const fn construct_end0(self) -> usize {
        self.construct_start0 + self.len
    }
}

/// Flat, non-jagged bijection between compact domain-local residue indices `0..domain_len` and
/// full-construct 0-based coordinates (`INV-STAGE23-DOMAIN-MAP-TOTALITY`).
///
/// Guarantees:
/// - `segments` are strictly ordered and pairwise-disjoint in both domain-local and construct space.
/// - Zero-copy `Cow::Borrowed` extraction on contiguous domains (`segments.len() == 1`).
/// - Explicit excision-seam boundary queries (`local_segment_bounds`, `are_contiguous_in_construct`)
///   so 5-column PROSS/SERp windows, aligned evolutionary intervals, cofactor spans, and `±5 aa`
///   disulfide local-register windows never cross an internal excision seam.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DomainResidueMap {
    segments: Vec<DomainResidueSegment>,
    domain_len: usize,
}

impl DomainResidueMap {
    /// Builds a 1-segment contiguous map covering `[s0, e0)`.
    #[must_use]
    pub(crate) fn contiguous(s0: usize, e0: usize) -> Self {
        let len = e0.saturating_sub(s0);
        if len == 0 {
            return Self {
                segments: Vec::new(),
                domain_len: 0,
            };
        }
        Self {
            segments: vec![DomainResidueSegment {
                local_start0: 0,
                construct_start0: s0,
                len,
            }],
            domain_len: len,
        }
    }

    /// Builds an identity map covering the entire construct `0..seq_len`.
    #[inline]
    #[must_use]
    pub(crate) fn identity(seq_len: usize) -> Self {
        Self::contiguous(0, seq_len)
    }

    /// Builds a canonical map from sorted, pairwise-disjoint 0-based `[s0, e0)` segments.
    #[must_use]
    pub(crate) fn from_segments_0based(raw: &[(usize, usize)], seq_len: usize) -> Self {
        let mut sorted: Vec<(usize, usize)> = raw
            .iter()
            .filter_map(|&(raw_s0, raw_e0)| {
                let s0 = raw_s0.min(seq_len);
                let e0 = raw_e0.min(seq_len);
                (e0 > s0).then_some((s0, e0))
            })
            .collect();
        sorted.sort_unstable();
        let mut segments = Vec::with_capacity(sorted.len());
        let mut local_cursor = 0usize;
        let mut prev_end = 0usize;
        for (s0, e0) in sorted {
            let cs0 = s0.max(prev_end);
            if e0 <= cs0 {
                continue;
            }
            let len = e0 - cs0;
            segments.push(DomainResidueSegment {
                local_start0: local_cursor,
                construct_start0: cs0,
                len,
            });
            local_cursor += len;
            prev_end = e0;
        }
        Self {
            segments,
            domain_len: local_cursor,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn domain_len(&self) -> usize {
        self.domain_len
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.domain_len == 0
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn is_contiguous(&self) -> bool {
        self.segments.len() <= 1
    }

    #[inline]
    #[must_use]
    pub(crate) fn segments(&self) -> &[DomainResidueSegment] {
        &self.segments
    }

    /// Converts this map back into a [`DomainTopologySpan`].
    #[must_use]
    pub(crate) fn to_topology_span(&self, seq_len: usize) -> Option<DomainTopologySpan> {
        let raw: Vec<(usize, usize)> = self
            .segments
            .iter()
            .map(|s| (s.construct_start0, s.construct_end0()))
            .collect();
        DomainTopologySpan::from_segments_0based(&raw, seq_len)
    }

    /// Extracts the domain-local residue slice (`Cow::Borrowed` zero-copy on contiguous domains;
    /// single flat `Vec<Residue>` concatenation on discontinuous domains).
    #[must_use]
    pub(crate) fn extract_residues<'a>(
        &self,
        construct_residues: &'a [Residue],
    ) -> Cow<'a, [Residue]> {
        match self.segments.as_slice() {
            [] => Cow::Borrowed(&[]),
            [seg] => {
                let s0 = seg.construct_start0.min(construct_residues.len());
                let e0 = seg.construct_end0().min(construct_residues.len()).max(s0);
                Cow::Borrowed(&construct_residues[s0..e0])
            }
            segs => {
                let mut buf = Vec::with_capacity(self.domain_len);
                for seg in segs {
                    let s0 = seg.construct_start0.min(construct_residues.len());
                    let e0 = seg.construct_end0().min(construct_residues.len()).max(s0);
                    buf.extend_from_slice(&construct_residues[s0..e0]);
                }
                Cow::Owned(buf)
            }
        }
    }

    /// Maps a 0-based domain-local index onto its 0-based full-construct index.
    #[inline]
    #[must_use]
    pub(crate) fn local_to_construct0(&self, local0: usize) -> Option<usize> {
        if let [seg] = self.segments.as_slice() {
            return (local0 < seg.len).then_some(seg.construct_start0 + local0);
        }
        for seg in &self.segments {
            if local0 >= seg.local_start0 && local0 < seg.local_end0() {
                return Some(seg.construct_start0 + (local0 - seg.local_start0));
            }
        }
        None
    }

    /// Maps a 0-based domain-local index onto its 1-based full-construct [`ConstructPos1`].
    #[inline]
    #[must_use]
    pub(crate) fn local_to_construct1(&self, local0: usize) -> Option<ConstructPos1> {
        let q0 = self.local_to_construct0(local0)?;
        ConstructPos1::try_from_usize(q0.checked_add(1)?)
    }

    /// Maps a 1-based domain-local [`ConstructPos1`] onto its 1-based full-construct [`ConstructPos1`].
    #[inline]
    #[must_use]
    pub(crate) fn local1_to_construct1(&self, local_pos1: ConstructPos1) -> Option<ConstructPos1> {
        self.local_to_construct1(local_pos1.to_0based().as_usize())
    }

    /// Inverse mapping: 0-based full-construct index -> 0-based domain-local index.
    #[inline]
    #[must_use]
    pub(crate) fn construct0_to_local(&self, q0: usize) -> Option<usize> {
        if let [seg] = self.segments.as_slice() {
            return (q0 >= seg.construct_start0 && q0 < seg.construct_end0())
                .then_some(q0 - seg.construct_start0);
        }
        for seg in &self.segments {
            if q0 >= seg.construct_start0 && q0 < seg.construct_end0() {
                return Some(seg.local_start0 + (q0 - seg.construct_start0));
            }
        }
        None
    }

    /// Intersects every segment in this map with the 0-based half-open construct range
    /// `[range_start0, range_end0)` (`INV-SEAM-TARGET-CORE-5`).
    #[must_use]
    pub(crate) fn clamp_to_range_0based(
        &self,
        range_start0: usize,
        range_end0: usize,
        seq_len: usize,
    ) -> Self {
        let clamped_s0 = range_start0.min(seq_len);
        let clamped_e0 = range_end0.min(seq_len).max(clamped_s0);
        if clamped_e0 <= clamped_s0 || self.segments.is_empty() {
            return Self {
                segments: Vec::new(),
                domain_len: 0,
            };
        }
        let mut raw: Vec<(usize, usize)> = Vec::with_capacity(self.segments.len());
        for seg in &self.segments {
            let s0 = seg.construct_start0.max(clamped_s0);
            let e0 = seg.construct_end0().min(clamped_e0);
            if e0 > s0 {
                raw.push((s0, e0));
            }
        }
        Self::from_segments_0based(&raw, seq_len)
    }

    /// Projects per-local-residue aligned centroid columns from `self`'s local coordinate frame
    /// into `target`'s local coordinate frame via exact `construct0` bijection (`None` outside
    /// `self`'s covered positions, `INV-SEAM-TARGET-CORE-5`).
    #[must_use]
    pub(crate) fn project_cols_into(
        &self,
        local_cols: &[Option<pvault_core::types::CentroidCol0>],
        target: &Self,
    ) -> Vec<Option<pvault_core::types::CentroidCol0>> {
        debug_assert_eq!(local_cols.len(), self.domain_len);
        if self == target {
            return local_cols.to_vec();
        }
        let mut projected = vec![None; target.domain_len];
        for (rel_i, &col_opt) in local_cols.iter().enumerate() {
            if col_opt.is_some()
                && let Some(q0) = self.local_to_construct0(rel_i)
                && let Some(target_local) = target.construct0_to_local(q0)
                && let Some(slot) = projected.get_mut(target_local)
            {
                *slot = col_opt;
            }
        }
        debug_assert_eq!(projected.len(), target.domain_len);
        projected
    }

    /// Returns the half-open `[seg_local_s0, seg_local_e0)` domain-local segment bounds containing
    /// `local0` (`None` if `local0 >= self.domain_len`).
    #[inline]
    #[must_use]
    pub(crate) fn local_segment_bounds(&self, local0: usize) -> Option<(usize, usize)> {
        if let [seg] = self.segments.as_slice() {
            return (local0 < seg.len).then_some((0, seg.len));
        }
        for seg in &self.segments {
            if local0 >= seg.local_start0 && local0 < seg.local_end0() {
                return Some((seg.local_start0, seg.local_end0()));
            }
        }
        None
    }

    /// Returns `true` iff `[local_lo..=local_hi]` lies strictly inside a single constituent
    /// segment (no internal excision seam between `local_lo` and `local_hi`).
    #[inline]
    #[must_use]
    pub(crate) fn are_contiguous_in_construct(&self, local_lo: usize, local_hi: usize) -> bool {
        if local_lo > local_hi {
            return false;
        }
        let Some((seg_s, seg_e)) = self.local_segment_bounds(local_lo) else {
            return false;
        };
        local_hi < seg_e && local_lo >= seg_s
    }

    /// Gathers a full-construct boolean mask into compact domain-local order (`len == domain_len`).
    #[must_use]
    pub(crate) fn gather_construct_mask_to_local(&self, construct_mask: &[bool]) -> Vec<bool> {
        let mut out = Vec::with_capacity(self.domain_len);
        for seg in &self.segments {
            for rel in 0..seg.len {
                let val = construct_mask
                    .get(seg.construct_start0 + rel)
                    .copied()
                    .unwrap_or(false);
                out.push(val);
            }
        }
        out
    }

    /// Scatters `true` entries from a domain-local boolean mask into a full-construct boolean mask.
    pub(crate) fn scatter_local_mask_to_construct(
        &self,
        local_mask: &[bool],
        out_construct_mask: &mut [bool],
    ) {
        for seg in &self.segments {
            for rel in 0..seg.len {
                if local_mask
                    .get(seg.local_start0 + rel)
                    .copied()
                    .unwrap_or(false)
                    && let Some(slot) = out_construct_mask.get_mut(seg.construct_start0 + rel)
                {
                    *slot = true;
                }
            }
        }
    }

    /// Projects a domain-local 1-based span onto 1 or more non-overlapping construct-frame spans,
    /// splitting cleanly at any internal excision seam so no projected span bridges an inserted domain.
    #[must_use]
    pub(crate) fn project_local_span_to_construct_segments(
        &self,
        local_span: ConstructSpan1,
        max_len: usize,
    ) -> Vec<ConstructSpan1> {
        let l_s0 = usize::from(local_span.start_1based().saturating_sub(1));
        let l_e0 = usize::from(local_span.end_1based()).min(self.domain_len);
        if l_e0 <= l_s0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.segments.len());
        for seg in &self.segments {
            let ov_s = l_s0.max(seg.local_start0);
            let ov_e = l_e0.min(seg.local_end0());
            if ov_e <= ov_s {
                continue;
            }
            let c_s0 = seg.construct_start0 + (ov_s - seg.local_start0);
            let c_e0 = (seg.construct_start0 + (ov_e - seg.local_start0)).min(max_len);
            if c_e0 > c_s0
                && let (Ok(s1), Ok(e1)) =
                    (u16::try_from(c_s0.saturating_add(1)), u16::try_from(c_e0))
                && let Some(sp) = ConstructSpan1::from_raw_1based(s1, e1)
            {
                out.push(sp);
            }
        }
        out
    }

    /// Maps sorted domain-local 0-based contact indices onto sorted, deduplicated construct-frame
    /// 0-based `u16` indices bounded strictly by `< max_len`.
    #[must_use]
    pub(crate) fn project_local_contacts_to_construct(
        &self,
        local_contacts: &[u16],
        max_len: usize,
    ) -> Vec<u16> {
        let mut out: Vec<u16> = local_contacts
            .iter()
            .filter_map(|&l0| {
                let q0 = self.local_to_construct0(usize::from(l0))?;
                (q0 < max_len).then(|| u16::try_from(q0).ok()).flatten()
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Shifts every segment's `construct_start0` forward by `offset0` clamped to `max_len`
    /// (used during bifurcated `CargoToExpressedFrame` rebasing).
    #[must_use]
    pub(crate) fn shift_construct_by(&self, offset0: usize, max_len: usize) -> Self {
        let shifted: Vec<(usize, usize)> = self
            .segments
            .iter()
            .map(|seg| {
                (
                    seg.construct_start0.saturating_add(offset0).min(max_len),
                    seg.construct_end0().saturating_add(offset0).min(max_len),
                )
            })
            .collect();
        Self::from_segments_0based(&shifted, max_len)
    }
}

/// One resolved 3D structural domain owned by [`ChainStructuralModel`] (`1` entry on single-template
/// chains; `N >= 2` entries on composite multi-domain / insertion-chimera chains).
pub(crate) struct ProjectedDomain3d {
    pub(crate) topology: DomainTopologySpan,
    pub(crate) residue_map: DomainResidueMap,
    pub(crate) template: Arc<PrecomputedCluster3d>,
    pub(crate) projection: AtomConstructProjection,
    pub(crate) vetted_cofactor_contacts: VettedCofactorContactsBuf,
    pub(crate) verified_cofactor_spans: Vec<VerifiedHoloCofactor>,
    pub(crate) propagated_metal_cys_construct_indices: Vec<usize>,
    pub(crate) provenance_segments: Vec<ProjectedDomainTemplateDto>,
    pub(crate) per_res_hse: Vec<pvault_3d::ResidueSpatialHotspot>,
    pub(crate) atom_topo_mask: FrameMask<ModelAtom>,
    pub(crate) fold_authority: GlobularFoldAuthority,
}

impl ProjectedDomain3d {
    /// Returns the number of domain-local residues mapped onto modeled template atoms.
    #[must_use]
    pub(crate) fn mapped_residue_count(&self) -> usize {
        self.projection
            .construct_to_atom
            .iter()
            .take(self.residue_map.domain_len())
            .filter(|slot| slot.is_some())
            .count()
    }

    /// Returns `true` iff this domain's template is an experimental PDB structure covering at least
    /// `50%` of its domain residues.
    #[must_use]
    pub(crate) fn is_experimental_with_half_coverage(&self) -> bool {
        let dom_len = self.residue_map.domain_len();
        if dom_len == 0
            || !self
                .template
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
        {
            return false;
        }
        self.mapped_residue_count().saturating_mul(2) >= dom_len
    }

    /// Returns `true` iff this domain's experimental PDB template carries a finite X-ray/cryo-EM
    /// crystallographic resolution (`resolution_angstroms.is_some()`).
    #[inline]
    #[must_use]
    pub(crate) fn has_experimental_resolution(&self) -> bool {
        self.template.resolved_3d.resolution_angstroms.is_some()
    }
}

/// Unified Stage 3 structural model owning `0..=N` [`ProjectedDomain3d`] entries and all derived
/// chain-level 3D surface, cofactor, redox-occupancy, and coverage products.
///
/// Consumed uniformly by surface/cysteine auditing, `chain_eval/motifs.rs` (eliminating superseded
/// primary-spine leaks on composite chains), PROSS/SERp rescue, Phase 3A `.pdom` backfill, and
/// bifurcated `CargoToExpressedFrame` rebasing.
#[derive(Default)]
pub(crate) struct ChainStructuralModel {
    pub(crate) primary_template: Option<Arc<PrecomputedCluster3d>>,
    pub(crate) domains: Vec<ProjectedDomain3d>,
    pub(crate) surface_audit: Option<ChainSurfaceAuditDto>,
    pub(crate) cofactor_pocket_mask: FrameMask<Construct>,
    pub(crate) verified_3d_cofactors: Vec<CofactorCode>,
    pub(crate) verified_3d_cofactor_spans: Vec<VerifiedHoloCofactor>,
    pub(crate) vetted_cofactor_contacts: VettedCofactorContactsBuf,
    /// Untruncated sorted, deduplicated 1-based construct coordinates of every Cys proven
    /// covalently disulfide-bridged (`per_res_hse` + `interchain_disulfide_mask`, excluding
    /// superseded spine anchors on composite chains; `INV-W2A-NGLYC-OST-6`, `INV-1.3`).
    pub(crate) disulfide_bonded_cys_1based: Vec<ConstructPos1>,
    /// Untruncated sorted, deduplicated 1-based construct coordinates of every Cys proven
    /// covalently disulfide-bridged or 3D metal-coordinated (`INV-COF-SSOT-REDOX-3`).
    pub(crate) redox_occupied_cys_1based: Vec<ConstructPos1>,
    /// Putative conserved intrachain disulfide pairs detected on lower-resolution (`> 2.2 Å`) or
    /// homolog (`< 98%` ID) templates (`INV-3D-PUTATIVE-CONSERVED-DISULFIDE-LOWRES-2`). Never
    /// fabricated into `surface_audit.disulfide_pairs` or `non_titratable_cys_masked`.
    pub(crate) putative_lowres_conserved_disulfides:
        Vec<crate::surface_and_rescue::PutativeConservedDisulfidePair>,
    /// `true` iff the authoritative 3D structural model provides full (`>= 70%`) experimental PDB
    /// coverage without requiring `resolution_angstroms.is_some()` (preserving NMR parity).
    pub(crate) has_full_cov_exp_pdb: bool,
    /// `true` iff `has_full_cov_exp_pdb` holds AND every resolved experimental domain template has
    /// `resolution_angstroms.is_some()` (used to gate `Geometry3d` structural metal suppression).
    pub(crate) has_full_cov_resolved_exp_pdb: bool,
    pub(crate) domain_completeness: DomainCompleteness,
    pub(crate) raw_non_titratable_cys_masked: u16,
    pub(crate) cropped_non_titratable_cys_masked: u16,
    pub(crate) raw_tail_exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    pub(crate) raw_tail_buried_free_cysteines_count: u16,
}

impl ChainStructuralModel {
    /// Returns the authoritative primary 3D template owned by this structural model
    /// (`primary_template`, falling back to the highest-mapped constituent domain template on
    /// composite chains, `INV-PR1-STRUCTURAL-MODEL-SSOT-3`).
    #[must_use]
    pub(crate) fn primary_template(&self) -> Option<Arc<PrecomputedCluster3d>> {
        self.primary_template.clone().or_else(|| {
            self.domains
                .iter()
                .max_by_key(|d| d.mapped_residue_count())
                .map(|d| Arc::clone(&d.template))
        })
    }

    /// Returns `true` iff this model represents a multi-domain composite 3D projection (`>= 2`
    /// independently resolved [`ProjectedDomain3d`] domains superseding any single-template spine).
    #[inline]
    #[must_use]
    pub(crate) fn is_composite(&self) -> bool {
        self.domains.len() >= 2
    }

    /// Resolves a 0-based construct position `q0` (e.g., an N-glycosylation sequon `Asn`) to its
    /// owning [`ProjectedDomain3d`] and domain-local 0-based coordinate `local_q0`, enabling exact
    /// per-domain 3D steric (`HSE-up` / DSSP) evaluation on composite and discontinuous chains.
    #[must_use]
    pub(crate) fn resolve_domain_at_construct0(
        &self,
        q0: usize,
    ) -> Option<(&ProjectedDomain3d, usize)> {
        for dom in &self.domains {
            if let Some(local_q0) = dom.residue_map.construct0_to_local(q0) {
                return Some((dom, local_q0));
            }
        }
        None
    }

    /// Computes `(has_full_cov_exp_pdb, has_full_cov_resolved_exp_pdb)` uniformly over a set of
    /// resolved [`ProjectedDomain3d`] domains for a construct of length `construct_len`.
    #[must_use]
    pub(crate) fn compute_experimental_coverage_flags(
        domains: &[ProjectedDomain3d],
        construct_len: usize,
    ) -> (bool, bool) {
        if domains.is_empty() || construct_len == 0 {
            return (false, false);
        }
        if domains.len() == 1 {
            let d = &domains[0];
            let is_exp = d
                .template
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental);
            if !is_exp {
                return (false, false);
            }
            let mapped = d.mapped_residue_count();
            let full_cov = mapped.saturating_mul(10) >= construct_len.saturating_mul(7);
            return (full_cov, full_cov && d.has_experimental_resolution());
        }
        let all_exp_half = domains
            .iter()
            .all(ProjectedDomain3d::is_experimental_with_half_coverage);
        if !all_exp_half {
            return (false, false);
        }
        let total_mapped: usize = domains
            .iter()
            .map(ProjectedDomain3d::mapped_residue_count)
            .sum();
        let full_cov = total_mapped.saturating_mul(10) >= construct_len.saturating_mul(7);
        let all_resolved = full_cov
            && domains
                .iter()
                .all(ProjectedDomain3d::has_experimental_resolution);
        (full_cov, all_resolved)
    }

    /// Shifts all construct-frame coordinates inside `self` forward by `offset0` clamped to
    /// `max_len` during bifurcated `CargoToExpressedFrame` rebasing, and resizes/pads
    /// `cofactor_pocket_mask` to `max_len` even when `offset0 == 0` (C-terminal built-in fusions,
    /// `INV-PR1-STRUCTURAL-MODEL-SSOT-3`).
    pub(crate) fn rebase_construct_positions(&mut self, offset0: usize, max_len: usize) {
        if offset0 == 0 {
            self.rebase_cofactor_pocket_mask(0, max_len);
            return;
        }
        for dom in &mut self.domains {
            dom.residue_map = dom.residue_map.shift_construct_by(offset0, max_len);
            if let Some(rebased_topo) = dom.residue_map.to_topology_span(max_len) {
                dom.topology = rebased_topo;
            }
            dom.vetted_cofactor_contacts = dom.vetted_cofactor_contacts.shift_by(offset0, max_len);
            dom.verified_cofactor_spans = dom
                .verified_cofactor_spans
                .iter()
                .map(|v| v.shift_by(offset0, max_len))
                .collect();
            for q0 in &mut dom.propagated_metal_cys_construct_indices {
                *q0 = q0.saturating_add(offset0).min(max_len.saturating_sub(1));
            }
            dom.provenance_segments.retain_mut(|seg| {
                if let Some(sp) = shift_span1(seg.query_span, offset0, max_len) {
                    seg.query_span = sp;
                    true
                } else {
                    false
                }
            });
        }
        if let Some(ref mut surf) = self.surface_audit {
            rebase_surface_audit_positions(surf, offset0, max_len);
        }
        self.raw_tail_exposed_free_cysteines.retain_mut(|cys| {
            if let Some(pos) = shift_pos1(cys.residue_1based, offset0, max_len) {
                cys.residue_1based = pos;
                true
            } else {
                false
            }
        });
        self.vetted_cofactor_contacts = self.vetted_cofactor_contacts.shift_by(offset0, max_len);
        self.verified_3d_cofactor_spans = self
            .verified_3d_cofactor_spans
            .iter()
            .map(|v| v.shift_by(offset0, max_len))
            .collect();
        self.disulfide_bonded_cys_1based = self
            .disulfide_bonded_cys_1based
            .iter()
            .copied()
            .filter_map(|p| shift_pos1(p, offset0, max_len))
            .collect();
        self.redox_occupied_cys_1based = self
            .redox_occupied_cys_1based
            .iter()
            .copied()
            .filter_map(|p| shift_pos1(p, offset0, max_len))
            .collect();
        self.putative_lowres_conserved_disulfides
            .retain_mut(|pair| {
                let (Some(ri), Some(rj)) = (
                    shift_pos1(pair.res_i_1based, offset0, max_len),
                    shift_pos1(pair.res_j_1based, offset0, max_len),
                ) else {
                    return false;
                };
                if ri < rj {
                    pair.res_i_1based = ri;
                    pair.res_j_1based = rj;
                    true
                } else {
                    false
                }
            });
        self.rebase_cofactor_pocket_mask(offset0, max_len);
    }

    fn rebase_cofactor_pocket_mask(&mut self, offset0: usize, max_len: usize) {
        let old_mask = self.cofactor_pocket_mask.as_bool_slice();
        if old_mask.is_empty() || (offset0 == 0 && old_mask.len() == max_len) {
            return;
        }
        let mut shifted_mask = vec![false; max_len];
        for (idx, &flag) in old_mask.iter().enumerate() {
            if flag
                && let Some(dst) = idx
                    .checked_add(offset0)
                    .and_then(|q| shifted_mask.get_mut(q))
            {
                *dst = true;
            }
        }
        self.cofactor_pocket_mask = FrameMask::from_vec(shifted_mask);
    }
}

fn shift_pos1(p: ConstructPos1, offset0: usize, max_len: usize) -> Option<ConstructPos1> {
    let shifted = usize::from(p.get()).saturating_add(offset0).min(max_len);
    ConstructPos1::try_from_usize(shifted)
}

fn shift_span1(sp: ConstructSpan1, offset0: usize, max_len: usize) -> Option<ConstructSpan1> {
    let s1 = u16::try_from(
        usize::from(sp.start_1based())
            .saturating_add(offset0)
            .min(max_len),
    )
    .ok()?;
    let e1 = u16::try_from(
        usize::from(sp.end_1based())
            .saturating_add(offset0)
            .min(max_len),
    )
    .ok()?;
    ConstructSpan1::from_raw_1based(s1, e1)
}

fn rebase_surface_audit_positions(surf: &mut ChainSurfaceAuditDto, offset0: usize, max_len: usize) {
    let before_pairs = surf.disulfide_pairs.len();
    surf.disulfide_pairs.retain_mut(|pair| {
        if let (Some(ri), Some(rj)) = (
            shift_pos1(pair.res_i_1based, offset0, max_len),
            shift_pos1(pair.res_j_1based, offset0, max_len),
        ) && ri < rj
        {
            pair.res_i_1based = ri;
            pair.res_j_1based = rj;
            true
        } else {
            false
        }
    });
    let dropped_pairs = before_pairs.saturating_sub(surf.disulfide_pairs.len());
    surf.disulfide_pairs_total_count = surf
        .disulfide_pairs_total_count
        .saturating_sub(u16::try_from(dropped_pairs).unwrap_or(u16::MAX));

    let before_free = surf.exposed_free_cysteines.len();
    surf.exposed_free_cysteines.retain_mut(|cys| {
        if let Some(pos) = shift_pos1(cys.residue_1based, offset0, max_len) {
            cys.residue_1based = pos;
            true
        } else {
            false
        }
    });
    let dropped_free = before_free.saturating_sub(surf.exposed_free_cysteines.len());
    surf.exposed_free_cysteines_total_count = surf
        .exposed_free_cysteines_total_count
        .saturating_sub(u16::try_from(dropped_free).unwrap_or(u16::MAX));

    surf.metal_coordinated_residues = surf
        .metal_coordinated_residues
        .iter()
        .copied()
        .filter_map(|p| shift_pos1(p, offset0, max_len))
        .collect();
    surf.projected_domains.retain_mut(|dom| {
        if let Some(sp) = shift_span1(dom.query_span, offset0, max_len) {
            dom.query_span = sp;
            true
        } else {
            false
        }
    });
}
