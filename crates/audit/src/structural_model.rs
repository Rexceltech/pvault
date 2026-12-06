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

use crate::chain_eval::holo_propagate::{
    SecretoryRedoxContext, VerifiedHoloCofactor, VettedCofactorContactsBuf,
    VettedPrimaryMetalAtomContactsBuf, upsert_verified_holo_cofactor_span,
};
use crate::chain_eval::{
    CachedDomainEvoEntry, ChainBiologyStage1, ChainHomologyStage2, DomainCompleteness,
    DomainCoverSegment, PrecomputedChainSpine,
};
use crate::dto::{ChainSurfaceAuditDto, ConstructAuditQuery, ProjectedDomainTemplateDto};
use crate::projection::AtomConstructProjection;
use crate::surface_and_rescue::{AfdbDisorderTrack, DualTrackTemplateResolveSpec};
use pvault_3d::GlobularFoldAuthority;
use pvault_3d::math::is_finite_xyz;
use pvault_core::biophysics::SignalPeptideOverride;
use pvault_core::types::{
    CentroidCol0, ClusterId, CofactorCode, Construct, ConstructPos1, ConstructSpan1, FrameMask,
    PolypeptideSlice, Residue, StructureSource,
};
use pvault_query::reader::CladeConservationProfile;
use pvault_query::reader::search::spans1_overlap;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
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
                .then(|| q0 - seg.construct_start0);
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
    #[cfg(test)]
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
    fn shift_construct_by(&self, offset0: usize, max_len: usize) -> Self {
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
    pub(crate) direct_fes_cys_construct_indices: Vec<usize>,
    pub(crate) provenance_segments: Vec<ProjectedDomainTemplateDto>,
    pub(crate) per_res_hse: Vec<pvault_3d::ResidueSpatialHotspot>,
    pub(crate) fold_authority: GlobularFoldAuthority,
    /// Optional parallel AFDB `pLDDT` disorder overlay for experimental NMR (`res == None`),
    /// low-res cryo-EM (`> 3.20 Å`), heteromeric Assembly-1, or `NonGlobularExtended` domains
    /// (Pillar B, Piovesan et al. 2022 / Lobanov et al. 2008).
    pub(crate) afdb_disorder_track: Option<crate::surface_and_rescue::AfdbDisorderTrack>,
    /// `true` iff this domain's experimental PDB chain belongs to a heteromeric Biological
    /// Assembly 1 (`assembly1_homomer_copies < assembly1_total_chains`, `total_chains >= 2`).
    pub(crate) is_heteromeric_assembly1: bool,
}

/// Maximum experimental resolution (`<= 3.0 Å`) required before an experimental apo PDB template
/// may assert negative experimental-apo cofactor evidence (`exp_apo_negative`, PROSITE `Motif1d`
/// apo-PDB refutation, or `Geometry3d` suppression): ion-blind `> 3.0 Å` cryo-EM (e.g., `6XRE_M`
/// at `4.6 Å`) and unannotated NMR (`None`) never refute bound divalent metals (`INV-3`).
pub(crate) const EXP_APO_NEGATIVE_MAX_RESOLUTION_A: f32 = 3.0;

#[inline]
#[must_use]
pub(crate) fn is_high_res_apo_authority_resolution(res: Option<f32>) -> bool {
    res.is_some_and(|r| r.is_finite() && r > 0.0 && r <= EXP_APO_NEGATIVE_MAX_RESOLUTION_A)
}

impl ProjectedDomain3d {
    /// Returns the number of domain-local residues mapped onto modeled template atoms.
    #[must_use]
    fn mapped_residue_count(&self) -> usize {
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
    fn is_experimental_with_half_coverage(&self) -> bool {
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
    /// resolution `<= 3.0 Å` suitable for asserting negative experimental-apo cofactor evidence.
    #[inline]
    #[must_use]
    fn has_high_res_apo_resolution(&self) -> bool {
        is_high_res_apo_authority_resolution(self.template.resolved_3d.resolution_angstroms)
    }
}

/// Coordinate-invariant borrowed evolutionary view attached to an [`AdmittedDomainTemplate`]
/// (`INV-W3-UNIFIED-N1-NGE2-5`).
///
/// - On `from_primary_spine == true` (`N = 1` or Stage-A/B fallback): borrows directly from
///   `(&stage2.clade_profile, &stage2.hoisted_tuple, stage2.aligned_query_cols.as_deref())` in
///   full-construct (`0..construct_len`) coordinates with zero cloning.
/// - On `from_primary_spine == false` (`N >= 2` composite): borrows directly from the matching
///   `stage2.domain_evo_cache` entry in domain-local (`0..residue_map.domain_len()`) coordinates.
#[derive(Copy, Clone)]
pub(crate) struct DomainEvoView<'evo> {
    pub(crate) clade_profile: &'evo CladeConservationProfile,
    pub(crate) aligned_cols: Option<&'evo [Option<CentroidCol0>]>,
}

impl<'evo> DomainEvoView<'evo> {
    #[inline]
    #[must_use]
    fn from_cached(entry: &'evo CachedDomainEvoEntry) -> Self {
        Self {
            clade_profile: &entry.clade_profile,
            aligned_cols: entry.aligned_win_cols.as_deref(),
        }
    }

    #[inline]
    #[must_use]
    fn from_primary_stage2(stage2: &'evo ChainHomologyStage2) -> Option<Self> {
        let clade_profile = stage2.anchor.clade_profile()?;
        let _ = stage2.anchor.hoisted_tuple()?;
        Some(Self {
            clade_profile,
            aligned_cols: stage2.anchor.aligned_query_cols(),
        })
    }
}

/// Per-domain holo-cofactor propagation bundle resolved once in Stage 3.1 for composite
/// (`N >= 2`) domains and reused with zero recomputation in Stage 3.2 `crop_3d` and Stage 3.3
/// unified surface/rescue (`INV-W3-RW6-STAGE3-ORDER-4`, `INV-COF-SSOT-1`).
pub(crate) struct WindowHoloVetting {
    pub(crate) verified_cofactors: Vec<CofactorCode>,
    pub(crate) local_cofactor_pocket_mask: Vec<bool>,
    pub(crate) local_direct_fes_cys: Vec<usize>,
    pub(crate) construct_direct_fes_cys: Vec<usize>,
    pub(crate) construct_vetted_contacts: VettedCofactorContactsBuf,
    pub(crate) vetted_primary_metal_atom_contacts: VettedPrimaryMetalAtomContactsBuf,
    pub(crate) direct_primary_verified_cofactors: Vec<CofactorCode>,
    pub(crate) construct_verified_cofactor_spans: Vec<VerifiedHoloCofactor>,
}

/// One admitted `1..=N` 3D structural domain template produced in Stage 3.1 strictly BEFORE
/// `.pdom` backfill, Stage 3.2 `resolve_4layer_3d_soluble_core_crop`, and Stage 3.3 unified
/// surface/rescue (`INV-W3-RW6-STAGE3-ORDER-4`, `INV-W3-UNIFIED-N1-NGE2-5`).
pub(crate) struct AdmittedDomainTemplate<'evo> {
    pub(crate) topology: DomainTopologySpan,
    pub(crate) residue_map: DomainResidueMap,
    pub(crate) p3d: Arc<PrecomputedCluster3d>,
    pub(crate) afdb_disorder_track: Option<AfdbDisorderTrack>,
    pub(crate) proj: AtomConstructProjection,
    pub(crate) provenance_segments: Vec<ProjectedDomainTemplateDto>,
    pub(crate) evo: Option<DomainEvoView<'evo>>,
    pub(crate) holo: Option<WindowHoloVetting>,
    pub(crate) from_primary_spine: bool,
    pub(crate) surface_eligible: bool,
}

impl AdmittedDomainTemplate<'_> {
    #[must_use]
    fn total_mapped_residues(&self) -> usize {
        self.provenance_segments
            .iter()
            .map(|s| usize::from(s.mapped_residues))
            .sum()
    }

    /// Returns `true` iff `admitted` represents a multi-domain composite admission (`N >= 2`
    /// independent per-domain templates superseding any single-template spine).
    #[inline]
    #[must_use]
    pub(crate) fn is_composite_admitted(admitted: &[Self]) -> bool {
        admitted.len() >= 2 && !admitted[0].from_primary_spine
    }
}

/// Unified Stage 3 structural model owning `0..=N` [`ProjectedDomain3d`] entries and all derived
/// chain-level 3D surface, cofactor, redox-occupancy, canonical `resolved_3d_mask`, and coverage
/// products.
///
/// Consumed uniformly by surface/cysteine auditing, `chain_eval/motifs.rs` (eliminating superseded
/// primary-spine leaks on composite chains), PROSS/SERp rescue, Stage 3.1 `.pdom` backfill,
/// Stage 3.2 `crop_3d`, posterior SP-Cys calibration, and bifurcated `CargoToExpressedFrame`
/// rebasing.
#[derive(Default)]
pub(crate) struct ChainStructuralModel {
    pub(crate) primary_template: Option<Arc<PrecomputedCluster3d>>,
    pub(crate) domains: Vec<ProjectedDomain3d>,
    /// Canonical `construct_len`-element bitmask where bit `q0` is `true` iff `q0` maps to a
    /// modeled 3D atom in any **surface-eligible primary admitted template** (`RW-6`,
    /// `INV-W3-RW6-STAGE3-ORDER-4`). Explicitly excludes `afdb_disorder_track` to preserve
    /// mature-experimental-PDB vs full-length-AFDB signal-peptide Cys calibration.
    pub(crate) resolved_3d_mask: FrameMask<Construct>,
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
    /// `true` iff the authoritative 3D structural model provides full (`>= 70%`) experimental PDB
    /// coverage without requiring `resolution_angstroms.is_some()` (preserving NMR parity).
    pub(crate) has_full_cov_exp_pdb: bool,
    /// `true` iff `has_full_cov_exp_pdb` holds AND every resolved experimental domain template has
    /// finite resolution `<= 3.0 Å` (gating `exp_apo_negative`, PROSITE `Motif1d` apo-PDB
    /// refutation, and `Geometry3d` structural metal suppression; `INV-3`).
    pub(crate) has_full_cov_resolved_exp_pdb: bool,
    pub(crate) domain_completeness: DomainCompleteness,
    /// Closed Stage-3 3D structural regime finalized once after Stage 3.3 (`INV-AUDIT-STAGE-SSOT-4`).
    pub(crate) structural_regime: crate::chain_eval::Structural3dRegime,
    /// Flat 1D per-residue 3D site context track (`1` entry per construct residue, zero nested
    /// allocations) driving `RM-171` compact `site` annotation (`INV-AUDIT-STAGE-SSOT-3`).
    pub(crate) site_track: pvault_core::epistasis::PerResidue3dSiteTrack,
    pub(crate) raw_non_titratable_cys_masked: u16,
    /// Per-domain low-resolution (`> 3.50 Å`) sidechain trust summary (`INV-W3-5`, Pintilie et al. 2020).
    pub(crate) sidechain_resolution_trust: crate::chain_eval::SidechainResolutionTrust,
    /// Count of modeled free cysteines on guarded `> 3.50 Å` domains whose exposed-vs-buried
    /// classification was abstained (preserved for `INV-1B-5` secreted odd-Cys parity).
    pub(crate) abstained_low_res_free_cys_count: u16,
    /// Worst guarded low-resolution experimental template resolution in hundredths of an Ångström
    /// (`> 350`), used strictly for `SURFACE_3D_SKIPPED` diagnostic reporting.
    pub(crate) guarded_low_res_max_a_x100: Option<core::num::NonZeroU16>,
}

impl ChainStructuralModel {
    /// Selects the highest-mapped constituent domain template from `domains`
    /// (`INV-PR1-STRUCTURAL-MODEL-SSOT-3`).
    #[must_use]
    pub(crate) fn select_primary_domain_template(
        domains: &[ProjectedDomain3d],
    ) -> Option<Arc<PrecomputedCluster3d>> {
        domains
            .iter()
            .max_by_key(|d| d.mapped_residue_count())
            .map(|d| Arc::clone(&d.template))
    }

    /// Returns the authoritative primary 3D template owned by this structural model
    /// (`primary_template`, falling back to the highest-mapped constituent domain template on
    /// composite chains, `INV-PR1-STRUCTURAL-MODEL-SSOT-3`).
    #[must_use]
    pub(crate) fn primary_template(&self) -> Option<Arc<PrecomputedCluster3d>> {
        self.primary_template
            .clone()
            .or_else(|| Self::select_primary_domain_template(&self.domains))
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

    /// Computes `(has_full_cov_exp_pdb, has_full_cov_resolved_exp_pdb)` for a single resolved
    /// template with `mapped` aligned residues over `construct_len` (`>= 70%` experimental PDB
    /// coverage, with `resolution_angstroms.is_some()` tracked separately for NMR parity).
    #[must_use]
    pub(crate) fn compute_single_template_experimental_coverage_flags(
        p3d: &PrecomputedCluster3d,
        mapped: usize,
        construct_len: usize,
    ) -> (bool, bool) {
        if construct_len == 0
            || !p3d
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
        {
            return (false, false);
        }
        let full_cov = mapped.saturating_mul(10) >= construct_len.saturating_mul(7);
        (
            full_cov,
            full_cov && is_high_res_apo_authority_resolution(p3d.resolved_3d.resolution_angstroms),
        )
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
            return Self::compute_single_template_experimental_coverage_flags(
                &d.template,
                d.mapped_residue_count(),
                construct_len,
            );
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
                .all(ProjectedDomain3d::has_high_res_apo_resolution);
        (full_cov, all_resolved)
    }

    /// Computes the canonical `construct_len`-element primary-template `resolved_3d_mask` directly
    /// from Stage 3.1 admitted domains (`RW-6`, `INV-W3-RW6-STAGE3-ORDER-4`).
    ///
    /// Bit `q0` is `true` iff ANY **surface-eligible** admitted domain maps its local coordinate
    /// onto a modeled 3D atom in its primary template (`dom.proj.construct_to_atom_usize(local_q0)`).
    /// Explicitly excludes `dom.afdb_disorder_track` so mature-experimental-PDB + full-length-AFDB
    /// secreted precursors preserve exact unmodeled signal-peptide Cys calibration.
    #[must_use]
    pub(crate) fn compute_resolved_3d_mask(
        admitted: &[AdmittedDomainTemplate<'_>],
        construct_len: usize,
    ) -> FrameMask<Construct> {
        let mut mask = vec![false; construct_len];
        for dom in admitted {
            if !dom.surface_eligible {
                continue;
            }
            for seg in dom.residue_map.segments() {
                for rel in 0..seg.len {
                    let local_q0 = seg.local_start0 + rel;
                    if dom.proj.construct_to_atom_usize(local_q0).is_some()
                        && let Some(slot) = mask.get_mut(seg.construct_start0 + rel)
                    {
                        *slot = true;
                    }
                }
            }
        }
        FrameMask::from_vec(mask)
    }

    /// Reconciles `surface_audit.template_coverage_pct` strictly on the full expressed-construct
    /// denominator (`0..expressed_len`) and populates `surface_audit.cargo_template_coverage_pct`
    /// strictly intersected with `cargo_span_opt` when `0 < cargo_len < expressed_len` and cargo
    /// coverage differs from expressed coverage (`INV-W1-COVERAGE-FRAME-5`).
    pub(crate) fn reconcile_surface_template_coverage_for_spans(
        &mut self,
        expressed_len: usize,
        cargo_span_opt: Option<ConstructSpan1>,
    ) {
        let Some(ref mut surf) = self.surface_audit else {
            return;
        };
        if surf.template_coverage_pct.is_none() || expressed_len == 0 || self.domains.is_empty() {
            surf.cargo_template_coverage_pct = None;
            return;
        }
        let mut mapped = vec![false; expressed_len];
        for dom in &self.domains {
            for seg in dom.residue_map.segments() {
                for rel in 0..seg.len {
                    let q0 = seg.construct_start0 + rel;
                    if q0 >= expressed_len || mapped[q0] {
                        continue;
                    }
                    let local_q0 = seg.local_start0 + rel;
                    if dom.projection.construct_to_atom_usize(local_q0).is_some() {
                        mapped[q0] = true;
                    }
                }
            }
        }
        let mapped_expressed = mapped.iter().filter(|&&m| m).count();
        let expressed_pct = u8::try_from(
            mapped_expressed
                .saturating_mul(100)
                .checked_div(expressed_len)
                .unwrap_or(0)
                .min(100),
        )
        .unwrap_or(100);
        surf.template_coverage_pct = Some(expressed_pct);
        surf.cargo_template_coverage_pct = cargo_span_opt.and_then(|sp| {
            let s0 = usize::from(sp.start_1based().saturating_sub(1)).min(expressed_len);
            let e0 = usize::from(sp.end_1based()).min(expressed_len);
            let cargo_len = e0.saturating_sub(s0);
            if cargo_len == 0 || cargo_len >= expressed_len {
                return None;
            }
            let mapped_cargo = mapped[s0..e0].iter().filter(|&&m| m).count();
            let cargo_pct = u8::try_from(
                mapped_cargo
                    .saturating_mul(100)
                    .checked_div(cargo_len)
                    .unwrap_or(0)
                    .min(100),
            )
            .unwrap_or(100);
            (cargo_pct != expressed_pct).then_some(cargo_pct)
        });
    }

    /// Shifts all construct-frame coordinates inside `self` forward by `offset0` clamped to
    /// `max_len` during bifurcated `CargoToExpressedFrame` rebasing, and resizes/pads
    /// `cofactor_pocket_mask` and `resolved_3d_mask` to `max_len` even when `offset0 == 0`
    /// (C-terminal built-in fusions, `INV-PR1-STRUCTURAL-MODEL-SSOT-3`, `INV-W3-RW6-STAGE3-ORDER-4`,
    /// `INV-W1-COVERAGE-FRAME-5`).
    pub(crate) fn rebase_construct_positions(&mut self, offset0: usize, max_len: usize) {
        if offset0 == 0 {
            rebase_construct_frame_mask(&mut self.cofactor_pocket_mask, 0, max_len);
            rebase_construct_frame_mask(&mut self.resolved_3d_mask, 0, max_len);
            rebase_site_track(&mut self.site_track, 0, max_len);
            self.reconcile_surface_template_coverage_for_spans(max_len, None);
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
            for q0 in &mut dom.direct_fes_cys_construct_indices {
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
        rebase_construct_frame_mask(&mut self.cofactor_pocket_mask, offset0, max_len);
        rebase_construct_frame_mask(&mut self.resolved_3d_mask, offset0, max_len);
        rebase_site_track(&mut self.site_track, offset0, max_len);
        self.reconcile_surface_template_coverage_for_spans(max_len, None);
    }

    /// Computes factual 1-based closed expressed-construct spans absent from resolved 3D coordinates
    /// (for experimental domains) or absent / low-`pLDDT` disordered (for predicted domains and
    /// Pillar B AFDB disorder overlays on NMR / `> 3.20 Å` cryo-EM / heteromer / non-globular
    /// experimental domains), unioning coverage across all projected domains (`INV-1`, `INV-2`,
    /// Piovesan et al. 2022, Lobanov et al. 2008).
    ///
    /// Returns an empty `Vec` when `seq_len == 0` or no 3D domain is resolved (`surface_audit.is_none()`
    /// or `domains.is_empty()`), never falling back to 1D disorder guesses.
    #[must_use]
    pub(crate) fn compute_unmodeled_3d_spans(&self, seq_len: usize) -> Vec<ConstructSpan1> {
        if seq_len == 0 || self.domains.is_empty() || self.surface_audit.is_none() {
            return Vec::new();
        }
        let mut modeled = vec![false; seq_len];
        for dom in &self.domains {
            mark_domain_modeled_residues(dom, &mut modeled);
        }
        merge_unmodeled_mask_to_spans1(&modeled)
    }
}

/// Experimental resolution cutoff (`3.20 Å`) above which (or when NMR `None`) Pillar B cross-checks
/// `afdb_disorder_track` for intrinsically disordered residues (`INV-W3-5`).
const AFDB_DISORDER_OVERLAY_EXP_RES_A: f32 = 3.20;
/// Canonical `AlphaFold2` very-low-confidence disorder cutoff (`pLDDT < 50`, Jumper et al. 2021)
/// for compact globular folds (`GlobularCompact`).
const PLDDT_MODELED_FLOOR_GLOBULAR: u8 = 50;
/// `AlphaFold2` confident-fold cutoff (`pLDDT < 70`, Piovesan et al. 2022 *Protein Sci.*) applied
/// strictly on `NonGlobularExtended` chains lacking a compact tertiary core (Lobanov et al. 2008),
/// capturing micelle-/partner-induced α-helices and flexible IDR tails without false positives on
/// globular loops.
const PLDDT_MODELED_FLOOR_NON_GLOBULAR: u8 = 70;

fn mark_domain_modeled_residues(dom: &ProjectedDomain3d, modeled: &mut [bool]) {
    let seq_len = modeled.len();
    let is_experimental = dom
        .template
        .resolved_3d
        .structure_source
        .is_some_and(StructureSource::is_experimental);
    let primary_fold_authority = classify_3d_fold_authority(&dom.template);
    let quality = dom.template.quality_track();
    let atoms0 = &dom.template.atoms0;
    let pred_floor = if primary_fold_authority == GlobularFoldAuthority::NonGlobularExtended {
        PLDDT_MODELED_FLOOR_NON_GLOBULAR
    } else {
        PLDDT_MODELED_FLOOR_GLOBULAR
    };
    let afdb_overlay = if is_experimental {
        dom.afdb_disorder_track.as_ref().and_then(|track| {
            let exp_res = dom.template.resolved_3d.resolution_angstroms;
            let is_nmr_or_low_res = exp_res
                .is_none_or(|r| !r.is_finite() || r <= 0.0 || r > AFDB_DISORDER_OVERLAY_EXP_RES_A);
            let afdb_fold = classify_3d_fold_authority(&track.p3d);
            let needs_overlay = is_nmr_or_low_res
                || dom.is_heteromeric_assembly1
                || primary_fold_authority == GlobularFoldAuthority::NonGlobularExtended
                || afdb_fold == GlobularFoldAuthority::NonGlobularExtended;
            if !needs_overlay {
                return None;
            }
            let overlay_floor = if afdb_fold == GlobularFoldAuthority::NonGlobularExtended {
                PLDDT_MODELED_FLOOR_NON_GLOBULAR
            } else {
                PLDDT_MODELED_FLOOR_GLOBULAR
            };
            Some((track, track.p3d.quality_track(), overlay_floor))
        })
    } else {
        None
    };

    for seg in dom.residue_map.segments() {
        for rel in 0..seg.len {
            let q0 = seg.construct_start0 + rel;
            if q0 >= seq_len || modeled[q0] {
                continue;
            }
            let local_q0 = seg.local_start0 + rel;
            let Some(a_idx) = dom.projection.construct_to_atom_usize(local_q0) else {
                continue;
            };
            let Some(atom) = atoms0.get(a_idx) else {
                continue;
            };
            if !is_finite_xyz(atom.ca) {
                continue;
            }
            let is_modeled = if is_experimental {
                if let Some((afdb_track, afdb_quality, overlay_floor)) = afdb_overlay {
                    afdb_track
                        .projection
                        .construct_to_atom_usize(local_q0)
                        .is_none_or(|afdb_a_idx| {
                            is_predicted_atom_modeled_with_floor(
                                afdb_quality,
                                afdb_a_idx,
                                overlay_floor,
                            )
                        })
                } else {
                    true
                }
            } else {
                is_predicted_atom_modeled_with_floor(quality, a_idx, pred_floor)
            };
            if is_modeled {
                modeled[q0] = true;
            }
        }
    }
}

/// Checks whether a predicted atom meets `plddt >= min_plddt` (`50` on compact globular folds per
/// Jumper et al. 2021; `70` on `NonGlobularExtended` chains per Piovesan et al. 2022).
/// `UNANNOTATED_PLDDT_SENTINEL` (`> 100`), truncated `quality_q`, and `Unannotated` are treated
/// as coordinate-present modeled (`INV-2`).
#[inline]
#[must_use]
fn is_predicted_atom_modeled_with_floor(
    quality: pvault_3d::PerResidue3dQuality<'_>,
    a_idx: usize,
    min_plddt: u8,
) -> bool {
    match quality {
        pvault_3d::PerResidue3dQuality::PredictedPlddt(q) => q
            .get(a_idx)
            .and_then(|&raw| pvault_core::types::decode_predicted_plddt_q(raw))
            .is_none_or(|plddt| plddt >= min_plddt),
        pvault_3d::PerResidue3dQuality::Unannotated
        | pvault_3d::PerResidue3dQuality::ExperimentalHalfBFactor(_) => true,
    }
}

/// Merges contiguous `false` runs in `modeled` into strictly sorted, disjoint, non-adjacent
/// 1-based closed [`ConstructSpan1`] intervals bounded within `1..=modeled.len()`.
#[must_use]
fn merge_unmodeled_mask_to_spans1(modeled: &[bool]) -> Vec<ConstructSpan1> {
    let mut spans = Vec::new();
    let mut idx = 0usize;
    let len = modeled.len();
    while idx < len {
        if modeled[idx] {
            idx += 1;
            continue;
        }
        let start0 = idx;
        while idx < len && !modeled[idx] {
            idx += 1;
        }
        if let (Ok(s1), Ok(e1)) = (u16::try_from(start0 + 1), u16::try_from(idx))
            && let Some(span) = ConstructSpan1::from_raw_1based(s1, e1)
        {
            spans.push(span);
        }
    }
    spans
}

/// Classifies the 3D tertiary packing authority (`GlobularCompact` vs. `NonGlobularExtended`)
/// for a precomputed 3D template via its request-scoped memoized `disorder_contacts()`.
#[inline]
#[must_use]
pub(crate) fn classify_3d_fold_authority(p3d_ctx: &PrecomputedCluster3d) -> GlobularFoldAuthority {
    p3d_ctx.disorder_contacts().fold_authority
}

fn rebase_site_track(
    track: &mut pvault_core::epistasis::PerResidue3dSiteTrack,
    offset0: usize,
    max_len: usize,
) {
    if track.entries.is_empty() || (offset0 == 0 && track.entries.len() == max_len) {
        return;
    }
    let mut shifted = vec![pvault_core::epistasis::Residue3dSiteEntry::default(); max_len];
    for (idx, entry) in track.entries.iter().copied().enumerate() {
        let dst = idx.saturating_add(offset0);
        if dst < max_len {
            shifted[dst] = entry;
        }
    }
    track.entries = shifted;
}

fn rebase_construct_frame_mask(mask: &mut FrameMask<Construct>, offset0: usize, max_len: usize) {
    let old_mask = mask.as_bool_slice();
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
    *mask = FrameMask::from_vec(shifted_mask);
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

// ============================================================================
// Stage 3.1: Unified `0..=N` 3D Domain Admission & Per-Domain Holo Vetting
// ============================================================================

const MIN_COMPOSITE_DOMAIN_LEN: usize = 30;
const MIN_COMPOSITE_DOMAIN_IDENTITY_PCT: u8 = 40;
/// Stage A fast-skip per-domain identity floor (`>= 85%`): intact multi-domain templates covering
/// every `>= 30 aa` domain at `>= 50%` coverage AND `>= 85%` 1D identity skip composite 3D with
/// zero overhead.
const STAGE_A_PRIMARY_SKIP_MIN_ID_PCT: usize = 85;
/// Minimum experimental identity percentage below which multi-domain composite 3D runs a bounded
/// `.p3d.p1d` sequence search fallback alongside the cluster-linked `.p3djoin` template
/// (`INV-S1B-COMPOSITE-HOLO-TIER-6`).
const COMPOSITE_P1D_FALLBACK_IDENTITY_FLOOR_PCT: u8 = 85;

type AdmittedWindowMatch = (
    Arc<PrecomputedCluster3d>,
    Option<AfdbDisorderTrack>,
    AtomConstructProjection,
    Vec<ProjectedDomainTemplateDto>,
);

#[inline]
fn is_same_p3d_template(a: &Arc<PrecomputedCluster3d>, b: &Arc<PrecomputedCluster3d>) -> bool {
    Arc::ptr_eq(a, b)
        || (a.resolved_3d.primary_accession.is_some()
            && a.resolved_3d.primary_accession == b.resolved_3d.primary_accession
            && a.resolved_3d.structure_source == b.resolved_3d.structure_source
            && a.atoms0.len() == b.atoms0.len())
}

/// Validates and projects a candidate predicted `PredictedPlddt` template onto `win_slice` as an
/// [`AfdbDisorderTrack`], rejecting unmodeled/poly-ALA (`INV-W4C-POLYALA-ENTROPY-4`),
/// experimental, or unannotated models and enforcing `meets_afdb_disorder_gate`.
fn try_as_window_afdb_disorder_track(
    p3d: Arc<PrecomputedCluster3d>,
    existing_proj: Option<AtomConstructProjection>,
    win_slice: &[Residue],
) -> Option<AfdbDisorderTrack> {
    let p3d_ref = p3d.as_ref();
    if crate::chain_eval::frames::is_unmodeled_or_low_complexity_p3d_template(p3d_ref)
        || p3d_ref
            .resolved_3d
            .structure_source
            .is_some_and(StructureSource::is_experimental)
        || !matches!(
            p3d_ref.quality_track(),
            pvault_3d::PerResidue3dQuality::PredictedPlddt(_)
        )
    {
        return None;
    }
    let projection = existing_proj
        .unwrap_or_else(|| AtomConstructProjection::<Construct>::build(p3d_ref, win_slice));
    let cov =
        projection.projected_identity_and_coverage(p3d_ref.active_3d_residues(), win_slice, 0);
    cov.meets_afdb_disorder_gate(win_slice.len())
        .then_some(AfdbDisorderTrack { p3d, projection })
}

#[derive(Copy, Clone)]
struct PrimaryDomainCoverage {
    mapped: usize,
    exact: usize,
    dom_len: usize,
}

impl PrimaryDomainCoverage {
    fn compute(
        primary: &PrecomputedCluster3d,
        proj: &AtomConstructProjection,
        construct_residues: &[Residue],
        residue_map: &DomainResidueMap,
    ) -> Self {
        let template_res = primary.active_3d_residues();
        let mut mapped = 0usize;
        let mut exact = 0usize;
        for seg in residue_map.segments() {
            for rel in 0..seg.len {
                let q0 = seg.construct_start0 + rel;
                if let Some(a_idx) = proj.construct_to_atom_usize(q0)
                    && let Some(&t_res) = template_res.get(a_idx)
                    && let Some(&q_res) = construct_residues.get(q0)
                {
                    mapped += 1;
                    if t_res == q_res {
                        exact += 1;
                    }
                }
            }
        }
        Self {
            mapped,
            exact,
            dom_len: residue_map.domain_len(),
        }
    }

    #[inline]
    fn meets_coverage_and_identity(self, min_id_pct: usize) -> bool {
        self.mapped >= MIN_COMPOSITE_DOMAIN_LEN
            && self.mapped.saturating_mul(2) >= self.dom_len
            && self.exact.saturating_mul(100) >= self.mapped.saturating_mul(min_id_pct)
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "percentages are bounded in 0..=100 fitting losslessly in u8"
    )]
    fn pct_id_1d(self) -> u8 {
        self.exact
            .saturating_mul(100)
            .checked_div(self.mapped)
            .map_or(0, |v| v.min(100) as u8)
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "percentages are bounded in 0..=100 fitting losslessly in u8"
    )]
    fn effective_cov_pct(self) -> u8 {
        self.mapped
            .saturating_mul(100)
            .checked_div(self.dom_len)
            .map_or(0, |v| v.min(100) as u8)
    }
}

/// Stage A fast-skip predicate: returns `true` iff `spine.pre_resolved_3d` validly covers EVERY
/// eligible (`>= 30 aa`) domain at `>= 50%` mapped coverage (`>= 30 aa`) AND `>= min_id_pct%`
/// per-domain 1D identity.
fn primary_template_covers_all_domains_with_min_id(
    spine: &PrecomputedChainSpine,
    construct_residues: &[Residue],
    segments: &[DomainCoverSegment<'_>],
    min_id_pct: usize,
) -> bool {
    let (Some(primary), Some(proj)) = (
        spine.pre_resolved_3d.as_deref(),
        spine.core.projection.as_ref(),
    ) else {
        return false;
    };
    let mut eligible = 0usize;
    for seg in segments {
        if seg.residue_map.domain_len() < MIN_COMPOSITE_DOMAIN_LEN {
            continue;
        }
        eligible += 1;
        let cov =
            PrimaryDomainCoverage::compute(primary, proj, construct_residues, &seg.residue_map);
        if !cov.meets_coverage_and_identity(min_id_pct) {
            return false;
        }
    }
    eligible > 0
}

fn template_rank_key_for_domain(
    p3d: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    win_slice: &[Residue],
    policy: Option<pvault_query::service::structure3d::TemplateRankingPolicy<'_>>,
) -> pvault_query::service::structure3d::TemplateRankKey {
    let cov = proj.projected_identity_and_coverage(p3d.active_3d_residues(), win_slice, 0);
    let is_exp = p3d
        .resolved_3d
        .structure_source
        .is_some_and(StructureSource::is_experimental);
    let cov_target_pct = if p3d.atoms0.is_empty() {
        0
    } else {
        u8::try_from((cov.aligned_pairs.saturating_mul(100) / p3d.atoms0.len()).min(100))
            .unwrap_or(100)
    };
    let pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault { chain_id } =
        p3d.resolved_3d.source;
    pvault_query::service::structure3d::TemplateRankKey::from_precomputed_3d(
        p3d,
        cov.pct_id_1d,
        u16::try_from(cov.aligned_pairs).unwrap_or(u16::MAX),
        cov.effective_cov_pct(is_exp),
        cov_target_pct,
    )
    .with_optional_ranking_policy(chain_id, policy)
}

/// Stage B non-circular dominance check (reflexive + dimensionally homogeneous): when
/// `spine.pre_resolved_3d` already covers all eligible domains at `>= 40%` id and `>= 50%`
/// coverage, admit composite 3D iff it strictly improves `TemplateRankKey` on at least one domain
/// with zero `TemplateRankKey` regression on any other domain.
fn composite_dominates_primary_40_to_84(
    spine: &PrecomputedChainSpine,
    construct_residues: &[Residue],
    admitted: &[AdmittedDomainTemplate<'_>],
    policy: Option<pvault_query::service::structure3d::TemplateRankingPolicy<'_>>,
) -> bool {
    let (Some(primary_arc), Some(primary_proj)) = (
        spine.pre_resolved_3d.as_ref(),
        spine.core.projection.as_ref(),
    ) else {
        return true;
    };
    let primary = primary_arc.as_ref();
    let pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
        chain_id: primary_cid,
    } = primary.resolved_3d.source;
    let primary_total_mapped = (0..construct_residues.len())
        .filter(|&q0| primary_proj.construct_to_atom_usize(q0).is_some())
        .count();
    let primary_cov_target_pct = if primary.atoms0.is_empty() {
        0
    } else {
        u8::try_from((primary_total_mapped.saturating_mul(100) / primary.atoms0.len()).min(100))
            .unwrap_or(100)
    };

    let mut strictly_better = false;
    for dom in admitted {
        if is_same_p3d_template(&dom.p3d, primary_arc) {
            continue;
        }
        let win_res = dom.residue_map.extract_residues(construct_residues);
        let cand_key = template_rank_key_for_domain(&dom.p3d, &dom.proj, &win_res, policy);
        let prim_cov = PrimaryDomainCoverage::compute(
            primary,
            primary_proj,
            construct_residues,
            &dom.residue_map,
        );
        let prim_key = pvault_query::service::structure3d::TemplateRankKey::from_precomputed_3d(
            primary,
            prim_cov.pct_id_1d(),
            u16::try_from(prim_cov.mapped).unwrap_or(u16::MAX),
            prim_cov.effective_cov_pct(),
            primary_cov_target_pct,
        )
        .with_optional_ranking_policy(primary_cid, policy);
        match cand_key.cmp(&prim_key) {
            std::cmp::Ordering::Greater => return false,
            std::cmp::Ordering::Less => strictly_better = true,
            std::cmp::Ordering::Equal => {}
        }
    }
    strictly_better
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "identity_pct is bounded to 0..=100 and mapped_residues <= MAX_AUDIT_RESIDUES (16,384 <= u16::MAX)"
)]
fn evaluate_window_template_admission(
    p3d: &PrecomputedCluster3d,
    win_slice: &[Residue],
    residue_map: &DomainResidueMap,
) -> Option<(AtomConstructProjection, Vec<ProjectedDomainTemplateDto>)> {
    let win_len = win_slice.len();
    if win_len < MIN_COMPOSITE_DOMAIN_LEN || residue_map.domain_len() != win_len {
        return None;
    }
    let proj = AtomConstructProjection::build(p3d, win_slice);
    let template_res = p3d.active_3d_residues();
    let mut total_mapped = 0usize;
    let mut total_exact = 0usize;
    for (q_idx, &q_res) in win_slice.iter().enumerate() {
        if let Some(a_idx) = proj.construct_to_atom_usize(q_idx)
            && let Some(&t_res) = template_res.get(a_idx)
        {
            total_mapped += 1;
            if t_res == q_res {
                total_exact += 1;
            }
        }
    }
    if total_mapped < MIN_COMPOSITE_DOMAIN_LEN || total_mapped * 2 < win_len {
        return None;
    }
    let overall_identity_pct = ((total_exact * 100) / total_mapped).min(100) as u8;
    if overall_identity_pct < MIN_COMPOSITE_DOMAIN_IDENTITY_PCT {
        return None;
    }

    let template_accession = p3d
        .resolved_3d
        .primary_accession
        .clone()
        .unwrap_or_else(|| "unknown".to_owned());
    let template_source = p3d.resolved_3d.structure_source;
    let mut provenance_segments = Vec::with_capacity(residue_map.segments().len());

    // Tight 3D-mapped construct bounds per constituent segment (`INV-W4A-9`, `RW-4`): excludes
    // `±4 aa` window flank slack AND keeps discontinuous domain segments strictly non-overlapping.
    for seg in residue_map.segments() {
        let mut seg_mapped = 0usize;
        let mut seg_exact = 0usize;
        let mut first_rel: Option<usize> = None;
        let mut last_rel: usize = 0;
        for rel in 0..seg.len {
            let local_q = seg.local_start0 + rel;
            if let Some(a_idx) = proj.construct_to_atom_usize(local_q)
                && let Some(&t_res) = template_res.get(a_idx)
                && let Some(&q_res) = win_slice.get(local_q)
            {
                seg_mapped += 1;
                if t_res == q_res {
                    seg_exact += 1;
                }
                first_rel.get_or_insert(rel);
                last_rel = rel;
            }
        }
        let Some(f_rel) = first_rel else {
            continue;
        };
        let span_s1 =
            u16::try_from(seg.construct_start0.saturating_add(f_rel).saturating_add(1)).ok()?;
        let span_e1 = u16::try_from(
            seg.construct_start0
                .saturating_add(last_rel)
                .saturating_add(1),
        )
        .ok()?;
        let Some(query_span) = ConstructSpan1::from_raw_1based(span_s1, span_e1) else {
            continue;
        };
        let seg_identity_pct = ((seg_exact * 100) / seg_mapped).min(100) as u8;
        provenance_segments.push(ProjectedDomainTemplateDto {
            query_span,
            template_accession: template_accession.clone(),
            template_source,
            identity_pct: seg_identity_pct,
            mapped_residues: seg_mapped.min(usize::from(u16::MAX)) as u16,
        });
    }
    if provenance_segments.is_empty() {
        return None;
    }
    Some((proj, provenance_segments))
}

#[inline]
fn needs_composite_p1d_fallback(admitted: Option<&AdmittedWindowMatch>) -> bool {
    match admitted {
        None => true,
        Some((_, _, _, segs)) => {
            let Some(first) = segs.first() else {
                return true;
            };
            let is_exp = first
                .template_source
                .is_some_and(StructureSource::is_experimental);
            let total_mapped: usize = segs.iter().map(|s| usize::from(s.mapped_residues)).sum();
            let weighted_sum: usize = segs
                .iter()
                .map(|s| usize::from(s.identity_pct) * usize::from(s.mapped_residues))
                .sum();
            let weighted_id = weighted_sum.checked_div(total_mapped).unwrap_or(0);
            !is_exp || weighted_id < usize::from(COMPOSITE_P1D_FALLBACK_IDENTITY_FLOOR_PCT)
        }
    }
}

fn select_better_window_match(
    cluster: Option<AdmittedWindowMatch>,
    p1d: Option<AdmittedWindowMatch>,
    win_slice: &[Residue],
    policy: Option<pvault_query::service::structure3d::TemplateRankingPolicy<'_>>,
) -> Option<AdmittedWindowMatch> {
    match (cluster, p1d) {
        (None, rhs) => rhs,
        (lhs, None) => lhs,
        (Some(c), Some(mut p)) => {
            if template_rank_key_for_domain(&p.0, &p.2, win_slice, policy)
                < template_rank_key_for_domain(&c.0, &c.2, win_slice, policy)
            {
                if p.1.is_none()
                    && p.0
                        .resolved_3d
                        .structure_source
                        .is_some_and(StructureSource::is_experimental)
                {
                    p.1 = c
                        .1
                        .or_else(|| try_as_window_afdb_disorder_track(c.0, Some(c.2), win_slice));
                }
                Some(p)
            } else {
                Some(c)
            }
        }
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_window_dual_track_match(
        self,
        win_slice: &[Residue],
        residue_map: &DomainResidueMap,
        target_cid: Option<ClusterId>,
        structural_hits: &[pvault_storage::p3d::P3dStructuralSearchHitDto],
        monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference,
    ) -> Option<AdmittedWindowMatch> {
        let resolved =
            self.resolve_primary_and_disorder_3d_templates(&DualTrackTemplateResolveSpec {
                header: "",
                construct_slice: PolypeptideSlice::cropped(win_slice),
                sp_override: SignalPeptideOverride::curated_flag(false),
                leading_trim: pvault_query::service::colabfold::NeoNTermTrimProbe::None,
                target_cid,
                exact_member_anchor: None,
                structural_hits,
                monomer_pref,
            });
        let arc_p3d = resolved.primary_3d?;
        let (proj, provenance_segments) =
            evaluate_window_template_admission(&arc_p3d, win_slice, residue_map)?;
        Some((
            arc_p3d,
            resolved.afdb_disorder_track,
            proj,
            provenance_segments,
        ))
    }

    pub(crate) fn resolve_window_best_match(
        self,
        win_slice: &[Residue],
        residue_map: &DomainResidueMap,
        cluster_id: ClusterId,
        spine: &PrecomputedChainSpine,
        monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference,
    ) -> Option<AdmittedWindowMatch> {
        let mut admitted_match = self.resolve_window_dual_track_match(
            win_slice,
            residue_map,
            Some(cluster_id),
            &[],
            monomer_pref,
        );
        if needs_composite_p1d_fallback(admitted_match.as_ref())
            && self.structure_vault().is_some()
            && let Ok(p1d_hits) = self.search_3di_homologs(
                pvault_storage::p3d::P3dStructuralQueryInput::BySequenceOnly {
                    residues: win_slice,
                },
                0,
                std::num::NonZeroU32::MIN.saturating_add(7),
            )
            && !p1d_hits.is_empty()
        {
            let p1d_match = self.resolve_window_dual_track_match(
                win_slice,
                residue_map,
                None,
                &p1d_hits,
                monomer_pref,
            );
            let policy = self.template_ranking_policy(monomer_pref);
            admitted_match =
                select_better_window_match(admitted_match, p1d_match, win_slice, policy);
        }
        if admitted_match.is_none()
            && let Some(primary) = spine.pre_resolved_3d.as_ref()
            && !crate::chain_eval::frames::is_unmodeled_or_low_complexity_p3d_template(primary)
            && let Some((proj, provenance_segments)) =
                evaluate_window_template_admission(primary, win_slice, residue_map)
        {
            let afdb_disorder_track = spine.core.afdb_disorder_track.as_ref().and_then(|t| {
                try_as_window_afdb_disorder_track(Arc::clone(&t.p3d), None, win_slice)
            });
            admitted_match = Some((
                Arc::clone(primary),
                afdb_disorder_track,
                proj,
                provenance_segments,
            ));
        }
        admitted_match
    }

    /// Resolves per-domain holo-cofactor vetting once in Stage 3.1 for a composite domain
    /// (`N >= 2`), translating contacts and spans into full-construct coordinates (`full_len`) so
    /// Stage 3.2 `crop_3d` and Stage 3.3 surface/rescue reuse them with zero recomputation.
    pub(crate) fn resolve_window_holo_vetting(
        self,
        p3d: &PrecomputedCluster3d,
        win_slice: &[Residue],
        residue_map: &DomainResidueMap,
        full_len: usize,
        parent_redox_ctx: SecretoryRedoxContext,
    ) -> WindowHoloVetting {
        let holo =
            self.resolve_validated_chain_holo_cofactors(win_slice, Some(p3d), parent_redox_ctx);
        let mut construct_verified_cofactor_spans =
            Vec::with_capacity(holo.verified_cofactor_spans.len());
        for entry in holo.verified_cofactor_spans {
            for projected in entry.project_with_map(residue_map, full_len) {
                upsert_verified_holo_cofactor_span(
                    &mut construct_verified_cofactor_spans,
                    projected,
                );
            }
        }
        let construct_vetted_contacts = holo
            .vetted_construct_contacts
            .project_with_map(residue_map, full_len);
        let mut construct_direct_fes_cys =
            Vec::with_capacity(holo.direct_fes_cys_construct_indices.len());
        for &local_q in &holo.direct_fes_cys_construct_indices {
            if let Some(q0) = residue_map.local_to_construct0(local_q) {
                construct_direct_fes_cys.push(q0);
            }
        }
        construct_direct_fes_cys.sort_unstable();
        construct_direct_fes_cys.dedup();
        WindowHoloVetting {
            verified_cofactors: holo.verified_cofactors,
            local_cofactor_pocket_mask: holo.cofactor_pocket_mask.into_vec(),
            local_direct_fes_cys: holo.direct_fes_cys_construct_indices,
            construct_direct_fes_cys,
            construct_vetted_contacts,
            vetted_primary_metal_atom_contacts: holo.vetted_primary_metal_atom_contacts,
            direct_primary_verified_cofactors: holo.direct_primary_verified_cofactors,
            construct_verified_cofactor_spans,
        }
    }

    pub(crate) fn try_admit_composite_3d_domains<'evo>(
        self,
        construct_residues: &[Residue],
        segments: &[DomainCoverSegment<'_>],
        spine: &PrecomputedChainSpine,
        stage2: &'evo ChainHomologyStage2,
        parent_redox_ctx: SecretoryRedoxContext,
        monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference,
    ) -> Option<Vec<AdmittedDomainTemplate<'evo>>> {
        let construct_len = construct_residues.len();
        if primary_template_covers_all_domains_with_min_id(
            spine,
            construct_residues,
            segments,
            STAGE_A_PRIMARY_SKIP_MIN_ID_PCT,
        ) {
            return None;
        }
        let mut admitted = Vec::with_capacity(segments.len());
        for seg in segments {
            if seg.residue_map.domain_len() < MIN_COMPOSITE_DOMAIN_LEN {
                continue;
            }
            let win_res = seg.residue_map.extract_residues(construct_residues);
            let Some((p3d, afdb_disorder_track, proj, provenance_segments)) = self
                .resolve_window_best_match(
                    &win_res,
                    &seg.residue_map,
                    seg.hit.cluster_id,
                    spine,
                    monomer_pref,
                )
            else {
                continue;
            };
            let evo = stage2
                .domain_evo_cache
                .iter()
                .find(|e| e.residue_map == seg.residue_map && e.cluster_id == seg.hit.cluster_id)
                .map(DomainEvoView::from_cached);
            admitted.push(AdmittedDomainTemplate {
                topology: seg.topology.clone(),
                residue_map: seg.residue_map.clone(),
                p3d,
                afdb_disorder_track,
                proj,
                provenance_segments,
                evo,
                holo: None,
                from_primary_spine: false,
                surface_eligible: true,
            });
        }
        if admitted.len() < 2 {
            return None;
        }
        let total_mapped: usize = admitted
            .iter()
            .map(AdmittedDomainTemplate::total_mapped_residues)
            .sum();
        if total_mapped < MIN_COMPOSITE_DOMAIN_LEN || total_mapped * 2 < construct_len {
            return None;
        }
        let primary_validly_covers_40 = primary_template_covers_all_domains_with_min_id(
            spine,
            construct_residues,
            segments,
            usize::from(MIN_COMPOSITE_DOMAIN_IDENTITY_PCT),
        );
        let policy = self.template_ranking_policy(monomer_pref);
        if primary_validly_covers_40
            && !composite_dominates_primary_40_to_84(spine, construct_residues, &admitted, policy)
        {
            return None;
        }
        // Resolve per-domain holo cofactors ONCE in Stage 3.1 after admission succeeds so rejected
        // candidates pay zero holo propagation cost and Stage 3.2/3.3 reuse the result directly.
        for dom in &mut admitted {
            let win_res = dom.residue_map.extract_residues(construct_residues);
            dom.holo = Some(self.resolve_window_holo_vetting(
                dom.p3d.as_ref(),
                &win_res,
                &dom.residue_map,
                construct_len,
                parent_redox_ctx,
            ));
        }
        Some(admitted)
    }

    /// **Stage 3.1**: Unified `0..=N` 3D domain admission strictly BEFORE `.pdom` backfill,
    /// Stage 3.2 `resolve_4layer_3d_soluble_core_crop`, and Stage 3.3 surface/rescue
    /// (`INV-W3-RW6-STAGE3-ORDER-4`, `INV-W3-UNIFIED-N1-NGE2-5`).
    pub(crate) fn admit_chain_3d_domains<'evo>(
        self,
        construct_slice: PolypeptideSlice<'_>,
        query: &ConstructAuditQuery<'_>,
        spine: &PrecomputedChainSpine,
        stage1: &ChainBiologyStage1<'_>,
        stage2: &'evo ChainHomologyStage2,
        monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference,
    ) -> Vec<AdmittedDomainTemplate<'evo>> {
        let construct_residues = construct_slice.residues();
        let construct_len = construct_residues.len();
        if construct_len == 0 {
            return Vec::new();
        }
        let segments = stage1.domain_arch.segments();
        if segments.len() >= 2 && query.cluster_selector.is_none() {
            let parent_redox_ctx =
                SecretoryRedoxContext::from_has_signal_peptide(stage1.resolved_sp.is_active());
            if let Some(composite) = self.try_admit_composite_3d_domains(
                construct_residues,
                segments,
                spine,
                stage2,
                parent_redox_ctx,
                monomer_pref,
            ) {
                return composite;
            }
        }
        let Some(p3d_arc) = spine.pre_resolved_3d.as_ref() else {
            return Vec::new();
        };
        let proj = spine
            .core
            .projection
            .clone()
            .unwrap_or_else(|| AtomConstructProjection::build(p3d_arc, construct_residues));
        let surface_eligible = proj.has_sufficient_surface_3d_coverage(p3d_arc, construct_residues);
        let residue_map = DomainResidueMap::identity(construct_len);
        let Some(topology) = residue_map.to_topology_span(construct_len) else {
            return Vec::new();
        };
        vec![AdmittedDomainTemplate {
            topology,
            residue_map,
            p3d: Arc::clone(p3d_arc),
            afdb_disorder_track: spine.core.afdb_disorder_track.clone(),
            proj,
            provenance_segments: Vec::new(),
            evo: DomainEvoView::from_primary_stage2(stage2),
            holo: None,
            from_primary_spine: true,
            surface_eligible,
        }]
    }
}
