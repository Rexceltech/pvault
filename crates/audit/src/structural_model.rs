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
    ObservedHoloLigand, SecretoryRedoxContext, VettedCofactorContactsBuf,
    VettedPrimaryMetalAtomContactsBuf, upsert_observed_holo_ligand,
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
    CentroidCol0, ClusterId, CofactorCode, Construct, ConstructPos1, ConstructSpan0,
    ConstructSpan1, FrameMask, PolypeptideSlice, Residue, StructureSource,
};
use pvault_query::reader::CladeConservationProfile;
use pvault_query::reader::search::spans1_overlap;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::StructureVaultReader;
use std::borrow::Cow;
use std::num::NonZeroU16;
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

/// Maximum experimental resolution (`<= 3.00 Å`) required before an experimental apo PDB template
/// may assert negative experimental-apo cofactor evidence (`exp_apo_negative`, PROSITE `Motif1d`
/// apo-PDB refutation, or `Geometry3d` suppression): ion-blind `> 3.00 Å` cryo-EM (e.g., `6XRE_M`
/// at `4.6 Å`) and unannotated NMR (`None`) never refute bound divalent metals (`INV-3`).
pub(crate) const EXP_APO_NEGATIVE_MAX_RESOLUTION_A: f32 = 3.0;
/// Experimental resolution cutoff (`3.20 Å`) separating atomic/medium-atomic crystals from
/// low-resolution experimental structures (`INV-W3-5`).
const AFDB_DISORDER_OVERLAY_EXP_RES_A: f32 = 3.20;
/// Experimental resolution ceiling (`3.50 Å`, Pintilie et al. 2020 *Nat. Methods* 17:328–334)
/// beyond which crystallographic/cryo-EM sidechain rotamers are unresolved and authentic `chi_frame`
/// sidechain reconstruction + free-thiol solvent-exposure classification are gated fail-closed
/// (`INV-W3-5`).
pub(crate) const LOW_RESOLUTION_SIDECHAIN_GUARD_A: f32 = 3.50;

/// Closed 1-byte orthosteric pocket occupancy discriminator at `.p3d` admission (`B2`, `INV-W9B-2`,
/// `INV-W12-COFACTOR-SSOT-1`).
///
/// Orthogonally tracks whether a crystal pocket carries a valence-vetted biological cofactor/metal
/// (`has_biological_cofactor`) and/or a genuine synthetic small-molecule drug/inhibitor
/// (`has_inhibitor`), so holo crystals (`1BZ1_A` `HEM`, `2FOU_A` `ZN`) never assert apo-negative
/// authority, rejected crystal salt soaks never revoke `ApoUnoccupied`, and inhibitor+metal
/// co-crystals retain `ExperimentalInhibitorOccupied` sibling-consensus censoring.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum PocketOccupancyAuthority {
    /// Neither a vetted biological cofactor nor a genuine synthetic small-molecule inhibitor
    /// occupies the crystal pocket.
    #[default]
    ApoUnoccupied = 1,
    /// A crystal-soaked synthetic small-molecule ligand/inhibitor (`SmallMoleculeLigandOrInhibitor`)
    /// occupies the pocket without a vetted biological cofactor.
    InhibitorOccupied = 2,
    /// A valence-vetted biological cofactor or metal (`ProstheticMetalOrRedox`,
    /// `FoldingEssentialLigand`, or `ReversibleCatalyticSubstrate`) occupies the pocket without a
    /// synthetic inhibitor.
    HoloBiologicalOccupied = 3,
    /// Both a valence-vetted biological cofactor/metal and a synthetic small-molecule inhibitor
    /// occupy the crystal (e.g., kinase + ATP-competitive inhibitor + `MG`/`MN`).
    HoloAndInhibitorOccupied = 4,
}

const _: () = assert!(core::mem::size_of::<PocketOccupancyAuthority>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PocketOccupancyAuthority>>() == 1);

impl PocketOccupancyAuthority {
    #[inline]
    #[must_use]
    pub(crate) const fn from_flags(has_bio_holo: bool, has_inhibitor: bool) -> Self {
        match (has_bio_holo, has_inhibitor) {
            (false, false) => Self::ApoUnoccupied,
            (false, true) => Self::InhibitorOccupied,
            (true, false) => Self::HoloBiologicalOccupied,
            (true, true) => Self::HoloAndInhibitorOccupied,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_inhibitor(self) -> bool {
        matches!(
            self,
            Self::InhibitorOccupied | Self::HoloAndInhibitorOccupied
        )
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_biological_cofactor(self) -> bool {
        matches!(
            self,
            Self::HoloBiologicalOccupied | Self::HoloAndInhibitorOccupied
        )
    }

    /// Fallback classifier from bare `.p3d` `bound_cofactors` strictly when `PV3DCOF2` chemistry
    /// is unavailable (excludes covalent glycans and crystallographic buffer sugars).
    #[inline]
    #[must_use]
    pub(crate) fn from_bound_cofactors(
        bound_cofactors: &[pvault_core::types::CofactorCode],
    ) -> Self {
        use pvault_core::types::CofactorClass;
        let mut has_bio_holo = false;
        let mut has_inhibitor = false;
        for &code in bound_cofactors {
            if crate::chain_eval::holo_propagate::is_genuine_small_molecule_inhibitor(code) {
                has_inhibitor = true;
            } else if !code.is_covalent_glycan_monosaccharide()
                && !matches!(code.as_str(), "FRU" | "TRE")
                && matches!(
                    code.classify_cofactor(),
                    Some(
                        CofactorClass::ProstheticMetalOrRedox
                            | CofactorClass::FoldingEssentialLigand
                            | CofactorClass::ReversibleCatalyticSubstrate
                    )
                )
            {
                has_bio_holo = true;
            }
        }
        Self::from_flags(has_bio_holo, has_inhibitor)
    }
}

/// Closed 1-byte experimental atomic resolution sub-tier (`<= 3.20 Å`) separating apo-negative
/// cofactor-capable crystals (`<= 3.00 Å`, parameterized by [`PocketOccupancyAuthority`]) from
/// ion-blind medium-atomic maps (`3.01..=3.20 Å`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ExpAtomicTier {
    /// Experimental structure with finite `0.0 < res <= 3.00 Å`, capable of asserting negative
    /// experimental-apo cofactor evidence strictly when `PocketOccupancyAuthority::ApoUnoccupied`.
    ApoNegativeCapable(PocketOccupancyAuthority),
    /// Experimental structure with finite `3.00 < res <= 3.20 Å`: atomic coordinates and trusted
    /// sidechains, but `> 3.00 Å` ion-blind for apo cofactor refutation.
    MediumAtomic,
}

const _: () = assert!(core::mem::size_of::<ExpAtomicTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExpAtomicTier>>() == 1);

/// Closed 1-byte sidechain rotamer trust authority derived strictly from [`Domain3dModality`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SidechainAuthority {
    /// Experimental `<= 3.50 Å` or NMR (`res == None`): full atomic sidechain `chi_frame` trusted.
    FullAtomic = 1,
    /// Predicted apo model (`AFDB` / `ESMFold` / `Boltz`): sidechain `chi_frame` trusted on modeled
    /// residues subject to predicted-model disorder & `ZnF` guards.
    PredictedHighPlddtOnly = 2,
    /// Experimental `> 3.50 Å` (Pintilie et al. 2020): `chi_frame` suppressed (`None`) and
    /// free-Cys exposure classification abstained.
    AbstainLowRes = 3,
}

const _: () = assert!(core::mem::size_of::<SidechainAuthority>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SidechainAuthority>>() == 1);

/// Closed 1-byte disulfide detection authority derived strictly from [`Domain3dModality`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DisulfideAuthority {
    /// Experimental PDB/EM/NMR structure: crystallographic/NMR `SG–SG` disulfides are never
    /// suppressed by 1D `ZnF` Pfam heuristics.
    ExperimentalSgVerified = 1,
    /// Apo predicted model (`AFDB` / `ESMFold` / `Boltz`): cysteines inside 3D-corroborated
    /// zinc-finger `.pdom` spans are masked upstream prior to backbone-only disulfide pairing.
    ApoPredictedMaskZnfPfam = 2,
}

const _: () = assert!(core::mem::size_of::<DisulfideAuthority>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DisulfideAuthority>>() == 1);

/// Closed Layer-2 disorder overlay policy derived exhaustively from [`Domain3dModality`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DisorderOverlayPolicy {
    /// Experimental PDB / Cryo-EM / NMR structure: every mapped finite-Cα atom is literally modeled
    /// — zero AFDB `pLDDT` overriding experimental coordinates.
    ExperimentalLiteralCoordinates,
    /// Predicted template self-evaluation (`50` on `GlobularCompact` per Jumper et al. 2021; `70`
    /// on `NonGlobularExtended` per Piovesan et al. 2022) strictly when a predicted model IS the
    /// admitted domain template.
    PredictedSelf { floor: u8 },
}

const _: () = assert!(core::mem::size_of::<DisorderOverlayPolicy>() <= 2);

/// Closed, compact, stack-`Copy` single-authority 3D template modality computed ONCE per admitted
/// domain in Stage 3.1 (`INV-W3B-MODALITY-SSOT-1`), replacing scattered resolution cutoffs
/// (`3.00 Å`, `3.20 Å`, `3.50 Å`) and duplicate `PV3DASM2` heteromeric scans.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Domain3dModality {
    /// Experimental structure with finite `0.0 < res <= 3.20 Å`.
    ExperimentalAtomic {
        tier: ExpAtomicTier,
        heteromeric: bool,
    },
    /// Experimental NMR (`res == None` or non-positive/non-finite).
    ExperimentalNmr { heteromeric: bool },
    /// Experimental structure with finite `res > 3.20 Å` (`above_sidechain_cutoff == (res > 3.50)`).
    ExperimentalLowRes {
        above_sidechain_cutoff: bool,
        heteromeric: bool,
    },
    /// Predicted apo structure (`AFDB` / `ESMFold` / `Boltz`).
    PredictedApo { fold: GlobularFoldAuthority },
}

const _: () = assert!(core::mem::size_of::<Domain3dModality>() <= 4);

impl Domain3dModality {
    /// Classifies [`Self`] from canonical template metadata, pre-computed `heteromeric` Assembly-1
    /// status, `pocket_occupancy`, and 3D `fold` authority (`INV-W3B-MODALITY-SSOT-1`, `B2`).
    #[inline]
    #[must_use]
    pub(crate) fn classify_with_fold_and_pocket(
        source: Option<StructureSource>,
        resolution_angstroms: Option<f32>,
        heteromeric: bool,
        fold: GlobularFoldAuthority,
        pocket_occupancy: PocketOccupancyAuthority,
    ) -> Self {
        if !source.is_some_and(StructureSource::is_experimental) {
            return Self::PredictedApo { fold };
        }
        match resolution_angstroms {
            Some(r) if r.is_finite() && r > 0.0 => {
                if r <= EXP_APO_NEGATIVE_MAX_RESOLUTION_A {
                    Self::ExperimentalAtomic {
                        tier: ExpAtomicTier::ApoNegativeCapable(pocket_occupancy),
                        heteromeric,
                    }
                } else if r <= AFDB_DISORDER_OVERLAY_EXP_RES_A {
                    Self::ExperimentalAtomic {
                        tier: ExpAtomicTier::MediumAtomic,
                        heteromeric,
                    }
                } else {
                    Self::ExperimentalLowRes {
                        above_sidechain_cutoff: r > LOW_RESOLUTION_SIDECHAIN_GUARD_A,
                        heteromeric,
                    }
                }
            }
            _ => Self::ExperimentalNmr { heteromeric },
        }
    }

    /// Classifies [`Self`] from canonical template metadata with default
    /// [`PocketOccupancyAuthority::ApoUnoccupied`] (for auxiliary/test metadata callers).
    #[inline]
    #[must_use]
    pub(crate) fn classify_with_fold(
        source: Option<StructureSource>,
        resolution_angstroms: Option<f32>,
        heteromeric: bool,
        fold: GlobularFoldAuthority,
    ) -> Self {
        Self::classify_with_fold_and_pocket(
            source,
            resolution_angstroms,
            heteromeric,
            fold,
            PocketOccupancyAuthority::ApoUnoccupied,
        )
    }

    /// Classifies [`Self`] once from `p3d`, its single-lookup `heteromeric` Assembly-1 status, and
    /// slice-rebased `PV3DCOF2` chemistry from `p3d_reader` (`INV-W12-COFACTOR-SSOT-1`).
    #[inline]
    #[must_use]
    pub(crate) fn classify_with_reader<S: VaultStorage>(
        p3d: &PrecomputedCluster3d,
        heteromeric: bool,
        p3d_reader: Option<&StructureVaultReader<S>>,
    ) -> Self {
        let fold = if p3d
            .resolved_3d
            .structure_source
            .is_some_and(StructureSource::is_experimental)
        {
            GlobularFoldAuthority::GlobularCompact
        } else {
            classify_3d_fold_authority(p3d)
        };
        let pocket_occupancy =
            crate::chain_eval::holo_propagate::classify_template_pocket_occupancy(p3d, p3d_reader);
        Self::classify_with_fold_and_pocket(
            p3d.resolved_3d.structure_source,
            p3d.resolved_3d.resolution_angstroms,
            heteromeric,
            fold,
            pocket_occupancy,
        )
    }

    /// Classifies [`Self`] without a `.p3d` reader (for synthetic/in-memory unit tests).
    #[inline]
    #[cfg(test)]
    #[must_use]
    pub(crate) fn classify(p3d: &PrecomputedCluster3d, heteromeric: bool) -> Self {
        Self::classify_with_reader::<pvault_storage::p3d::LocalP3dMmapStorage>(
            p3d,
            heteromeric,
            None,
        )
    }

    /// Exhaustive sidechain rotamer trust capability (`INV-W3-5`, Pintilie et al. 2020).
    #[inline]
    #[must_use]
    pub(crate) const fn sidechain_authority(self) -> SidechainAuthority {
        match self {
            Self::ExperimentalAtomic { .. }
            | Self::ExperimentalNmr { .. }
            | Self::ExperimentalLowRes {
                above_sidechain_cutoff: false,
                ..
            } => SidechainAuthority::FullAtomic,
            Self::ExperimentalLowRes {
                above_sidechain_cutoff: true,
                ..
            } => SidechainAuthority::AbstainLowRes,
            Self::PredictedApo { .. } => SidechainAuthority::PredictedHighPlddtOnly,
        }
    }

    /// Returns `Some(&state0)` iff `self.sidechain_authority()` permits atomic sidechain rotamer
    /// reconstruction (`!= SidechainAuthority::AbstainLowRes`).
    #[inline]
    #[must_use]
    pub(crate) fn trusted_chi_frame(
        self,
        p3d: &PrecomputedCluster3d,
    ) -> Option<&pvault_3d::nerf::AnchoredTorsionFrame> {
        match self.sidechain_authority() {
            SidechainAuthority::FullAtomic | SidechainAuthority::PredictedHighPlddtOnly => {
                Some(&p3d.resolved_3d.ensemble.state0)
            }
            SidechainAuthority::AbstainLowRes => None,
        }
    }

    /// Sidechain `chi_frame` helper for auxiliary non-domain templates (sibling holo templates,
    /// inter-chain interface templates, MPNN/spine passes) delegating directly through
    /// [`Self::classify_with_fold`] without computing gyration tensors.
    #[inline]
    #[must_use]
    pub(crate) fn trusted_chi_frame_for_template(
        p3d: &PrecomputedCluster3d,
    ) -> Option<&pvault_3d::nerf::AnchoredTorsionFrame> {
        Self::classify_with_fold(
            p3d.resolved_3d.structure_source,
            p3d.resolved_3d.resolution_angstroms,
            false,
            GlobularFoldAuthority::GlobularCompact,
        )
        .trusted_chi_frame(p3d)
    }

    /// Returns quantized guarded resolution in hundredths of an Ångström (`351..=65535`) strictly
    /// when `self.sidechain_authority() == SidechainAuthority::AbstainLowRes`.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "guarded resolution is clamped to [3.51, 655.35] Å so round(r * 100) fits in NonZeroU16 (351..=65535)"
    )]
    #[inline]
    #[must_use]
    pub(crate) fn guarded_resolution_x100(self, p3d: &PrecomputedCluster3d) -> Option<NonZeroU16> {
        if self.sidechain_authority() != SidechainAuthority::AbstainLowRes {
            return None;
        }
        let r = p3d.resolved_3d.resolution_angstroms?;
        let x100 = (r.clamp(3.51, 655.35) * 100.0).round() as u16;
        NonZeroU16::new(x100)
    }

    /// Exhaustive disulfide detection authority (`ExperimentalSgVerified` vs.
    /// `ApoPredictedMaskZnfPfam`).
    #[inline]
    #[must_use]
    pub(crate) const fn disulfide_authority(self) -> DisulfideAuthority {
        match self {
            Self::ExperimentalAtomic { .. }
            | Self::ExperimentalNmr { .. }
            | Self::ExperimentalLowRes { .. } => DisulfideAuthority::ExperimentalSgVerified,
            Self::PredictedApo { .. } => DisulfideAuthority::ApoPredictedMaskZnfPfam,
        }
    }

    /// Exhaustive Layer-2 disorder policy: literal mapped coordinates for all experimental PDB
    /// modalities; `pLDDT` self-thresholding (`50` globular / `70` non-globular) strictly when a
    /// predicted model IS the domain template (Jumper et al. 2021; Piovesan et al. 2022).
    #[inline]
    #[must_use]
    pub(crate) const fn disorder_overlay_policy(self) -> DisorderOverlayPolicy {
        match self {
            Self::ExperimentalAtomic { .. }
            | Self::ExperimentalNmr { .. }
            | Self::ExperimentalLowRes { .. } => {
                DisorderOverlayPolicy::ExperimentalLiteralCoordinates
            }
            Self::PredictedApo {
                fold: GlobularFoldAuthority::GlobularCompact,
            } => DisorderOverlayPolicy::PredictedSelf {
                floor: PLDDT_MODELED_FLOOR_GLOBULAR,
            },
            Self::PredictedApo {
                fold: GlobularFoldAuthority::NonGlobularExtended,
            } => DisorderOverlayPolicy::PredictedSelf {
                floor: PLDDT_MODELED_FLOOR_NON_GLOBULAR,
            },
        }
    }

    /// Returns `true` iff this domain's experimental template has finite resolution `<= 3.00 Å`
    /// AND an unoccupied pocket (`PocketOccupancyAuthority::ApoUnoccupied`) capable of asserting
    /// negative experimental-apo cofactor evidence (`INV-3`, `B2`).
    #[inline]
    #[must_use]
    pub(crate) const fn can_assert_apo_negative_cofactor(self) -> bool {
        matches!(
            self,
            Self::ExperimentalAtomic {
                tier: ExpAtomicTier::ApoNegativeCapable(PocketOccupancyAuthority::ApoUnoccupied),
                ..
            }
        )
    }

    /// Returns `true` iff this domain's experimental template is high-resolution (`<= 3.00 Å`)
    /// inhibitor-occupied without a biological cofactor (`InhibitorOccupied`) and corroborated by
    /// a high-resolution unoccupied apo sibling crystal (`INV-W12-COFACTOR-SSOT-1`).
    #[inline]
    #[must_use]
    pub(crate) const fn can_assert_apo_negative_with_sibling(
        self,
        sibling_apo: crate::chain_eval::holo_propagate::SiblingApoCorroboration,
    ) -> bool {
        self.can_assert_apo_negative_cofactor()
            || (matches!(
                self,
                Self::ExperimentalAtomic {
                    tier: ExpAtomicTier::ApoNegativeCapable(
                        PocketOccupancyAuthority::InhibitorOccupied
                    ),
                    ..
                }
            ) && matches!(
                sibling_apo,
                crate::chain_eval::holo_propagate::SiblingApoCorroboration::VerifiedHighResApoSibling
            ))
    }

    /// Returns `true` iff this domain's experimental template belongs to a heteromeric Biological
    /// Assembly 1 (`PV3DASM2`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_heteromeric_assembly1(self) -> bool {
        match self {
            Self::ExperimentalAtomic { heteromeric, .. }
            | Self::ExperimentalNmr { heteromeric }
            | Self::ExperimentalLowRes { heteromeric, .. } => heteromeric,
            Self::PredictedApo { .. } => false,
        }
    }

    /// Returns `true` iff this domain originates from an experimental PDB/EM/NMR structure.
    #[inline]
    #[must_use]
    pub(crate) const fn is_experimental(self) -> bool {
        match self {
            Self::ExperimentalAtomic { .. }
            | Self::ExperimentalNmr { .. }
            | Self::ExperimentalLowRes { .. } => true,
            Self::PredictedApo { .. } => false,
        }
    }

    /// Appends construct-specific [`crate::audit_ledger::TemplateCaveatKind`] entries derived
    /// purely from this domain's modality and whether its native Assembly-1 heteromeric partner
    /// is co-present in the audited multimer (`INV-W9-LEDGER-DERIVED-1`).
    pub(crate) fn push_template_caveats(
        self,
        partner_present_in_multimer: bool,
        out: &mut Vec<crate::audit_ledger::TemplateCaveatKind>,
    ) {
        use crate::audit_ledger::TemplateCaveatKind;
        match self {
            Self::PredictedApo { .. } => {
                out.push(TemplateCaveatKind::ApoPredictedTemplate);
            }
            Self::ExperimentalNmr { .. } => {
                out.push(TemplateCaveatKind::NmrOrBoundStateTemplate);
            }
            Self::ExperimentalLowRes {
                above_sidechain_cutoff: true,
                ..
            } => {
                out.push(TemplateCaveatKind::LowResolutionSidechainsUnresolved);
            }
            Self::ExperimentalAtomic { .. }
            | Self::ExperimentalLowRes {
                above_sidechain_cutoff: false,
                ..
            } => {}
        }
        if self.is_heteromeric_assembly1() && !partner_present_in_multimer {
            out.push(TemplateCaveatKind::ComplexInterfacePartnerAbsent);
        }
    }
}

/// Single shared `PV3DASM2` Biological Assembly 1 heteromer check reused across Stage 3.1 domain
/// admission and `holo_propagate.rs` (`INV-W3B-MODALITY-SSOT-1`).
#[inline]
#[must_use]
pub(crate) fn is_p3d_chain_heteromeric_assembly1<S: VaultStorage>(
    p3d_reader: Option<&StructureVaultReader<S>>,
    p3d: &PrecomputedCluster3d,
) -> bool {
    p3d_reader.is_some_and(|reader| {
        let pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault { chain_id } =
            p3d.resolved_3d.source
        else {
            return false;
        };
        reader
            .index_view()
            .soa_3d()
            .chain_assembly_meta(chain_id.get() as usize)
            .is_some_and(|m| {
                m.has_assembly1_meta()
                    && m.in_assembly1()
                    && m.assembly1_total_chains >= 2
                    && m.assembly1_homomer_copies < m.assembly1_total_chains
            })
    })
}

/// Closed 1-byte Layer-1 template cover regime produced by Stage 3.1 domain admission.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum TemplateCoverKind {
    #[default]
    None = 0,
    SingleSpine = 1,
    CompositeMultiCluster = 2,
    CompositePdomGapFill = 3,
}

const _: () = assert!(core::mem::size_of::<TemplateCoverKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TemplateCoverKind>>() == 1);

/// Closed 1-byte Layer-1/Layer-4 experimental PDB coverage & apo-negative cofactor authority tier
/// (`INV-3`, `INV-W14A-PFAM-EXP-REFUTE-3`), making illegal `high_res_apo && !full_cov_exp_pdb`
/// unrepresentable at compile time.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum ExpPdbCoverageAuthority {
    #[default]
    None = 0,
    LowResOrUnannotated = 1,
    HighResApoAuthority = 2,
}

const _: () = assert!(core::mem::size_of::<ExpPdbCoverageAuthority>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExpPdbCoverageAuthority>>() == 1);

impl ExpPdbCoverageAuthority {
    #[inline]
    #[must_use]
    pub(crate) const fn from_coverage_flags(
        has_full_cov_exp_pdb: bool,
        has_high_res_apo: bool,
    ) -> Self {
        if !has_full_cov_exp_pdb {
            Self::None
        } else if has_high_res_apo {
            Self::HighResApoAuthority
        } else {
            Self::LowResOrUnannotated
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_full_cov_exp_pdb(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns `true` iff this authority tier certifies an experimental PDB template
    /// (`LowResOrUnannotated` or `HighResApoAuthority`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_experimental(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_high_res_apo_authority(self) -> bool {
        matches!(self, Self::HighResApoAuthority)
    }
}

/// Closed 1-byte scope of a Pillar D `> 3.50 Å` low-resolution sidechain guard (`INV-W3-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum LowResGuardScope {
    /// Composite multi-domain chain mixing trusted domain(s) with at least one `> 3.50 Å`
    /// experimental domain.
    PartialComposite = 1,
    /// All admitted 3D domain(s) are `> 3.50 Å` experimental templates.
    AllDomains = 2,
}

const _: () = assert!(core::mem::size_of::<LowResGuardScope>() == 1);
const _: () = assert!(core::mem::size_of::<Option<LowResGuardScope>>() == 1);

/// Closed Layer-3 sidechain guard state (`INV-W3-5`, Pintilie et al. 2020), making `AllTrusted`
/// with non-zero abstained cysteines or guarded resolution unrepresentable at compile time.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum SidechainGuardState {
    #[default]
    AllTrusted,
    LowResGuarded {
        scope: LowResGuardScope,
        abstained_free_cys: u16,
        worst_res_x100: Option<NonZeroU16>,
    },
}

impl SidechainGuardState {
    #[inline]
    #[must_use]
    pub(crate) const fn from_domain_counts(
        trusted: u16,
        low_res_guarded: u16,
        abstained_free_cys: u16,
        worst_res_x100: Option<NonZeroU16>,
    ) -> Self {
        if low_res_guarded == 0 {
            Self::AllTrusted
        } else {
            let scope = if trusted == 0 {
                LowResGuardScope::AllDomains
            } else {
                LowResGuardScope::PartialComposite
            };
            Self::LowResGuarded {
                scope,
                abstained_free_cys,
                worst_res_x100,
            }
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_guarded(self) -> bool {
        matches!(self, Self::LowResGuarded { .. })
    }
}

/// Compact stack-`Copy` summary of unbound AFDB `pLDDT` disorder when an experimental NMR /
/// bound-state template (`NmrOrBoundStateTemplate`, e.g., α-synuclein `1XQ8_A`) induces folding on
/// a monomeric IDP (`INV-W12-NMR-AFDB-IDP-CROSSCHECK-5`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct NmrBoundStateAfdbIdpSummary {
    pub(crate) mean_plddt: u8,
    pub(crate) disordered_pct: u8,
    pub(crate) total_aligned_aa: u16,
}

/// Closed 1-byte experimental holo template ligand-overlap state (`INV-W13-HOLO-OVERLAP-ADT-3`),
/// retiring bare `has_biological_holo_template: bool` so full-coverage templates whose overlapping
/// transport ligands were vetted out (e.g., `HSA 1N5U_A` `HEM`/`MYR`) never misclassify as
/// `TruncatedHoloTemplate` while truncated constructs (`HBA 1..50`, `77..142`) preserve
/// `NonOverlappingTruncated`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum TemplateHoloOverlapOutcome {
    /// No admitted experimental template carried a valence-vetted `BioLiP2` biological holo ligand.
    #[default]
    None = 1,
    /// At least one admitted experimental holo template carried biological ligand(s) whose pocket
    /// contacts did not overlap the modeled construct region (`< 50%` mapped contacts).
    NonOverlappingTruncated = 2,
    /// Admitted experimental holo template(s) carried biological ligand(s) overlapping the
    /// modeled construct region (`>= 50%` mapped contacts), all vetted out downstream (e.g.,
    /// sibling-consensus apo/transport vetting on `HSA 1N5U_A`).
    OverlappingVettedOut = 3,
}

const _: () = assert!(core::mem::size_of::<TemplateHoloOverlapOutcome>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TemplateHoloOverlapOutcome>>() == 1);

impl TemplateHoloOverlapOutcome {
    /// Deterministic commutative/associative lattice join across multi-domain covers:
    /// `NonOverlappingTruncated > OverlappingVettedOut > None`.
    #[inline]
    #[must_use]
    pub(crate) const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::NonOverlappingTruncated, _) | (_, Self::NonOverlappingTruncated) => {
                Self::NonOverlappingTruncated
            }
            (Self::OverlappingVettedOut, _) | (_, Self::OverlappingVettedOut) => {
                Self::OverlappingVettedOut
            }
            (Self::None, Self::None) => Self::None,
        }
    }
}

/// Cohesive 5-layer chain-level 3D evidence SSOT owned by [`ChainStructuralModel`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Chain3dEvidence {
    /// Layer 1: how the chain's `0..=N` 3D domains were admitted.
    pub(crate) cover_kind: TemplateCoverKind,
    /// Layers 1 & 4: full-coverage experimental PDB and `<= 3.00 Å` apo-negative cofactor authority.
    pub(crate) exp_pdb_authority: ExpPdbCoverageAuthority,
    /// Layer 4: same-accession experimental PDB census summary for binomial Pfam-EB prosthetic
    /// prior refutation (`INV-W14A-PFAM-EXP-REFUTE-3`).
    pub(crate) exp_pdb_cofactor_census:
        crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary,
    /// Layer 3: closed `> 3.50 Å` sidechain guard state (`AllTrusted` vs. `LowResGuarded`).
    pub(crate) sidechain_guard: SidechainGuardState,
    /// Layer 5: `true` iff any admitted experimental domain belongs to a heteromeric Assembly 1.
    pub(crate) any_heteromeric_assembly1: bool,
    /// Closed 3-state experimental holo ligand-overlap outcome (`INV-W13-HOLO-OVERLAP-ADT-3`).
    pub(crate) holo_overlap: TemplateHoloOverlapOutcome,
    /// Optional unbound AFDB `pLDDT` disorder corroboration strictly for `NmrOrBoundStateTemplate`
    /// domains (`INV-W12-NMR-AFDB-IDP-CROSSCHECK-5`).
    pub(crate) nmr_afdb_idp_summary: Option<NmrBoundStateAfdbIdpSummary>,
    /// Disjoint cysteine count abstained in the `> 2.20 Å` cryo-EM disulfide twilight zone
    /// (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`, populated in Stage 4 `Cysteine3dPartition`).
    pub(crate) ambiguous_cryoem_disulfide_cys_count: u16,
}

/// One resolved 3D structural domain owned by [`ChainStructuralModel`] (`1` entry on single-template
/// chains; `N >= 2` entries on composite multi-domain / insertion-chimera / `.pdom` gap-fill chains).
pub(crate) struct ProjectedDomain3d {
    pub(crate) topology: DomainTopologySpan,
    pub(crate) residue_map: DomainResidueMap,
    pub(crate) template: Arc<PrecomputedCluster3d>,
    pub(crate) projection: AtomConstructProjection,
    pub(crate) vetted_cofactor_contacts: VettedCofactorContactsBuf,
    /// Strictly coordinating metal/heme/Fe-S template atom indices (`is_coordinating_metal_or_cluster()`,
    /// isolated from organic inhibitors/substrates per `INV-CORE-METAL-INHIBITOR-ISO-4`).
    pub(crate) vetted_metal_atom_contacts: VettedPrimaryMetalAtomContactsBuf,
    pub(crate) verified_cofactor_spans: Vec<ObservedHoloLigand>,
    pub(crate) direct_fes_cys_construct_indices: Vec<usize>,
    pub(crate) provenance_segments: Vec<ProjectedDomainTemplateDto>,
    pub(crate) per_res_hse: Vec<pvault_3d::ResidueSpatialHotspot>,
    /// Single-authority per-domain 3D modality computed once in Stage 3.1.
    pub(crate) modality: Domain3dModality,
    /// Cross-stage sibling high-resolution unoccupied apo PDB corroboration (`INV-W12-COFACTOR-SSOT-1`).
    pub(crate) sibling_apo_corroboration:
        crate::chain_eval::holo_propagate::SiblingApoCorroboration,
    /// Compact same-accession experimental PDB cofactor census summary (`INV-W14A-PFAM-EXP-REFUTE-3`).
    pub(crate) exp_pdb_cofactor_census:
        crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary,
}

impl ProjectedDomain3d {
    /// Returns the number of domain-local residues mapped onto modeled template atoms.
    #[must_use]
    fn mapped_residue_count_in_range(&self, mat_s0: usize, mat_e0: usize) -> usize {
        self.projection
            .construct_to_atom
            .iter()
            .take(self.residue_map.domain_len())
            .enumerate()
            .filter(|&(local0, slot)| {
                slot.is_some()
                    && self
                        .residue_map
                        .local_to_construct0(local0)
                        .is_some_and(|q0| q0 >= mat_s0 && q0 < mat_e0)
            })
            .count()
    }

    fn mapped_residue_count(&self) -> usize {
        self.projection
            .construct_to_atom
            .iter()
            .take(self.residue_map.domain_len())
            .filter(|slot| slot.is_some())
            .count()
    }

    /// Returns the number of distinct template atoms mapped onto construct residues in this domain.
    #[must_use]
    pub(crate) fn mapped_template_atom_count(&self) -> usize {
        let denom = self.template.atoms0.len();
        if self.projection.atom_to_construct.is_empty() {
            self.mapped_residue_count().min(denom)
        } else {
            self.projection
                .atom_to_construct
                .iter()
                .take(denom)
                .filter(|slot| slot.is_some())
                .count()
        }
    }

    /// Returns `true` iff this domain's template is an experimental PDB structure covering at least
    /// `50%` of its domain residues.
    #[must_use]
    fn is_experimental_with_half_coverage(&self) -> bool {
        let dom_len = self.residue_map.domain_len();
        if dom_len == 0 || !self.modality.is_experimental() {
            return false;
        }
        self.mapped_residue_count().saturating_mul(2) >= dom_len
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

    /// Slices the primary Stage-2 full-construct evolutionary alignment onto a single-segment
    /// contiguous domain window with zero allocation (`None` on discontinuous multi-segment maps).
    #[inline]
    #[must_use]
    fn from_primary_stage2_for_window(
        stage2: &'evo ChainHomologyStage2,
        residue_map: &DomainResidueMap,
    ) -> Option<Self> {
        let segs = residue_map.segments();
        if segs.len() != 1 {
            return None;
        }
        let seg = segs[0];
        let clade_profile = stage2.anchor.clade_profile()?;
        let _ = stage2.anchor.hoisted_tuple()?;
        let aligned_cols = stage2
            .anchor
            .aligned_query_cols()
            .and_then(|cols| cols.get(seg.construct_start0..seg.construct_end0()));
        Some(Self {
            clade_profile,
            aligned_cols,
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
    pub(crate) construct_verified_cofactor_spans: Vec<ObservedHoloLigand>,
    pub(crate) sibling_apo_corroboration:
        crate::chain_eval::holo_propagate::SiblingApoCorroboration,
    pub(crate) exp_pdb_cofactor_census:
        crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary,
}

/// One admitted `1..=N` 3D structural domain template produced in Stage 3.1 strictly BEFORE
/// `.pdom` backfill, Stage 3.2 `resolve_4layer_3d_soluble_core_crop`, and Stage 3.3 unified
/// surface/rescue (`INV-W3-RW6-STAGE3-ORDER-4`, `INV-W3-UNIFIED-N1-NGE2-5`).
pub(crate) struct AdmittedDomainTemplate<'evo> {
    pub(crate) topology: DomainTopologySpan,
    pub(crate) residue_map: DomainResidueMap,
    pub(crate) p3d: Arc<PrecomputedCluster3d>,
    /// Single-authority per-domain modality computed once in Stage 3.1 (`INV-W3B-MODALITY-SSOT-1`).
    pub(crate) modality: Domain3dModality,
    pub(crate) proj: AtomConstructProjection,
    pub(crate) provenance_segments: Vec<ProjectedDomainTemplateDto>,
    pub(crate) evo: Option<DomainEvoView<'evo>>,
    pub(crate) holo: Option<WindowHoloVetting>,
    pub(crate) from_primary_spine: bool,
    pub(crate) surface_eligible: bool,
}

/// Cohesive Stage 3.1 admission output pairing the Layer-1 [`TemplateCoverKind`] with the
/// admitted `0..=N` [`AdmittedDomainTemplate`] entries.
pub(crate) struct AdmittedChainDomains<'evo> {
    pub(crate) cover_kind: TemplateCoverKind,
    pub(crate) domains: Vec<AdmittedDomainTemplate<'evo>>,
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

/// Modeled construct cysteine whose covalent native 3D disulfide partner in an experimental
/// template was broken by truncation/deletion or point substitution (`INV-W8-1`,
/// `INV-S1B-COORD-REBASE-TOTALITY-3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExcisedDisulfidePartnerEntry {
    pub(crate) construct_cys_1based: ConstructPos1,
    /// 1-based construct coordinate of the mutated native disulfide partner when it maps onto the
    /// construct (`Some` on `MutatedToNonCys`, `None` on `ExcisedByTruncation`; `A8`).
    pub(crate) construct_partner_pos1: Option<ConstructPos1>,
    pub(crate) template_partner_atom_1based: u16,
    pub(crate) template_accession: String,
    pub(crate) cause: pvault_3d::BrokenDisulfideCause,
    pub(crate) mutant_residue: Option<Residue>,
}

/// Unified Stage 3 structural model owning `0..=N` [`ProjectedDomain3d`] entries and all derived
/// chain-level 3D surface, cofactor, redox-occupancy, canonical `resolved_3d_mask`, and 5-layer
/// [`Chain3dEvidence`] products.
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
    pub(crate) verified_3d_cofactor_spans: Vec<ObservedHoloLigand>,
    pub(crate) vetted_cofactor_contacts: VettedCofactorContactsBuf,
    /// Untruncated sorted, deduplicated 1-based construct coordinates of every Cys proven
    /// covalently disulfide-bridged (`per_res_hse` + `interchain_disulfide_mask`, excluding
    /// superseded spine anchors on composite chains; `INV-W2A-NGLYC-OST-6`, `INV-1.3`).
    pub(crate) disulfide_bonded_cys_1based: Vec<ConstructPos1>,
    /// Untruncated sorted, deduplicated 1-based construct coordinates of every Cys proven
    /// covalently disulfide-bridged or 3D metal-coordinated (`INV-COF-SSOT-REDOX-3`).
    pub(crate) redox_occupied_cys_1based: Vec<ConstructPos1>,
    /// Unmatched non-metal Cys pairs in the `> 2.20 Å` cryo-EM disulfide twilight zone
    /// (`4.50..=5.15 Å` convergent `Cβ–Cβ`), routed into `Cysteine3dPartition` (`FreeAbstainedLowRes`).
    pub(crate) ambiguous_cryoem_disulfide_pairs: Vec<(ConstructPos1, ConstructPos1)>,
    /// Sorted, deduplicated modeled unpaired cysteines whose covalent native 3D disulfide partner
    /// in an experimental (`<= 3.50 Å` / NMR) template was excised by truncation/deletion.
    pub(crate) excised_disulfide_partners: Vec<ExcisedDisulfidePartnerEntry>,
    /// Exposed free cysteines modeled on authoritative experimental `PV3DSSB1` provenance domains
    /// (`DisulfideRecordAuthority::AuthoritativeStructure && SidechainAuthority != AbstainLowRes`),
    /// evaluated strictly before 32-item wire truncation (`INV-P3D-MMCIF-SSBOND-1`).
    pub(crate) authoritative_exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    /// Pre-truncation total count of authoritative experimental exposed free cysteines.
    pub(crate) authoritative_exposed_free_cysteines_total_count: u16,
    /// Template-side excised/mutated bio-metal coordination sites and DOMAK-scoped catalytic
    /// motifs (`EXCISED_METAL_OR_CATALYTIC_SITE`).
    pub(crate) excised_active_sites:
        Vec<crate::chain_eval::excised_active_site::ExcisedActiveSiteEntry>,
    /// Cohesive 5-layer chain-level 3D evidence SSOT (`TemplateCoverKind`,
    /// `ExpPdbCoverageAuthority`, `SidechainGuardState`, `any_heteromeric_assembly1`).
    pub(crate) evidence: Chain3dEvidence,
    pub(crate) domain_completeness: DomainCompleteness,
    /// Closed Stage-3 3D structural regime finalized once after Stage 3.3 (`INV-AUDIT-STAGE-SSOT-4`).
    #[cfg(test)]
    pub(crate) structural_regime: crate::chain_eval::Structural3dRegime,
    /// Flat 1D per-residue 3D site context track (`1` entry per construct residue, zero nested
    /// allocations) driving `RM-171` compact `site` annotation (`INV-AUDIT-STAGE-SSOT-3`).
    pub(crate) site_track: pvault_core::epistasis::PerResidue3dSiteTrack,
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

    /// Returns `true` iff at least one admitted 3D domain (or the primary template fallback)
    /// originates from an experimental wwPDB structure, regardless of resolution, NMR, ligand
    /// occupancy, or coverage fraction.
    #[inline]
    #[must_use]
    pub(crate) fn has_experimental_pdb_template(&self) -> bool {
        self.domains.iter().any(|d| d.modality.is_experimental())
            || self.primary_template.as_ref().is_some_and(|t| {
                t.resolved_3d
                    .structure_source
                    .is_some_and(pvault_core::types::StructureSource::is_experimental)
            })
            || self.evidence.exp_pdb_authority.is_experimental()
    }

    /// Aggregates the observed experimental crystal [`PocketOccupancyAuthority`] across admitted
    /// 3D domains (or the primary template fallback when `domains` is empty) so cofactor
    /// abstention never mislabels an inhibitor-occupied or holo crystal as `"apo"`
    /// (`INV-W16-COFACTOR-SKIP-HOLO-HONESTY-1`).
    #[must_use]
    pub(crate) fn observed_pocket_occupancy(&self) -> PocketOccupancyAuthority {
        let mut has_bio_holo = false;
        let mut has_inhibitor = false;
        for dom in &self.domains {
            if let Domain3dModality::ExperimentalAtomic {
                tier: ExpAtomicTier::ApoNegativeCapable(occ),
                ..
            } = dom.modality
            {
                has_bio_holo |= occ.has_biological_cofactor();
                has_inhibitor |= occ.has_inhibitor();
            } else if dom.modality.is_experimental() {
                let occ = PocketOccupancyAuthority::from_bound_cofactors(
                    &dom.template.resolved_3d.bound_cofactors,
                );
                has_bio_holo |= occ.has_biological_cofactor();
                has_inhibitor |= occ.has_inhibitor();
            }
        }
        if self.domains.is_empty()
            && let Some(t) = self.primary_template.as_ref()
            && t.resolved_3d
                .structure_source
                .is_some_and(pvault_core::types::StructureSource::is_experimental)
        {
            let occ =
                PocketOccupancyAuthority::from_bound_cofactors(&t.resolved_3d.bound_cofactors);
            has_bio_holo |= occ.has_biological_cofactor();
            has_inhibitor |= occ.has_inhibitor();
        }
        PocketOccupancyAuthority::from_flags(has_bio_holo, has_inhibitor)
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

    /// Computes [`ExpPdbCoverageAuthority`] for a single resolved template with `mapped` aligned
    /// residues over `construct_len` (`>= 70%` experimental PDB coverage, deriving apo-negative
    /// authority via [`Domain3dModality::can_assert_apo_negative_with_sibling`]).
    #[must_use]
    pub(crate) fn compute_single_template_exp_pdb_authority(
        modality: Domain3dModality,
        sibling_apo: crate::chain_eval::holo_propagate::SiblingApoCorroboration,
        mapped: usize,
        construct_len: usize,
    ) -> ExpPdbCoverageAuthority {
        if construct_len == 0 || !modality.is_experimental() {
            return ExpPdbCoverageAuthority::None;
        }
        let full_cov = mapped.saturating_mul(10) >= construct_len.saturating_mul(7);
        ExpPdbCoverageAuthority::from_coverage_flags(
            full_cov,
            full_cov && modality.can_assert_apo_negative_with_sibling(sibling_apo),
        )
    }

    /// Resolves the 0-based half-open active mature/cargo span `[mat_s0, mat_e0)` for experimental
    /// PDB coverage authority (`INV-W15B-MATURE-APO-COVERAGE-AUTHORITY-4`), falling back to the
    /// full expressed length `[0, construct_len)` when uncleaved or degenerate.
    #[inline]
    #[must_use]
    pub(crate) fn resolve_mature_coverage_range(
        construct_len: usize,
        active_mature_span: Option<ConstructSpan1>,
    ) -> (usize, usize) {
        if let Some(sp) = active_mature_span {
            let s0 = usize::from(sp.start_1based().saturating_sub(1)).min(construct_len);
            let e0 = usize::from(sp.end_1based()).min(construct_len).max(s0);
            if e0 > s0 {
                return (s0, e0);
            }
        }
        (0, construct_len)
    }

    /// Computes [`ExpPdbCoverageAuthority`] uniformly over a set of resolved [`ProjectedDomain3d`]
    /// domains against the active mature/cargo span (`active_mature_span`, falling back to
    /// `construct_len` when uncleaved; `INV-W15B-MATURE-APO-COVERAGE-AUTHORITY-4`).
    #[must_use]
    pub(crate) fn compute_exp_pdb_authority(
        domains: &[ProjectedDomain3d],
        construct_len: usize,
        active_mature_span: Option<ConstructSpan1>,
    ) -> ExpPdbCoverageAuthority {
        let (mat_s0, mat_e0) =
            Self::resolve_mature_coverage_range(construct_len, active_mature_span);
        let mature_len = mat_e0.saturating_sub(mat_s0);
        if domains.is_empty() || mature_len == 0 {
            return ExpPdbCoverageAuthority::None;
        }
        if domains.len() == 1 {
            let d = &domains[0];
            let mapped = d
                .mapped_residue_count_in_range(mat_s0, mat_e0)
                .min(mature_len);
            return Self::compute_single_template_exp_pdb_authority(
                d.modality,
                d.sibling_apo_corroboration,
                mapped,
                mature_len,
            );
        }
        let all_exp_half = domains
            .iter()
            .all(ProjectedDomain3d::is_experimental_with_half_coverage);
        if !all_exp_half {
            return ExpPdbCoverageAuthority::None;
        }
        let mut mapped_mask = vec![false; mature_len];
        for d in domains {
            for (local0, slot) in d
                .projection
                .construct_to_atom
                .iter()
                .take(d.residue_map.domain_len())
                .enumerate()
            {
                if slot.is_some()
                    && let Some(q0) = d.residue_map.local_to_construct0(local0)
                    && q0 >= mat_s0
                    && q0 < mat_e0
                {
                    mapped_mask[q0 - mat_s0] = true;
                }
            }
        }
        let total_mapped = mapped_mask.into_iter().filter(|&m| m).count();
        let full_cov = total_mapped.saturating_mul(10) >= mature_len.saturating_mul(7);
        let all_apo_resolved = full_cov
            && domains.iter().all(|d| {
                d.modality
                    .can_assert_apo_negative_with_sibling(d.sibling_apo_corroboration)
            });
        ExpPdbCoverageAuthority::from_coverage_flags(full_cov, all_apo_resolved)
    }

    /// Aggregates per-domain experimental PDB cofactor census summaries across admitted domains
    /// (`INV-W14A-PFAM-EXP-REFUTE-3`).
    #[must_use]
    pub(crate) fn compute_exp_pdb_cofactor_census(
        domains: &[ProjectedDomain3d],
    ) -> crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary {
        let Some((first, rest)) = domains.split_first() else {
            return crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary::default();
        };
        rest.iter().fold(first.exp_pdb_cofactor_census, |acc, d| {
            acc.merge_domain(d.exp_pdb_cofactor_census)
        })
    }

    /// Computes the canonical `construct_len`-element primary-template `resolved_3d_mask` directly
    /// from Stage 3.1 admitted domains (`RW-6`, `INV-W3-RW6-STAGE3-ORDER-4`).
    ///
    /// Bit `q0` is `true` iff ANY **surface-eligible** admitted domain maps its local coordinate
    /// onto a modeled 3D atom in its primary template (`dom.proj.construct_to_atom_usize(local_q0)`).
    /// Explicitly excludes auxiliary AFDB tracks so mature-experimental-PDB + full-length-AFDB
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

    /// Fail-closed minimum template-target coverage percentage (`0..=100`) across all admitted
    /// domains: `min_d floor(mapped_template_atoms_d * 100 / template_atom_len_d)` (`None` when
    /// `domains` is empty or any template has zero atoms; `INV-W9-SOLVED-TIER-BIDIR-4`).
    #[must_use]
    pub(crate) fn compute_template_target_coverage_pct(
        domains: &[ProjectedDomain3d],
    ) -> Option<u8> {
        if domains.is_empty() {
            return None;
        }
        let mut min_pct = 100u8;
        for dom in domains {
            let denom = dom.template.atoms0.len();
            if denom == 0 {
                return None;
            }
            let mapped = dom.mapped_template_atom_count();
            let pct = u8::try_from(mapped.min(denom).saturating_mul(100) / denom).unwrap_or(100);
            min_pct = min_pct.min(pct);
        }
        Some(min_pct)
    }

    /// Shared post-flicker-bridged `modeled` mask and per-position `abstained_low_res` mask over
    /// `bridge_span` (`1..=seq_len` when `None`), consumed identically by `Cysteine3dPartition`,
    /// `reconcile_surface_template_coverage_for_spans`, and `compute_unmodeled_3d_spans`
    /// (`INV-W9-CYS-DISJOINT-5`, `INV-6`).
    #[must_use]
    pub(crate) fn compute_modeled_and_abstained_masks(
        domains: &[ProjectedDomain3d],
        seq_len: usize,
        bridge_span: Option<ConstructSpan1>,
    ) -> (Vec<bool>, Vec<bool>) {
        if seq_len == 0 || domains.is_empty() {
            return (vec![false; seq_len], vec![false; seq_len]);
        }
        let (span_s0, span_e0) = match bridge_span {
            Some(sp) => {
                let s0 = usize::from(sp.start_1based().saturating_sub(1)).min(seq_len);
                let e0 = usize::from(sp.end_1based()).min(seq_len).max(s0);
                (s0, e0)
            }
            None => (0, seq_len),
        };
        let mut modeled = vec![false; seq_len];
        let mut low_plddt_finite = vec![false; seq_len];
        for dom in domains {
            if matches!(
                dom.modality.disorder_overlay_policy(),
                DisorderOverlayPolicy::PredictedSelf { .. }
            ) {
                low_plddt_finite.fill(false);
                mark_domain_modeled_residues(dom, &mut modeled, Some(&mut low_plddt_finite));
                for seg in dom.residue_map.segments() {
                    let seg_s = seg.construct_start0.max(span_s0);
                    let seg_e = seg.construct_start0.saturating_add(seg.len).min(span_e0);
                    if seg_s < seg_e {
                        pvault_3d::hse::smooth_predicted_plddt_modeled_mask(
                            &mut modeled,
                            &low_plddt_finite,
                            seg_s,
                            seg_e,
                        );
                    }
                }
            }
        }
        let mut abstained_low_res = vec![false; seq_len];
        let mut trusted_exp = vec![false; seq_len];
        for dom in domains {
            if matches!(
                dom.modality.disorder_overlay_policy(),
                DisorderOverlayPolicy::ExperimentalLiteralCoordinates
            ) {
                let is_low_res =
                    dom.modality.sidechain_authority() == SidechainAuthority::AbstainLowRes;
                let mut dom_modeled = vec![false; seq_len];
                mark_domain_modeled_residues(dom, &mut dom_modeled, None);
                for q0 in 0..seq_len {
                    if dom_modeled[q0] {
                        modeled[q0] = true;
                        if is_low_res {
                            if !trusted_exp[q0] {
                                abstained_low_res[q0] = true;
                            }
                        } else {
                            trusted_exp[q0] = true;
                            abstained_low_res[q0] = false;
                        }
                    }
                }
            }
        }
        (modeled, abstained_low_res)
    }

    /// Computes a per-residue mask (`0..seq_len`) marking construct positions modeled on an
    /// authoritative experimental `PV3DSSB1` provenance domain
    /// (`DisulfideRecordAuthority::AuthoritativeStructure && SidechainAuthority != AbstainLowRes`,
    /// `INV-P3D-MMCIF-SSBOND-1`). Strictly `false` on AFDB, predicted, sequence-only, and
    /// low-resolution abstained domains.
    #[must_use]
    pub(crate) fn compute_authoritative_ssbond_mask(
        domains: &[ProjectedDomain3d],
        seq_len: usize,
    ) -> Vec<bool> {
        let mut auth_mask = vec![false; seq_len];
        if seq_len == 0 || domains.is_empty() {
            return auth_mask;
        }
        for dom in domains {
            let authority = pvault_core::types::DisulfideRecordAuthority::from_is_experimental(
                dom.modality.is_experimental(),
            );
            if authority.is_authoritative()
                && dom.modality.sidechain_authority() != SidechainAuthority::AbstainLowRes
            {
                mark_domain_modeled_residues(dom, &mut auth_mask, None);
            }
        }
        auth_mask
    }

    /// Shared post-cleavage target-core modeled mask (`compute_target_core_modeled_mask`) used
    /// identically by `reconcile_surface_template_coverage_for_spans` and `compute_unmodeled_3d_spans`
    /// so `template_coverage_pct == Some(100) <==> unmodeled_3d_spans.is_empty()` across both
    /// single-template (`N = 1`) and composite 3D (`N >= 2`) chains (`INV-6`).
    fn compute_target_core_modeled_mask(
        &self,
        seq_len: usize,
        target_core_span: Option<ConstructSpan1>,
        mature_bridge_span: Option<ConstructSpan1>,
    ) -> Option<(Vec<bool>, usize, usize)> {
        if seq_len == 0 || self.domains.is_empty() || self.surface_audit.is_none() {
            return None;
        }
        let (core_start0, core_end0) = match target_core_span {
            Some(sp) => {
                let s0 = usize::from(sp.start_1based().saturating_sub(1)).min(seq_len);
                let e0 = usize::from(sp.end_1based()).min(seq_len);
                if s0 >= e0 {
                    return None;
                }
                (s0, e0)
            }
            None => (0, seq_len),
        };
        let bridge_span = mature_bridge_span.or(target_core_span);
        let (modeled, _) =
            Self::compute_modeled_and_abstained_masks(&self.domains, seq_len, bridge_span);
        Some((modeled, core_start0, core_end0))
    }

    /// Reconciles `surface_audit.template_coverage_pct` and `template_target_coverage_pct` strictly
    /// on the post-cleavage target-core denominator (`target_core_span`, or `1..=expressed_len`
    /// when `None`) across all projected domains (`N = 1` and `N >= 2`), guaranteeing exact
    /// bijection `template_coverage_pct == Some(100) <==> unmodeled_3d_spans.is_empty()`
    /// (`INV-6`, `INV-W9-SOLVED-TIER-BIDIR-4`).
    pub(crate) fn reconcile_surface_template_coverage_for_spans(
        &mut self,
        expressed_len: usize,
        cargo_span_opt: Option<ConstructSpan1>,
        mature_bridge_span: Option<ConstructSpan1>,
    ) {
        if self.surface_audit.is_none() {
            return;
        }
        let next_pct = self
            .compute_target_core_modeled_mask(expressed_len, cargo_span_opt, mature_bridge_span)
            .and_then(|(modeled, core_start0, core_end0)| {
                let cargo_len = core_end0.saturating_sub(core_start0);
                let mapped_cargo = modeled[core_start0..core_end0]
                    .iter()
                    .filter(|&&m| m)
                    .count();
                cargo_coverage_pct_u8(mapped_cargo, cargo_len)
            });
        let next_target_pct = Self::compute_template_target_coverage_pct(&self.domains);
        if let Some(ref mut surf) = self.surface_audit {
            surf.template_coverage_pct = next_pct;
            surf.template_target_coverage_pct = next_target_pct;
        }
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
        self.ambiguous_cryoem_disulfide_pairs = self
            .ambiguous_cryoem_disulfide_pairs
            .iter()
            .copied()
            .filter_map(|(a, b)| {
                Some((
                    shift_pos1(a, offset0, max_len)?,
                    shift_pos1(b, offset0, max_len)?,
                ))
            })
            .collect();
        self.excised_disulfide_partners.retain_mut(|entry| {
            if let Some(pos) = shift_pos1(entry.construct_cys_1based, offset0, max_len) {
                entry.construct_cys_1based = pos;
                entry.construct_partner_pos1 = entry
                    .construct_partner_pos1
                    .and_then(|p| shift_pos1(p, offset0, max_len));
                true
            } else {
                false
            }
        });
        for entry in &mut self.excised_active_sites {
            entry.rebase_spans(offset0, max_len);
        }
        rebase_construct_frame_mask(&mut self.cofactor_pocket_mask, offset0, max_len);
        rebase_construct_frame_mask(&mut self.resolved_3d_mask, offset0, max_len);
        rebase_site_track(&mut self.site_track, offset0, max_len);
    }

    /// Computes factual 1-based closed expressed-construct spans absent from resolved 3D coordinates
    /// (literal complement of mapped finite-Cα atoms for experimental PDB/EM/NMR domains) or
    /// absent / low-`pLDDT` disordered (strictly when a predicted model IS the domain template),
    /// unioning coverage across all projected domains and scoping strictly to `target_core_span`
    /// (`1..=seq_len` when `None`) so cleaved signal peptides and N/C affinity tags never leak into
    /// `unmodeled_3d_spans` or `LONG_UNMODELED_OR_DISORDERED_3D`.
    ///
    /// Returns an empty `Vec` when `seq_len == 0`, `target_core_span` clamps empty, or no 3D domain
    /// is resolved (`surface_audit.is_none()` or `domains.is_empty()`), never falling back to 1D
    /// disorder guesses.
    #[must_use]
    pub(crate) fn compute_unmodeled_3d_spans(
        &self,
        seq_len: usize,
        target_core_span: Option<ConstructSpan1>,
        mature_bridge_span: Option<ConstructSpan1>,
    ) -> Vec<ConstructSpan1> {
        let Some((modeled, core_start0, core_end0)) =
            self.compute_target_core_modeled_mask(seq_len, target_core_span, mature_bridge_span)
        else {
            return Vec::new();
        };
        merge_unmodeled_mask_to_spans1(&modeled, core_start0, core_end0)
    }
}

/// Shared exact integer-floor post-cleavage cargo coverage percentage (`0..=100`, `None` when
/// `cargo_len == 0`), guaranteeing `Some(100) <==> mapped >= cargo_len` (`INV-6`).
#[inline]
#[must_use]
pub(crate) fn cargo_coverage_pct_u8(mapped: usize, cargo_len: usize) -> Option<u8> {
    if cargo_len == 0 {
        return None;
    }
    let pct = mapped
        .min(cargo_len)
        .saturating_mul(100)
        .checked_div(cargo_len)
        .unwrap_or(0)
        .min(100);
    u8::try_from(pct).ok()
}

/// Canonical `AlphaFold2` very-low-confidence disorder cutoff (`pLDDT < 50`, Jumper et al. 2021)
/// for compact globular folds (`GlobularCompact`).
const PLDDT_MODELED_FLOOR_GLOBULAR: u8 = 50;
/// `AlphaFold2` confident-fold cutoff (`pLDDT < 70`, Piovesan et al. 2022 *Protein Sci.*) applied
/// strictly on `NonGlobularExtended` predicted chains lacking a compact tertiary core (Lobanov et
/// al. 2008), capturing micelle-/partner-induced α-helices and flexible IDR tails without false
/// positives on globular loops.
const PLDDT_MODELED_FLOOR_NON_GLOBULAR: u8 = 70;

fn mark_domain_modeled_residues(
    dom: &ProjectedDomain3d,
    modeled: &mut [bool],
    mut low_plddt_finite: Option<&mut [bool]>,
) {
    let seq_len = modeled.len();
    let policy = dom.modality.disorder_overlay_policy();
    let quality = dom.template.quality_track();
    let atoms0 = &dom.template.atoms0;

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
            let is_modeled = match policy {
                DisorderOverlayPolicy::ExperimentalLiteralCoordinates => true,
                DisorderOverlayPolicy::PredictedSelf { floor } => {
                    quality.is_predicted_modeled_at(a_idx, floor)
                }
            };
            if is_modeled {
                modeled[q0] = true;
            } else if let Some(low_mask) = low_plddt_finite.as_deref_mut()
                && q0 < low_mask.len()
            {
                low_mask[q0] = true;
            }
        }
    }
}

/// Merges contiguous `false` runs in `modeled[core_start0..core_end0]` into strictly sorted,
/// disjoint, non-adjacent 1-based closed expressed-construct [`ConstructSpan1`] intervals bounded
/// strictly within `(core_start0 + 1)..=core_end0`.
#[must_use]
fn merge_unmodeled_mask_to_spans1(
    modeled: &[bool],
    core_start0: usize,
    core_end0: usize,
) -> Vec<ConstructSpan1> {
    let mut spans = Vec::new();
    let end = core_end0.min(modeled.len());
    let mut idx = core_start0.min(end);
    while idx < end {
        if modeled[idx] {
            idx += 1;
            continue;
        }
        let start0 = idx;
        while idx < end && !modeled[idx] {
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

pub(crate) fn rebase_site_track(
    track: &mut pvault_core::epistasis::PerResidue3dSiteTrack,
    offset0: usize,
    max_len: usize,
) {
    if track.entries.is_empty() || (offset0 == 0 && track.entries.len() == max_len) {
        return;
    }
    let mut shifted = vec![pvault_core::epistasis::Residue3dSiteEntry::default(); max_len];
    for (idx, mut entry) in track.entries.iter().copied().enumerate() {
        let Some(dst) = idx.checked_add(offset0).filter(|&d| d < max_len) else {
            continue;
        };
        // Enforce `INV-W8-3` partner-coordinate referential integrity (`1..=max_len`) on
        // bifurcated / N-tagged constructs by shifting `disulfide_partner_pos1` by `+offset0`
        // and clearing out-of-bounds partners to `None`.
        entry.disulfide_partner_pos1 = entry.disulfide_partner_pos1.and_then(|partner| {
            let shifted_partner = usize::from(partner.get()).checked_add(offset0)?;
            (shifted_partner <= max_len)
                .then(|| ConstructPos1::try_from_usize(shifted_partner))
                .flatten()
        });
        shifted[dst] = entry;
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
    surf.disulfide_pairs_truncated =
        surf.disulfide_pairs.len() < usize::from(surf.disulfide_pairs_total_count);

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

const MIN_COMPOSITE_DOMAIN_LEN: usize = 40;
const MIN_COMPOSITE_DOMAIN_IDENTITY_PCT: u8 = 40;
/// Minimum mapped residues (`28 aa`), identity (`>= 50%`), and DSSP regular secondary structure
/// (`>= 40%` helix + sheet) for a Pfam-anchored (`>= 40 aa` `.pdom`) non-heteromeric folded
/// experimental oligomerization / mini-domain (e.g., p53 `PF07710` `8UQR_A` `33 aa` homo-tetramer).
const MIN_PDOM_FOLDED_OLIGOMER_MAPPED_AA: usize = 28;
const MIN_PDOM_FOLDED_OLIGOMER_IDENTITY_PCT: u8 = 50;
const MIN_PDOM_FOLDED_OLIGOMER_REGULAR_SS_PCT: f32 = 40.0;
/// Minimum combined experimental globular-compact mapped residues (`100 aa` at `>= 50%` ID)
/// required to admit a multi-domain composite 3D projection on very large proteins whose whole-length
/// coverage falls below `50%` (e.g., BRCA2 `P51587`, `3,418 aa`, crystal DBD `1MIU` ~650 aa).
const MIN_LARGE_EXPERIMENTAL_COMPOSITE_MAPPED_AA: usize = 100;
const MIN_LARGE_EXPERIMENTAL_COMPOSITE_IDENTITY_PCT: u8 = 50;

/// Returns `true` iff `domains` satisfy either the standard `>= 50%` whole-construct composite
/// coverage floor OR the large experimental globular-compact multi-domain floor (`>= 100 aa`
/// mapped across `GlobularCompact` experimental PDB/EM/NMR domains at `>= 50%` projected 1D ID).
fn composite_domains_meet_coverage_floor(
    domains: &[AdmittedDomainTemplate<'_>],
    construct_len: usize,
) -> bool {
    let total_mapped: usize = domains
        .iter()
        .map(AdmittedDomainTemplate::total_mapped_residues)
        .sum();
    if total_mapped >= MIN_COMPOSITE_DOMAIN_LEN && total_mapped.saturating_mul(2) >= construct_len {
        return true;
    }
    let exp_globular_mapped: usize = domains
        .iter()
        .filter(|d| {
            d.modality.is_experimental()
                && classify_3d_fold_authority(&d.p3d) == GlobularFoldAuthority::GlobularCompact
                && !d.provenance_segments.is_empty()
                && d.provenance_segments
                    .iter()
                    .all(|seg| seg.identity_pct >= MIN_LARGE_EXPERIMENTAL_COMPOSITE_IDENTITY_PCT)
        })
        .map(AdmittedDomainTemplate::total_mapped_residues)
        .sum();
    exp_globular_mapped >= MIN_LARGE_EXPERIMENTAL_COMPOSITE_MAPPED_AA
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct PdomGapSpan {
    padded_span: ConstructSpan0,
    unpadded_span: ConstructSpan0,
}

impl PdomGapSpan {
    #[inline]
    const fn unpadded_len(self) -> usize {
        self.unpadded_span.len()
    }
}

/// Primary whole-construct 1D identity ceiling (`< 65%`) below which a multi-domain experimental
/// PDB composite (`>= 85%` weighted ID, strictly improving every primary-covered domain) overrides
/// a low-identity single-chain primary template (e.g., `7PKL_L` 42% vs. `6BI2` + `9CXL_B` on
/// Trastuzumab HC:LC; `INV-W8-7`).
const LOW_ID_PRIMARY_COMPOSITE_OVERRIDE_PCT: u8 = 65;
const HIGH_ID_COMPOSITE_OVERRIDE_MIN_WEIGHTED_ID_PCT: usize = 85;
/// Minimum template 1D identity (`>= 80%`) for reusing an already-admitted experimental domain
/// template across an uncovered tandem repeat (`INV-W8-7`).
const TANDEM_REPEAT_REUSE_MIN_ID_PCT: u8 = 80;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum WindowAdmissionPolicy {
    Standard,
    PdomAnchoredGapFill { unpadded_pdom_len: usize },
}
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
    crate::chain_eval::spine::templates::compute_template_rank_key(p3d, cov, None, policy)
}

/// Returns `true` iff `admitted` is an all-experimental multi-domain composite with mapped-weighted
/// 1D identity `>= 85%` that strictly beats `primary` on every domain covered by `primary` when
/// `primary` has `< 65%` whole-construct identity (`INV-W8-7`).
fn high_id_exp_composite_overrides_low_id_primary(
    admitted: &[AdmittedDomainTemplate<'_>],
    primary: &PrecomputedCluster3d,
    primary_proj: &AtomConstructProjection,
    construct_residues: &[Residue],
) -> bool {
    if admitted.len() < 2 {
        return false;
    }
    let mut total_mapped = 0usize;
    let mut weighted_id_sum = 0usize;
    for dom in admitted {
        if !dom.modality.is_experimental() || dom.provenance_segments.is_empty() {
            return false;
        }
        let dom_mapped: usize = dom
            .provenance_segments
            .iter()
            .map(|s| usize::from(s.mapped_residues))
            .sum();
        if dom_mapped == 0 {
            return false;
        }
        let dom_id_sum: usize = dom
            .provenance_segments
            .iter()
            .map(|s| usize::from(s.identity_pct) * usize::from(s.mapped_residues))
            .sum();
        let dom_weighted_id = dom_id_sum / dom_mapped;
        let prim_cov = PrimaryDomainCoverage::compute(
            primary,
            primary_proj,
            construct_residues,
            &dom.residue_map,
        );
        if prim_cov.mapped >= MIN_COMPOSITE_DOMAIN_LEN
            && dom_weighted_id <= usize::from(prim_cov.pct_id_1d())
        {
            return false;
        }
        total_mapped = total_mapped.saturating_add(dom_mapped);
        weighted_id_sum = weighted_id_sum.saturating_add(dom_id_sum);
    }
    total_mapped > 0
        && weighted_id_sum
            >= total_mapped.saturating_mul(HIGH_ID_COMPOSITE_OVERRIDE_MIN_WEIGHTED_ID_PCT)
}

/// Stage B non-circular dominance check (reflexive + dimensionally homogeneous): when
/// `spine.pre_resolved_3d` already covers all eligible domains at `>= 40%` id and `>= 50%`
/// coverage, admit composite 3D iff it strictly improves `TemplateRankKey` on at least one domain
/// with zero `TemplateRankKey` regression on any other domain — OR overrides a low-identity
/// (`< 65%`) primary with an all-experimental `>= 85%`-ID multi-domain PDB composite (`INV-W8-7`).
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
    let prim_whole_id = primary_proj
        .projected_identity_and_coverage(primary.active_3d_residues(), construct_residues, 0)
        .pct_id_1d;
    if prim_whole_id < LOW_ID_PRIMARY_COMPOSITE_OVERRIDE_PCT
        && high_id_exp_composite_overrides_low_id_primary(
            admitted,
            primary,
            primary_proj,
            construct_residues,
        )
    {
        return true;
    }
    let primary_cid_opt = primary.p3d_chain_id();
    let primary_total_mapped = (0..construct_residues.len())
        .filter(|&q0| primary_proj.construct_to_atom_usize(q0).is_some())
        .count();
    let primary_cov_target_pct = crate::chain_eval::spine::templates::exact_target_cov_pct(
        primary_total_mapped,
        primary.unsliced_atom_len(),
    );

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
        let prim_base = pvault_query::service::structure3d::TemplateRankKey::from_precomputed_3d(
            primary,
            prim_cov.pct_id_1d(),
            u16::try_from(prim_cov.mapped).unwrap_or(u16::MAX),
            prim_cov.effective_cov_pct(),
            primary_cov_target_pct,
        );
        let prim_key = match primary_cid_opt {
            Some(primary_cid) => prim_base.with_optional_ranking_policy(primary_cid, policy),
            None => prim_base,
        };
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
fn evaluate_window_template_admission_with_policy(
    p3d: &PrecomputedCluster3d,
    win_slice: &[Residue],
    residue_map: &DomainResidueMap,
    policy: WindowAdmissionPolicy,
    heteromeric: bool,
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
    if total_mapped == 0 {
        return None;
    }
    let overall_identity_pct = ((total_exact * 100) / total_mapped).min(100) as u8;
    let passes_standard = total_mapped >= MIN_COMPOSITE_DOMAIN_LEN
        && total_mapped * 2 >= win_len
        && overall_identity_pct >= MIN_COMPOSITE_DOMAIN_IDENTITY_PCT;
    let passes_pdom_oligomer = match policy {
        WindowAdmissionPolicy::Standard => false,
        WindowAdmissionPolicy::PdomAnchoredGapFill { unpadded_pdom_len } => {
            let is_exp = p3d
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental);
            is_exp
                && !heteromeric
                && total_mapped >= MIN_PDOM_FOLDED_OLIGOMER_MAPPED_AA
                && total_mapped.saturating_mul(2) >= unpadded_pdom_len
                && overall_identity_pct >= MIN_PDOM_FOLDED_OLIGOMER_IDENTITY_PCT
        }
    };
    if !passes_standard && !passes_pdom_oligomer {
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
        Some((_, _, segs)) => {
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
        (Some(c), Some(p)) => {
            if template_rank_key_for_domain(&p.0, &p.1, win_slice, policy)
                < template_rank_key_for_domain(&c.0, &c.1, win_slice, policy)
            {
                Some(p)
            } else {
                Some(c)
            }
        }
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_window_primary_match_with_policy(
        self,
        win_slice: &[Residue],
        residue_map: &DomainResidueMap,
        target_cid: Option<ClusterId>,
        structural_hits: &[pvault_storage::p3d::P3dStructuralSearchHitDto],
        monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference,
        policy: WindowAdmissionPolicy,
    ) -> Option<AdmittedWindowMatch> {
        let arc_p3d = self.resolve_primary_3d_template_only(&DualTrackTemplateResolveSpec {
            header: "",
            construct_slice: PolypeptideSlice::cropped(win_slice),
            sp_override: SignalPeptideOverride::curated_flag(false),
            leading_trim: pvault_query::service::colabfold::NeoNTermTrimProbe::None,
            target_cid,
            exact_member_anchor: None,
            structural_hits,
            monomer_pref,
        })?;
        let heteromeric =
            is_p3d_chain_heteromeric_assembly1(self.structure_vault().map(Arc::as_ref), &arc_p3d);
        let (proj, provenance_segments) = evaluate_window_template_admission_with_policy(
            &arc_p3d,
            win_slice,
            residue_map,
            policy,
            heteromeric,
        )?;
        Some((arc_p3d, proj, provenance_segments))
    }

    pub(crate) fn resolve_window_best_match(
        self,
        win_slice: &[Residue],
        residue_map: &DomainResidueMap,
        cluster_id: ClusterId,
        spine: &PrecomputedChainSpine,
        monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference,
    ) -> Option<AdmittedWindowMatch> {
        let mut admitted_match = self.resolve_window_primary_match_with_policy(
            win_slice,
            residue_map,
            Some(cluster_id),
            &[],
            monomer_pref,
            WindowAdmissionPolicy::Standard,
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
            let p1d_match = self.resolve_window_primary_match_with_policy(
                win_slice,
                residue_map,
                None,
                &p1d_hits,
                monomer_pref,
                WindowAdmissionPolicy::Standard,
            );
            let policy = self.template_ranking_policy(monomer_pref);
            admitted_match =
                select_better_window_match(admitted_match, p1d_match, win_slice, policy);
        }
        if admitted_match.is_none()
            && let Some(primary) = spine.pre_resolved_3d.as_ref()
            && !crate::chain_eval::frames::is_unmodeled_or_low_complexity_p3d_template(primary)
            && let Some((proj, provenance_segments)) =
                evaluate_window_template_admission_with_policy(
                    primary,
                    win_slice,
                    residue_map,
                    WindowAdmissionPolicy::Standard,
                    false,
                )
        {
            admitted_match = Some((Arc::clone(primary), proj, provenance_segments));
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
                upsert_observed_holo_ligand(&mut construct_verified_cofactor_spans, projected);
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
            sibling_apo_corroboration: holo.sibling_apo_corroboration,
            exp_pdb_cofactor_census: holo.exp_pdb_cofactor_census,
        }
    }
}

/// Maximum unmapped flank padding (`±10 aa`) added around an uncovered `.pdom` span during
/// single-cluster gap-fill, strictly clamped away from `primary_3d`-mapped positions and sibling
/// gap-fill intervals.
const PDOM_GAP_FILL_MAX_FLANK_AA: usize = 10;

/// Returns `true` iff a predicted template (`PredictedPlddt`) maps `>= 50%` of `win_len` onto
/// confidently folded residues (`pLDDT >= 70`, Piovesan et al. 2022), evaluating strictly in
/// domain-local coordinates regardless of distant IDR tails on the full-length model.
fn predicted_window_meets_plddt70_floor(
    p3d: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    win_len: usize,
) -> bool {
    let quality = p3d.quality_track();
    if win_len == 0 || !quality.is_predicted() {
        return false;
    }
    let mut high_conf = 0usize;
    for local_q0 in 0..win_len {
        if let Some(a_idx) = proj.construct_to_atom_usize(local_q0)
            && quality
                .decoded_predicted_plddt_at(a_idx)
                .is_some_and(|plddt| plddt >= PLDDT_MODELED_FLOOR_NON_GLOBULAR)
        {
            high_conf += 1;
        }
    }
    high_conf.saturating_mul(2) >= win_len
}

/// Checks whether a full-construct `afdb_disorder_track` contradicts a heteromeric experimental
/// composite 3D candidate strictly aggregated across `residue_map.segments()` (`< 50%` residues
/// at `pLDDT >= 70`), never sweeping excised inserts between discontinuous segments.
fn afdb_track_contradicts_folded_residue_map(
    afdb_track: &AfdbDisorderTrack,
    residue_map: &DomainResidueMap,
) -> bool {
    let span_len = residue_map.domain_len();
    let quality = afdb_track.p3d.quality_track();
    if span_len == 0 || !quality.is_predicted() {
        return false;
    }
    let mut mapped = 0usize;
    let mut high_conf = 0usize;
    for seg in residue_map.segments() {
        for q0 in seg.construct_start0..seg.construct_end0() {
            if let Some(a_idx) = afdb_track.projection.construct_to_atom_usize(q0)
                && let Some(plddt) = quality.decoded_predicted_plddt_at(a_idx)
            {
                mapped += 1;
                if plddt >= PLDDT_MODELED_FLOOR_NON_GLOBULAR {
                    high_conf += 1;
                }
            }
        }
    }
    mapped.saturating_mul(2) >= span_len && high_conf.saturating_mul(2) < mapped
}

/// Checks whether a full-construct `afdb_disorder_track` contradicts an experimental candidate's
/// **actually mapped** residues (`< 50%` of mapped residues at `pLDDT >= 70`), used for compact
/// Pfam-anchored non-heteromeric folded oligomers so unmapped IDR flank padding never causes a
/// false disorder contradiction.
fn afdb_track_contradicts_mapped_residues(
    afdb_track: &AfdbDisorderTrack,
    residue_map: &DomainResidueMap,
    proj: &AtomConstructProjection,
) -> bool {
    let quality = afdb_track.p3d.quality_track();
    if !quality.is_predicted() {
        return false;
    }
    let mut mapped = 0usize;
    let mut high_conf = 0usize;
    for seg in residue_map.segments() {
        for rel in 0..seg.len {
            let local_q0 = seg.local_start0 + rel;
            if proj.construct_to_atom_usize(local_q0).is_none() {
                continue;
            }
            let q0 = seg.construct_start0 + rel;
            if let Some(a_idx) = afdb_track.projection.construct_to_atom_usize(q0)
                && let Some(plddt) = quality.decoded_predicted_plddt_at(a_idx)
            {
                mapped += 1;
                if plddt >= PLDDT_MODELED_FLOOR_NON_GLOBULAR {
                    high_conf += 1;
                }
            }
        }
    }
    mapped > 0 && high_conf.saturating_mul(2) < mapped
}

fn exp_template_has_folded_oligomer_authority(
    p3d: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    residue_map: &DomainResidueMap,
    heteromeric: bool,
    afdb_track: Option<&AfdbDisorderTrack>,
) -> bool {
    if heteromeric {
        return false;
    }
    let dssp = p3d.dssp();
    let regular_ss_pct = dssp.helix_pct + dssp.sheet_pct;
    let folded_ss = classify_3d_fold_authority(p3d) == GlobularFoldAuthority::GlobularCompact
        || (regular_ss_pct.is_finite()
            && regular_ss_pct >= MIN_PDOM_FOLDED_OLIGOMER_REGULAR_SS_PCT);
    folded_ss
        && !afdb_track.is_some_and(|t| afdb_track_contradicts_mapped_residues(t, residue_map, proj))
}

/// Symmetric composite-3D fold-authority gate shared across both `try_admit_composite_3d_domains`
/// and `try_admit_pdom_gap_fill_domains` (`INV-4`):
/// - Experimental templates require `GlobularCompact` (or folded non-heteromeric regular-SS
///   oligomer authority under [`WindowAdmissionPolicy::PdomAnchoredGapFill`]) and zero AFDB
///   `pLDDT < 70` contradiction.
/// - Predicted templates (`PredictedPlddt`) require `>= 50%` of the window at `pLDDT >= 70`.
fn window_template_passes_fold_authority_with_policy(
    p3d: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    win_len: usize,
    residue_map: &DomainResidueMap,
    heteromeric: bool,
    afdb_track: Option<&AfdbDisorderTrack>,
    policy: WindowAdmissionPolicy,
) -> bool {
    let is_exp = p3d
        .resolved_3d
        .structure_source
        .is_some_and(StructureSource::is_experimental);
    if is_exp {
        let contradicted_idr = heteromeric
            && afdb_track
                .is_some_and(|t| afdb_track_contradicts_folded_residue_map(t, residue_map));
        if classify_3d_fold_authority(p3d) == GlobularFoldAuthority::GlobularCompact
            && !contradicted_idr
        {
            return true;
        }
        matches!(policy, WindowAdmissionPolicy::PdomAnchoredGapFill { .. })
            && exp_template_has_folded_oligomer_authority(
                p3d,
                proj,
                residue_map,
                heteromeric,
                afdb_track,
            )
    } else {
        p3d.quality_track().is_predicted()
            && predicted_window_meets_plddt70_floor(p3d, proj, win_len)
    }
}

/// Zero-allocation $O(L)$ fast-path check returning `true` iff `primary_proj` leaves at least one
/// maximal contiguous unmapped construct run of length `>= MIN_COMPOSITE_DOMAIN_LEN` (`40 aa`)
/// (`INV-W8-7`). Keeps full-coverage experimental chains (`CAH2 P00918`) at zero extra `.p3d` I/O.
fn has_unmapped_construct_gap_ge_min(
    primary_proj: &AtomConstructProjection,
    construct_len: usize,
) -> bool {
    let mut run_len = 0usize;
    for q0 in 0..construct_len {
        if primary_proj.construct_to_atom_usize(q0).is_none() {
            run_len += 1;
            if run_len >= MIN_COMPOSITE_DOMAIN_LEN {
                return true;
            }
        } else {
            run_len = 0;
        }
    }
    false
}

/// Collects sorted, pairwise disjoint maximal construct intervals of length
/// `>= MIN_COMPOSITE_DOMAIN_LEN` (`40 aa`) that are unmapped by `primary_proj` AND outside every
/// span in `already_admitted` (`INV-W8-7`, `INV-5`).
fn collect_remaining_unmapped_tandem_gaps(
    primary_proj: &AtomConstructProjection,
    construct_len: usize,
    already_admitted: &[ConstructSpan0],
) -> Vec<ConstructSpan0> {
    let mut out = Vec::new();
    let mut run_start: Option<usize> = None;
    let mut flush = |rs: usize, re: usize| {
        if re.saturating_sub(rs) >= MIN_COMPOSITE_DOMAIN_LEN
            && let Some(sp) = ConstructSpan0::from_half_open_usize(rs, re)
        {
            out.push(sp);
        }
    };
    for q0 in 0..construct_len {
        let covered = primary_proj.construct_to_atom_usize(q0).is_some()
            || already_admitted
                .iter()
                .any(|sp| q0 >= sp.start_usize() && q0 < sp.end_usize());
        if !covered {
            run_start.get_or_insert(q0);
        } else if let Some(rs) = run_start.take() {
            flush(rs, q0);
        }
    }
    if let Some(rs) = run_start {
        flush(rs, construct_len);
    }
    out
}

/// Zero-allocation fast-path scan over Stage-1 `.pdom` spans returning sorted,
/// non-overlapping 0-based [`PdomGapSpan`]s (`unpadded_span` + padded [`ConstructSpan0`]) for
/// folded domains (`len >= 40 aa`) with `< 25%` coverage by `primary_proj`, strictly disjoint
/// from all `primary_proj`-mapped positions.
fn collect_uncovered_pdom_gap_spans(
    pdom_spans: &[crate::linkers_orthologs::LabeledDomainSpan],
    primary_proj: &AtomConstructProjection,
    construct_len: usize,
) -> Vec<PdomGapSpan> {
    let mut raw: Vec<ConstructSpan0> = Vec::new();
    for sp in pdom_spans {
        let s0 = usize::from(sp.span.start_1based().saturating_sub(1)).min(construct_len);
        let e0 = usize::from(sp.span.end_1based()).min(construct_len);
        let dom_len = e0.saturating_sub(s0);
        if dom_len < MIN_COMPOSITE_DOMAIN_LEN {
            continue;
        }
        let mapped = (s0..e0)
            .filter(|&q0| primary_proj.construct_to_atom_usize(q0).is_some())
            .count();
        if mapped.saturating_mul(4) < dom_len
            && let Some(cs) = ConstructSpan0::from_half_open_usize(s0, e0)
        {
            raw.push(cs);
        }
    }
    if raw.is_empty() {
        return Vec::new();
    }
    raw.sort_unstable_by(|a, b| {
        a.start_usize()
            .cmp(&b.start_usize())
            .then_with(|| b.len().cmp(&a.len()))
    });
    let mut non_overlapping: Vec<ConstructSpan0> = Vec::with_capacity(raw.len());
    for sp in raw {
        if non_overlapping
            .last()
            .is_some_and(|prev| sp.start_usize() < prev.end_usize())
        {
            continue;
        }
        non_overlapping.push(sp);
    }
    let mut out = Vec::with_capacity(non_overlapping.len());
    for (idx, &sp) in non_overlapping.iter().enumerate() {
        let (s0, e0) = (sp.start_usize(), sp.end_usize());
        let prev_limit = out
            .last()
            .map_or(0, |g: &PdomGapSpan| g.padded_span.end_usize());
        let next_limit = non_overlapping
            .get(idx + 1)
            .map_or(construct_len, |ns| ns.start_usize());
        // Select the longest contiguous sub-run inside `[s0, e0)` strictly excluding every
        // `primary_proj`-mapped residue (trims mapped boundary residues and excludes any stray
        // interior mapped island BEFORE flank padding, upholding `INV-5` disjointness).
        let (mut adj_s0, mut adj_e0) = (s0, s0);
        let mut run_start: Option<usize> = None;
        for q0 in s0..e0 {
            if primary_proj.construct_to_atom_usize(q0).is_none() {
                run_start.get_or_insert(q0);
            } else if let Some(rs) = run_start.take()
                && q0.saturating_sub(rs) > adj_e0.saturating_sub(adj_s0)
            {
                adj_s0 = rs;
                adj_e0 = q0;
            }
        }
        if let Some(rs) = run_start
            && e0.saturating_sub(rs) > adj_e0.saturating_sub(adj_s0)
        {
            adj_s0 = rs;
            adj_e0 = e0;
        }
        let Some(unpadded_span) = ConstructSpan0::from_half_open_usize(adj_s0, adj_e0) else {
            continue;
        };
        // Only pad outward across unmapped flanks when the respective `.pdom` edge was NOT clipped
        // against a `primary_proj`-mapped boundary residue (`adj_s0 == s0` / `adj_e0 == e0`).
        if adj_s0 == s0 {
            let pad_lo = s0
                .saturating_sub(PDOM_GAP_FILL_MAX_FLANK_AA)
                .max(prev_limit);
            while adj_s0 > pad_lo && primary_proj.construct_to_atom_usize(adj_s0 - 1).is_none() {
                adj_s0 -= 1;
            }
        }
        if adj_e0 == e0 {
            let pad_hi = e0
                .saturating_add(PDOM_GAP_FILL_MAX_FLANK_AA)
                .min(next_limit);
            while adj_e0 < pad_hi && primary_proj.construct_to_atom_usize(adj_e0).is_none() {
                adj_e0 += 1;
            }
        }
        if adj_e0.saturating_sub(adj_s0) >= MIN_COMPOSITE_DOMAIN_LEN
            && let Some(padded_span) = ConstructSpan0::from_half_open_usize(adj_s0, adj_e0)
        {
            out.push(PdomGapSpan {
                padded_span,
                unpadded_span,
            });
        }
    }
    out
}

/// Collects pairwise disjoint `>= MIN_COMPOSITE_DOMAIN_LEN` (`40 aa`) `.pdom` spans and applies
/// midpoint-clamped `±PDOM_GAP_FILL_MAX_FLANK_AA` terminal envelope padding so Pfam-trimmed
/// terminal cysteines (e.g. HEWL `Cys127`) are captured without ever overlapping adjacent spans.
fn collect_disjoint_padded_pdom_spans(
    pdom_spans: &[crate::linkers_orthologs::LabeledDomainSpan],
    construct_len: usize,
) -> Vec<ConstructSpan0> {
    let mut raw: Vec<ConstructSpan0> = pdom_spans
        .iter()
        .filter_map(|d| {
            let s0 = usize::from(d.span.start_1based().saturating_sub(1)).min(construct_len);
            let e0 = usize::from(d.span.end_1based()).min(construct_len);
            (e0.saturating_sub(s0) >= MIN_COMPOSITE_DOMAIN_LEN)
                .then(|| ConstructSpan0::from_half_open_usize(s0, e0))
                .flatten()
        })
        .collect();
    raw.sort_unstable_by_key(|sp| (sp.start_usize(), core::cmp::Reverse(sp.end_usize())));
    let mut disjoint: Vec<ConstructSpan0> = Vec::with_capacity(raw.len());
    for sp in raw {
        if disjoint
            .last()
            .is_none_or(|prev| sp.start_usize() >= prev.end_usize())
        {
            disjoint.push(sp);
        }
    }
    let mut padded = Vec::with_capacity(disjoint.len());
    for (idx, &sp) in disjoint.iter().enumerate() {
        let (s0, e0) = (sp.start_usize(), sp.end_usize());
        let left_bound = if idx == 0 {
            0
        } else {
            let prev_e = disjoint[idx - 1].end_usize();
            prev_e.saturating_add(s0.saturating_sub(prev_e) / 2)
        };
        let right_bound = if idx + 1 == disjoint.len() {
            construct_len
        } else {
            let next_s = disjoint[idx + 1].start_usize();
            e0.saturating_add(next_s.saturating_sub(e0) / 2)
        };
        let pad_s0 = s0
            .saturating_sub(PDOM_GAP_FILL_MAX_FLANK_AA)
            .max(left_bound);
        let pad_e0 = e0
            .saturating_add(PDOM_GAP_FILL_MAX_FLANK_AA)
            .min(right_bound);
        if let Some(p) = ConstructSpan0::from_half_open_usize(pad_s0, pad_e0) {
            padded.push(p);
        }
    }
    padded
}

/// Computes `primary_proj`'s tight mapped construct extent `[first_mapped..=last_mapped]` minus
/// all sorted, disjoint `excluded` gap-fill spans (never sweeping unrelated unmapped terminal
/// overhangs into `primary_3d`).
fn subtract_spans_from_primary_mapped_extent(
    primary_proj: &AtomConstructProjection,
    construct_len: usize,
    excluded: &[ConstructSpan0],
) -> Vec<ConstructSpan0> {
    let mut first_mapped: Option<usize> = None;
    let mut last_mapped: usize = 0;
    for q0 in 0..construct_len {
        if primary_proj.construct_to_atom_usize(q0).is_some() {
            first_mapped.get_or_insert(q0);
            last_mapped = q0;
        }
    }
    let Some(start0) = first_mapped else {
        return Vec::new();
    };
    let end0 = last_mapped.saturating_add(1).min(construct_len);
    let mut cur = start0;
    let mut out = Vec::with_capacity(excluded.len() + 1);
    for &ex in excluded {
        let (ex_s, ex_e) = (ex.start_usize(), ex.end_usize());
        if ex_e <= cur {
            continue;
        }
        if ex_s >= end0 {
            break;
        }
        if ex_s > cur
            && let Some(sp) = ConstructSpan0::from_half_open_usize(cur, ex_s)
        {
            out.push(sp);
        }
        cur = ex_e.max(cur);
    }
    if cur < end0
        && let Some(sp) = ConstructSpan0::from_half_open_usize(cur, end0)
    {
        out.push(sp);
    }
    out
}

struct PdomGapFillCtx<'a, 'evo> {
    construct_residues: &'a [Residue],
    spine: &'a PrecomputedChainSpine,
    stage2: &'evo ChainHomologyStage2,
    parent_redox_ctx: SecretoryRedoxContext,
    monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference,
}

enum GapFillAfdbSlot<'a, 'evo, S: VaultStorage> {
    Borrowed(Option<&'a AfdbDisorderTrack>),
    Unresolved {
        svc: crate::AuditSvc<'a, S>,
        primary_arc: &'a Arc<PrecomputedCluster3d>,
        ctx: &'a PdomGapFillCtx<'a, 'evo>,
    },
    Resolved(AfdbDisorderTrack),
    Absent,
}

impl<'a, 'evo, S: VaultStorage> GapFillAfdbSlot<'a, 'evo, S> {
    #[inline]
    fn lazy(
        svc: crate::AuditSvc<'a, S>,
        primary_arc: &'a Arc<PrecomputedCluster3d>,
        ctx: &'a PdomGapFillCtx<'a, 'evo>,
    ) -> Self {
        if let Some(track) = ctx.spine.core.afdb_disorder_track.as_ref() {
            Self::Borrowed(Some(track))
        } else {
            Self::Unresolved {
                svc,
                primary_arc,
                ctx,
            }
        }
    }

    /// Resolves and caches the fallback AFDB disorder track at most once on demand (`INV-W8-7`).
    fn get(&mut self) -> Option<&AfdbDisorderTrack> {
        if let Self::Unresolved {
            svc,
            primary_arc,
            ctx,
        } = *self
        {
            let ann = ctx.stage2.anchor.annotations();
            let exact_sid = ann.matched_seq_id.and_then(pvault_core::types::SeqId::new);
            *self = match svc.resolve_gap_fill_afdb_track(
                ctx.construct_residues,
                primary_arc,
                ann.cluster_id.and_then(pvault_core::types::ClusterId::new),
                exact_sid,
            ) {
                Some(track) => Self::Resolved(track),
                None => Self::Absent,
            };
        }
        match self {
            Self::Borrowed(opt) => *opt,
            Self::Resolved(track) => Some(track),
            Self::Absent | Self::Unresolved { .. } => None,
        }
    }
}

/// Maximum unmapped template terminal overhang (`<= 25 aa`) eligible for terminal-template
/// unclipping into unowned adjacent construct residues (`INV-W9-TANDEM-COMPOSITE-7`).
const MAX_TERMINAL_TEMPLATE_UNCLIP_AA: usize = 25;
/// Minimum 1D sequence identity (`>= 85%`) required on both the base domain and newly unclipped
/// terminal overhang residues so linkers/unrelated flanks are never swallowed.
const MIN_TERMINAL_TEMPLATE_UNCLIP_ID_PCT: u8 = 85;

fn compute_unowned_flank_limits(
    admitted: &[AdmittedDomainTemplate<'_>],
    self_idx: usize,
    mapped_bounds: (usize, usize),
    construct_len: usize,
) -> (usize, usize) {
    let (self_s0, self_e0) = mapped_bounds;
    let mut left_limit = 0usize;
    let mut right_limit = construct_len;
    for (j, other) in admitted.iter().enumerate() {
        if j == self_idx {
            continue;
        }
        if other.provenance_segments.is_empty() {
            for oseg in other.residue_map.segments() {
                if oseg.construct_end0() <= self_s0 {
                    left_limit = left_limit.max(oseg.construct_end0());
                }
                if oseg.construct_start0 >= self_e0 {
                    right_limit = right_limit.min(oseg.construct_start0);
                }
            }
        } else {
            for prov in &other.provenance_segments {
                let os0 = usize::from(prov.query_span.start_1based().saturating_sub(1));
                let oe0 = usize::from(prov.query_span.end_1based());
                if oe0 <= self_s0 {
                    left_limit = left_limit.max(oe0);
                }
                if os0 >= self_e0 {
                    right_limit = right_limit.min(os0);
                }
            }
        }
    }
    (left_limit, right_limit)
}

/// Releases unmapped `±10 aa` padding slack on a contiguous composite domain before overhang
/// unclipping so neighboring clipped domains can reclaim genuinely unowned terminal residues
/// (`INV-W9-TANDEM-COMPOSITE-7`).
fn tighten_unmapped_flank_slack<'evo>(
    dom: &mut AdmittedDomainTemplate<'evo>,
    construct_residues: &[Residue],
    stage2: &'evo ChainHomologyStage2,
) {
    if dom.residue_map.segments().len() != 1 || dom.provenance_segments.len() != 1 {
        return;
    }
    let seg = dom.residue_map.segments()[0];
    let prov = &dom.provenance_segments[0];
    let ms0 = usize::from(prov.query_span.start_1based().saturating_sub(1));
    let me0 = usize::from(prov.query_span.end_1based());
    if ms0 <= seg.construct_start0 && me0 >= seg.construct_end0() {
        return;
    }
    if ms0 < seg.construct_start0 || me0 > seg.construct_end0() || ms0 >= me0 {
        return;
    }
    let tight_map = DomainResidueMap::contiguous(ms0, me0);
    let Some(tight_topo) = tight_map.to_topology_span(construct_residues.len()) else {
        return;
    };
    let tight_win = &construct_residues[ms0..me0];
    let heteromeric = dom.modality.is_heteromeric_assembly1();
    if let Some((tight_proj, tight_prov)) = evaluate_window_template_admission_with_policy(
        &dom.p3d,
        tight_win,
        &tight_map,
        WindowAdmissionPolicy::Standard,
        heteromeric,
    ) && tight_prov
        .first()
        .is_some_and(|p| p.mapped_residues >= prov.mapped_residues)
    {
        dom.topology = tight_topo;
        dom.residue_map = tight_map.clone();
        dom.proj = tight_proj;
        dom.provenance_segments = tight_prov;
        dom.evo = DomainEvoView::from_primary_stage2_for_window(stage2, &tight_map);
    }
}

fn try_unclip_single_domain_overhang<'evo>(
    dom: &mut AdmittedDomainTemplate<'evo>,
    seg: DomainResidueSegment,
    orig_prov: &ProjectedDomainTemplateDto,
    cand_bounds: (usize, usize),
    construct_residues: &[Residue],
    stage2: &'evo ChainHomologyStage2,
) {
    let (cand_s0, cand_e0) = cand_bounds;
    let cand_map = DomainResidueMap::contiguous(cand_s0, cand_e0);
    let cand_win = &construct_residues[cand_s0..cand_e0];
    let heteromeric = dom.modality.is_heteromeric_assembly1();
    let Some((cand_proj, cand_prov)) = evaluate_window_template_admission_with_policy(
        &dom.p3d,
        cand_win,
        &cand_map,
        WindowAdmissionPolicy::Standard,
        heteromeric,
    ) else {
        return;
    };
    let Some(new_seg_prov) = cand_prov.first() else {
        return;
    };
    if new_seg_prov.mapped_residues <= orig_prov.mapped_residues {
        return;
    }
    let tpl_res = dom.p3d.active_3d_residues();
    let mut extra_mapped = 0usize;
    let mut extra_exact = 0usize;
    for (rel, &q_res) in cand_win.iter().enumerate() {
        let q0 = cand_s0 + rel;
        if q0 >= seg.construct_start0 && q0 < seg.construct_end0() {
            continue;
        }
        if let Some(a_idx) = cand_proj.construct_to_atom_usize(rel)
            && let Some(&t_res) = tpl_res.get(a_idx)
        {
            extra_mapped += 1;
            if t_res == q_res {
                extra_exact += 1;
            }
        }
    }
    if extra_mapped == 0
        || extra_exact.saturating_mul(100)
            < extra_mapped.saturating_mul(usize::from(MIN_TERMINAL_TEMPLATE_UNCLIP_ID_PCT))
    {
        return;
    }
    // Re-tighten to the exact mapped query_span so unmapped linker residues remain unowned.
    let tight_s0 = usize::from(new_seg_prov.query_span.start_1based().saturating_sub(1))
        .max(cand_s0)
        .min(cand_e0);
    let tight_e0 = usize::from(new_seg_prov.query_span.end_1based())
        .max(tight_s0)
        .min(cand_e0);
    let tight_map = DomainResidueMap::contiguous(tight_s0, tight_e0);
    let Some(tight_topo) = tight_map.to_topology_span(construct_residues.len()) else {
        return;
    };
    let tight_win = &construct_residues[tight_s0..tight_e0];
    let Some((tight_proj, tight_prov)) = evaluate_window_template_admission_with_policy(
        &dom.p3d,
        tight_win,
        &tight_map,
        WindowAdmissionPolicy::Standard,
        heteromeric,
    ) else {
        return;
    };
    if tight_prov
        .first()
        .is_some_and(|p| p.mapped_residues > orig_prov.mapped_residues)
    {
        dom.topology = tight_topo;
        dom.residue_map = tight_map.clone();
        dom.proj = tight_proj;
        dom.provenance_segments = tight_prov;
        dom.evo = DomainEvoView::from_primary_stage2_for_window(stage2, &tight_map);
    }
}

/// Expands clipped contiguous composite `.pdom` windows into unowned adjacent construct residues
/// whenever a high-identity (`>= 85%`) template has `<= 25 aa` unmapped terminal atoms that match
/// the adjacent construct residues at `>= 85%` identity (`INV-W9-TANDEM-COMPOSITE-7`).
fn unclip_composite_terminal_overhangs<'evo>(
    admitted: &mut [AdmittedDomainTemplate<'evo>],
    construct_residues: &[Residue],
    stage2: &'evo ChainHomologyStage2,
) {
    let construct_len = construct_residues.len();
    for dom in admitted.iter_mut() {
        tighten_unmapped_flank_slack(dom, construct_residues, stage2);
    }
    admitted.sort_unstable_by_key(|d| {
        d.residue_map
            .segments()
            .first()
            .map_or(usize::MAX, |s| s.construct_start0)
    });
    for i in 0..admitted.len() {
        let Some(&seg) = (admitted[i].residue_map.segments().len() == 1)
            .then(|| admitted[i].residue_map.segments().first())
            .flatten()
        else {
            continue;
        };
        let Some(orig_prov) = (admitted[i].provenance_segments.len() == 1)
            .then(|| admitted[i].provenance_segments.first())
            .flatten()
            .cloned()
        else {
            continue;
        };
        if orig_prov.identity_pct < MIN_TERMINAL_TEMPLATE_UNCLIP_ID_PCT {
            continue;
        }
        let atoms_len = admitted[i].p3d.atoms0.len();
        let mut first_atom: Option<usize> = None;
        let mut last_atom: usize = 0;
        for local_q in 0..seg.len {
            if let Some(a_idx) = admitted[i].proj.construct_to_atom_usize(local_q) {
                first_atom = Some(first_atom.map_or(a_idx, |cur| cur.min(a_idx)));
                last_atom = last_atom.max(a_idx);
            }
        }
        let Some(fa) = first_atom else {
            continue;
        };
        let n_overhang = fa.min(MAX_TERMINAL_TEMPLATE_UNCLIP_AA);
        let c_overhang = atoms_len
            .saturating_sub(last_atom.saturating_add(1))
            .min(MAX_TERMINAL_TEMPLATE_UNCLIP_AA);
        if n_overhang == 0 && c_overhang == 0 {
            continue;
        }
        let mapped_s0 = usize::from(orig_prov.query_span.start_1based().saturating_sub(1));
        let mapped_e0 = usize::from(orig_prov.query_span.end_1based());
        let (left_limit, right_limit) =
            compute_unowned_flank_limits(admitted, i, (mapped_s0, mapped_e0), construct_len);
        let cand_s0 = mapped_s0.saturating_sub(n_overhang).max(left_limit);
        let cand_e0 = mapped_e0.saturating_add(c_overhang).min(right_limit);
        if cand_s0 == seg.construct_start0 && cand_e0 == seg.construct_end0() {
            continue;
        }
        try_unclip_single_domain_overhang(
            &mut admitted[i],
            seg,
            &orig_prov,
            (cand_s0, cand_e0),
            construct_residues,
            stage2,
        );
    }
}

#[inline]
fn mapped_contiguous_residue_slice<'a>(
    dom: &AdmittedDomainTemplate<'_>,
    construct_residues: &'a [Residue],
) -> Option<&'a [Residue]> {
    if dom.residue_map.segments().len() != 1 || dom.provenance_segments.len() != 1 {
        return None;
    }
    let sp = dom.provenance_segments[0].query_span;
    let s0 = usize::from(sp.start_1based().saturating_sub(1));
    let e0 = usize::from(sp.end_1based());
    (s0 < e0 && e0 <= construct_residues.len()).then(|| &construct_residues[s0..e0])
}

/// Deduplicates composite domain windows with identical mapped residue sequences so every copy of
/// a tandem repeat reuses the single highest-ranked `TemplateRankKey` template
/// (`INV-W9-TANDEM-COMPOSITE-7`, e.g., `2NWD_X` `100%` ID across all 4 copies of `4× Lysozyme`).
fn harmonize_identical_tandem_repeat_templates(
    admitted: &mut [AdmittedDomainTemplate<'_>],
    construct_residues: &[Residue],
    rank_policy: Option<pvault_query::service::structure3d::TemplateRankingPolicy<'_>>,
) {
    let n = admitted.len();
    if n < 2 {
        return;
    }
    let mut visited = vec![false; n];
    for i in 0..n {
        if visited[i] {
            continue;
        }
        let Some(slice_i) = mapped_contiguous_residue_slice(&admitted[i], construct_residues)
        else {
            continue;
        };
        if slice_i.len() < MIN_COMPOSITE_DOMAIN_LEN {
            continue;
        }
        let mut group = vec![i];
        visited[i] = true;
        for (j, dom_j) in admitted.iter().enumerate().skip(i + 1) {
            if !visited[j]
                && mapped_contiguous_residue_slice(dom_j, construct_residues) == Some(slice_i)
            {
                group.push(j);
                visited[j] = true;
            }
        }
        if group.len() < 2 {
            continue;
        }
        let best_idx = group
            .iter()
            .copied()
            .min_by_key(|&idx| {
                let win = admitted[idx]
                    .residue_map
                    .extract_residues(construct_residues);
                template_rank_key_for_domain(
                    &admitted[idx].p3d,
                    &admitted[idx].proj,
                    &win,
                    rank_policy,
                )
            })
            .unwrap_or(i);
        let best_p3d = Arc::clone(&admitted[best_idx].p3d);
        let best_mod = admitted[best_idx].modality;
        for &idx in &group {
            if idx == best_idx || is_same_p3d_template(&admitted[idx].p3d, &best_p3d) {
                continue;
            }
            let cur_mapped = admitted[idx].total_mapped_residues();
            let cur_id = admitted[idx]
                .provenance_segments
                .first()
                .map_or(0, |s| s.identity_pct);
            let win = admitted[idx]
                .residue_map
                .extract_residues(construct_residues);
            if let Some((new_proj, new_prov)) = evaluate_window_template_admission_with_policy(
                &best_p3d,
                &win,
                &admitted[idx].residue_map,
                WindowAdmissionPolicy::Standard,
                best_mod.is_heteromeric_assembly1(),
            ) {
                let new_mapped: usize = new_prov
                    .iter()
                    .map(|s| usize::from(s.mapped_residues))
                    .sum();
                let new_id = new_prov.first().map_or(0, |s| s.identity_pct);
                if new_mapped >= cur_mapped && new_id >= cur_id {
                    admitted[idx].p3d = Arc::clone(&best_p3d);
                    admitted[idx].modality = best_mod;
                    admitted[idx].proj = new_proj;
                    admitted[idx].provenance_segments = new_prov;
                }
            }
        }
    }
}

#[inline]
fn standard_fold_authority_needs_afdb(p3d: &PrecomputedCluster3d, heteromeric: bool) -> bool {
    heteromeric
        && p3d
            .resolved_3d
            .structure_source
            .is_some_and(StructureSource::is_experimental)
        && classify_3d_fold_authority(p3d) == GlobularFoldAuthority::GlobularCompact
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_p1d_gap_fill_candidate(
        self,
        win_res: &[Residue],
        residue_map: &DomainResidueMap,
        ctx: &PdomGapFillCtx<'_, '_>,
        gap_fill_afdb: Option<&AfdbDisorderTrack>,
        policy: WindowAdmissionPolicy,
    ) -> Option<(AdmittedWindowMatch, Domain3dModality)> {
        let p3d_reader = self.structure_vault().map(Arc::as_ref)?;
        let p1d_hits = self
            .search_3di_homologs(
                pvault_storage::p3d::P3dStructuralQueryInput::BySequenceOnly { residues: win_res },
                0,
                std::num::NonZeroU32::MIN.saturating_add(7),
            )
            .ok()?;
        if p1d_hits.is_empty() {
            return None;
        }
        let cand = self.resolve_window_primary_match_with_policy(
            win_res,
            residue_map,
            None,
            &p1d_hits,
            ctx.monomer_pref,
            policy,
        )?;
        let heteromeric = is_p3d_chain_heteromeric_assembly1(Some(p3d_reader), &cand.0);
        if !window_template_passes_fold_authority_with_policy(
            &cand.0,
            &cand.1,
            win_res.len(),
            residue_map,
            heteromeric,
            gap_fill_afdb,
            policy,
        ) {
            return None;
        }
        let modality =
            Domain3dModality::classify_with_reader(&cand.0, heteromeric, Some(p3d_reader));
        Some((cand, modality))
    }

    fn resolve_tandem_primary_gap_fill_candidate(
        self,
        primary_arc: &Arc<PrecomputedCluster3d>,
        win_res: &[Residue],
        residue_map: &DomainResidueMap,
        lazy_afdb: &mut GapFillAfdbSlot<'_, '_, S>,
    ) -> Option<(AdmittedWindowMatch, Domain3dModality)> {
        if crate::chain_eval::frames::is_unmodeled_or_low_complexity_p3d_template(primary_arc) {
            return None;
        }
        let (proj, provenance_segments) = evaluate_window_template_admission_with_policy(
            primary_arc,
            win_res,
            residue_map,
            WindowAdmissionPolicy::Standard,
            false,
        )?;
        let p3d_reader = self.structure_vault().map(Arc::as_ref);
        let heteromeric = is_p3d_chain_heteromeric_assembly1(p3d_reader, primary_arc);
        let gap_fill_afdb = if standard_fold_authority_needs_afdb(primary_arc, heteromeric) {
            lazy_afdb.get()
        } else {
            None
        };
        if !window_template_passes_fold_authority_with_policy(
            primary_arc,
            &proj,
            win_res.len(),
            residue_map,
            heteromeric,
            gap_fill_afdb,
            WindowAdmissionPolicy::Standard,
        ) {
            return None;
        }
        let modality = Domain3dModality::classify_with_reader(primary_arc, heteromeric, p3d_reader);
        Some((
            (Arc::clone(primary_arc), proj, provenance_segments),
            modality,
        ))
    }

    fn resolve_p1d_gap_fill_with_unpadded_fallback(
        self,
        gap: PdomGapSpan,
        tandem_found: bool,
        ctx: &PdomGapFillCtx<'_, '_>,
        gap_fill_afdb: Option<&AfdbDisorderTrack>,
        policy_gap: WindowAdmissionPolicy,
        residue_map: &mut DomainResidueMap,
    ) -> Option<(AdmittedWindowMatch, Domain3dModality)> {
        let win_res = residue_map.extract_residues(ctx.construct_residues);
        if let Some(found) = self.resolve_p1d_gap_fill_candidate(
            &win_res,
            residue_map,
            ctx,
            gap_fill_afdb,
            policy_gap,
        ) {
            return Some(found);
        }
        // Monotone unpadded `.pdom` fallback: if `±10 aa` flank padding inflated `win_res.len()`
        // so upstream `meets_construct_homology(padded_len)` dropped a `28..=ceil(padded_len/2)-1`
        // folded experimental oligomer (e.g., p53 `PF07710` `8UQR_A` `33 aa`), retry once on the
        // unpadded `.pdom` core span.
        if tandem_found
            || gap.unpadded_span == gap.padded_span
            || gap.unpadded_len() < MIN_COMPOSITE_DOMAIN_LEN
        {
            return None;
        }
        let unpad_map = DomainResidueMap::from_segments_0based(
            &[(
                gap.unpadded_span.start_usize(),
                gap.unpadded_span.end_usize(),
            )],
            ctx.construct_residues.len(),
        );
        let unpad_res = unpad_map.extract_residues(ctx.construct_residues);
        let found = self.resolve_p1d_gap_fill_candidate(
            &unpad_res,
            &unpad_map,
            ctx,
            gap_fill_afdb,
            policy_gap,
        )?;
        *residue_map = unpad_map;
        Some(found)
    }

    fn resolve_pdom_gap_fill_window<'evo>(
        self,
        gap: PdomGapSpan,
        primary_arc: Option<&Arc<PrecomputedCluster3d>>,
        ctx: &PdomGapFillCtx<'_, 'evo>,
        gap_fill_afdb: Option<&AfdbDisorderTrack>,
    ) -> Option<AdmittedDomainTemplate<'evo>> {
        let construct_len = ctx.construct_residues.len();
        let policy_gap = WindowAdmissionPolicy::PdomAnchoredGapFill {
            unpadded_pdom_len: gap.unpadded_len(),
        };
        let mut residue_map = DomainResidueMap::from_segments_0based(
            &[(gap.padded_span.start_usize(), gap.padded_span.end_usize())],
            construct_len,
        );
        let padded_win_res = residue_map.extract_residues(ctx.construct_residues);
        let tandem_primary = primary_arc.and_then(|arc| {
            let mut slot = GapFillAfdbSlot::Borrowed(gap_fill_afdb);
            self.resolve_tandem_primary_gap_fill_candidate(
                arc,
                &padded_win_res,
                &residue_map,
                &mut slot,
            )
        });
        let p1d_candidate = self.resolve_p1d_gap_fill_with_unpadded_fallback(
            gap,
            tandem_primary.is_some(),
            ctx,
            gap_fill_afdb,
            policy_gap,
            &mut residue_map,
        );
        let win_res = residue_map.extract_residues(ctx.construct_residues);
        let topology = residue_map.to_topology_span(construct_len)?;
        let policy = self.template_ranking_policy(ctx.monomer_pref);
        let best_exp_or_p1d = match (tandem_primary, p1d_candidate) {
            (Some(t), None) => Some(t),
            (None, Some(p)) => Some(p),
            (Some((t_match, t_mod)), Some((p_match, p_mod))) => {
                if template_rank_key_for_domain(&t_match.0, &t_match.1, &win_res, policy)
                    <= template_rank_key_for_domain(&p_match.0, &p_match.1, &win_res, policy)
                {
                    Some((t_match, t_mod))
                } else {
                    Some((p_match, p_mod))
                }
            }
            (None, None) => None,
        };
        let afdb_candidate = if best_exp_or_p1d
            .as_ref()
            .is_some_and(|(_, m)| m.is_experimental())
        {
            None
        } else {
            gap_fill_afdb.and_then(|track| {
                let (proj, provenance_segments) = evaluate_window_template_admission_with_policy(
                    &track.p3d,
                    &win_res,
                    &residue_map,
                    WindowAdmissionPolicy::Standard,
                    false,
                )?;
                if !predicted_window_meets_plddt70_floor(&track.p3d, &proj, win_res.len()) {
                    return None;
                }
                Some((
                    (Arc::clone(&track.p3d), proj, provenance_segments),
                    Domain3dModality::PredictedApo {
                        fold: GlobularFoldAuthority::GlobularCompact,
                    },
                ))
            })
        };
        let ((p3d, proj, provenance_segments), modality) = match (best_exp_or_p1d, afdb_candidate) {
            (Some(p), None) => p,
            (None, Some(a)) => a,
            (Some((p_match, p_mod)), Some((a_match, a_mod))) => {
                if template_rank_key_for_domain(&p_match.0, &p_match.1, &win_res, policy)
                    <= template_rank_key_for_domain(&a_match.0, &a_match.1, &win_res, policy)
                {
                    (p_match, p_mod)
                } else {
                    (a_match, a_mod)
                }
            }
            (None, None) => return None,
        };
        Some(AdmittedDomainTemplate {
            topology,
            residue_map: residue_map.clone(),
            p3d,
            modality,
            proj,
            provenance_segments,
            evo: DomainEvoView::from_primary_stage2_for_window(ctx.stage2, &residue_map),
            holo: None,
            from_primary_spine: false,
            surface_eligible: true,
        })
    }

    fn resolve_tandem_reuse_for_unmapped_gap<'evo>(
        self,
        gap_span: ConstructSpan0,
        candidate_templates: &[Arc<PrecomputedCluster3d>],
        ctx: &PdomGapFillCtx<'_, 'evo>,
        lazy_afdb: &mut GapFillAfdbSlot<'_, '_, S>,
    ) -> Option<AdmittedDomainTemplate<'evo>> {
        let construct_len = ctx.construct_residues.len();
        let residue_map = DomainResidueMap::from_segments_0based(
            &[(gap_span.start_usize(), gap_span.end_usize())],
            construct_len,
        );
        let topology = residue_map.to_topology_span(construct_len)?;
        let win_res = residue_map.extract_residues(ctx.construct_residues);
        let rank_policy = self.template_ranking_policy(ctx.monomer_pref);
        let mut best: Option<(
            pvault_query::service::structure3d::TemplateRankKey,
            AdmittedWindowMatch,
            Domain3dModality,
        )> = None;
        for cand_arc in candidate_templates {
            let Some((m, modality)) = self.resolve_tandem_primary_gap_fill_candidate(
                cand_arc,
                &win_res,
                &residue_map,
                lazy_afdb,
            ) else {
                continue;
            };
            let key = template_rank_key_for_domain(&m.0, &m.1, &win_res, rank_policy);
            if best.as_ref().is_none_or(|(prev_k, _, _)| key < *prev_k) {
                best = Some((key, m, modality));
            }
        }
        let (_, (p3d, proj, provenance_segments), modality) = best?;
        Some(AdmittedDomainTemplate {
            topology,
            residue_map: residue_map.clone(),
            p3d,
            modality,
            proj,
            provenance_segments,
            evo: DomainEvoView::from_primary_stage2_for_window(ctx.stage2, &residue_map),
            holo: None,
            from_primary_spine: false,
            surface_eligible: true,
        })
    }

    fn build_trimmed_primary_gap_fill_domain<'evo>(
        self,
        primary_arc: &Arc<PrecomputedCluster3d>,
        primary_proj: &AtomConstructProjection,
        admitted_spans: &[ConstructSpan0],
        primary_surface_eligible: bool,
        ctx: &PdomGapFillCtx<'_, 'evo>,
        lazy_afdb: &mut GapFillAfdbSlot<'_, '_, S>,
    ) -> Option<AdmittedDomainTemplate<'evo>> {
        let construct_len = ctx.construct_residues.len();
        let primary_segs: Vec<(usize, usize)> =
            subtract_spans_from_primary_mapped_extent(primary_proj, construct_len, admitted_spans)
                .into_iter()
                .map(|sp| (sp.start_usize(), sp.end_usize()))
                .collect();
        if primary_segs.is_empty() {
            return None;
        }
        let primary_map = DomainResidueMap::from_segments_0based(&primary_segs, construct_len);
        let primary_topology = primary_map.to_topology_span(construct_len)?;
        let primary_win = primary_map.extract_residues(ctx.construct_residues);
        let (trimmed_proj, trimmed_prov) = evaluate_window_template_admission_with_policy(
            primary_arc,
            &primary_win,
            &primary_map,
            WindowAdmissionPolicy::Standard,
            false,
        )?;
        let p3d_reader = self.structure_vault().map(Arc::as_ref);
        let primary_heteromeric = is_p3d_chain_heteromeric_assembly1(p3d_reader, primary_arc);
        if !primary_surface_eligible {
            let gap_fill_afdb =
                if standard_fold_authority_needs_afdb(primary_arc, primary_heteromeric) {
                    lazy_afdb.get()
                } else {
                    None
                };
            if !window_template_passes_fold_authority_with_policy(
                primary_arc,
                &trimmed_proj,
                primary_win.len(),
                &primary_map,
                primary_heteromeric,
                gap_fill_afdb,
                WindowAdmissionPolicy::Standard,
            ) {
                return None;
            }
        }
        Some(AdmittedDomainTemplate {
            topology: primary_topology,
            residue_map: primary_map.clone(),
            p3d: Arc::clone(primary_arc),
            modality: Domain3dModality::classify_with_reader(
                primary_arc,
                primary_heteromeric,
                p3d_reader,
            ),
            proj: trimmed_proj,
            provenance_segments: trimmed_prov,
            evo: DomainEvoView::from_primary_stage2_for_window(ctx.stage2, &primary_map),
            holo: None,
            from_primary_spine: false,
            surface_eligible: true,
        })
    }

    fn collect_tandem_reuse_candidates(
        primary_arc: &Arc<PrecomputedCluster3d>,
        gap_domains: &[AdmittedDomainTemplate<'_>],
    ) -> Vec<Arc<PrecomputedCluster3d>> {
        let mut templates: Vec<Arc<PrecomputedCluster3d>> =
            Vec::with_capacity(gap_domains.len() + 1);
        templates.push(Arc::clone(primary_arc));
        for dom in gap_domains {
            let high_id_exp = dom.modality.is_experimental()
                && dom
                    .provenance_segments
                    .iter()
                    .any(|seg| seg.identity_pct >= TANDEM_REPEAT_REUSE_MIN_ID_PCT);
            if high_id_exp && !templates.iter().any(|t| is_same_p3d_template(t, &dom.p3d)) {
                templates.push(Arc::clone(&dom.p3d));
            }
        }
        templates
    }

    fn try_admit_pdom_gap_fill_domains<'evo>(
        self,
        pdom_spans: &[crate::linkers_orthologs::LabeledDomainSpan],
        primary_arc: &Arc<PrecomputedCluster3d>,
        primary_proj: &AtomConstructProjection,
        primary_surface_eligible: bool,
        ctx: &PdomGapFillCtx<'_, 'evo>,
    ) -> Option<Vec<AdmittedDomainTemplate<'evo>>> {
        let construct_len = ctx.construct_residues.len();
        let primary_mapped = (0..construct_len)
            .filter(|&q0| primary_proj.construct_to_atom_usize(q0).is_some())
            .count();
        if primary_mapped < MIN_COMPOSITE_DOMAIN_LEN {
            return None;
        }
        let uncovered = collect_uncovered_pdom_gap_spans(pdom_spans, primary_proj, construct_len);
        // INV-W8-7 zero-I/O fast path: return immediately strictly before any lazy `.p3d` AFDB
        // lookup whenever BOTH `.pdom` gap-fill is empty AND `primary_proj` has zero `>= 40 aa`
        // unmapped construct gaps.
        if uncovered.is_empty() && !has_unmapped_construct_gap_ge_min(primary_proj, construct_len) {
            return None;
        }
        // Single-lookup on-demand AFDB fallback (`INV-W8-7`): never triggers `.p3d` I/O on
        // non-tandem disordered tails when `uncovered.is_empty()` and tandem admission rejects.
        let mut lazy_afdb = GapFillAfdbSlot::lazy(self, primary_arc, ctx);

        let mut gap_domains: Vec<AdmittedDomainTemplate<'evo>> =
            Vec::with_capacity(uncovered.len() + 2);
        let mut admitted_spans: Vec<ConstructSpan0> = Vec::with_capacity(uncovered.len() + 1);
        if !uncovered.is_empty() {
            let gap_fill_afdb = lazy_afdb.get();
            for gap in uncovered {
                if let Some(dom) =
                    self.resolve_pdom_gap_fill_window(gap, Some(primary_arc), ctx, gap_fill_afdb)
                {
                    if let Some(seg) = dom.residue_map.segments().first()
                        && let Some(sp) = ConstructSpan0::from_half_open_usize(
                            seg.construct_start0,
                            seg.construct_end0(),
                        )
                    {
                        admitted_spans.push(sp);
                    }
                    gap_domains.push(dom);
                }
            }
        }
        // INV-W8-7 pre-trim disjoint tandem-repeat gap-fill: reuse `primary_arc` plus any
        // already-admitted high-identity (`>= 80%`) experimental templates across remaining
        // `>= 40 aa` unmapped gaps (e.g., Haptoglobin-2 `P00738` repeat `82..147`) strictly BEFORE
        // `build_trimmed_primary_gap_fill_domain` so `INV-5` pairwise disjointness holds.
        let tandem_gaps =
            collect_remaining_unmapped_tandem_gaps(primary_proj, construct_len, &admitted_spans);
        if !tandem_gaps.is_empty() {
            let reuse_templates = Self::collect_tandem_reuse_candidates(primary_arc, &gap_domains);
            for tandem_span in tandem_gaps {
                if let Some(dom) = self.resolve_tandem_reuse_for_unmapped_gap(
                    tandem_span,
                    &reuse_templates,
                    ctx,
                    &mut lazy_afdb,
                ) {
                    admitted_spans.push(tandem_span);
                    gap_domains.push(dom);
                }
            }
        }
        if gap_domains.is_empty() {
            return None;
        }
        admitted_spans.sort_unstable_by_key(|sp| sp.start_usize());
        let primary_dom = self.build_trimmed_primary_gap_fill_domain(
            primary_arc,
            primary_proj,
            &admitted_spans,
            primary_surface_eligible,
            ctx,
            &mut lazy_afdb,
        )?;
        gap_domains.push(primary_dom);
        if !primary_surface_eligible
            && !composite_domains_meet_coverage_floor(&gap_domains, construct_len)
        {
            return None;
        }
        gap_domains.sort_unstable_by_key(|d| {
            d.residue_map
                .segments()
                .first()
                .map_or(usize::MAX, |s| s.construct_start0)
        });
        let rank_policy = self.template_ranking_policy(ctx.monomer_pref);
        unclip_composite_terminal_overhangs(&mut gap_domains, ctx.construct_residues, ctx.stage2);
        harmonize_identical_tandem_repeat_templates(
            &mut gap_domains,
            ctx.construct_residues,
            rank_policy,
        );
        for dom in &mut gap_domains {
            let win_res = dom.residue_map.extract_residues(ctx.construct_residues);
            dom.holo = Some(self.resolve_window_holo_vetting(
                dom.p3d.as_ref(),
                &win_res,
                &dom.residue_map,
                construct_len,
                ctx.parent_redox_ctx,
            ));
        }
        Some(gap_domains)
    }

    /// Standalone `.pdom`-guided composite 3D admission when no single spine template met
    /// whole-construct coverage (e.g., tandem identical repeats like `HEWL-(GGGGS)3-HEWL` where
    /// one copy covers `47% < 50%` of the full construct; `INV-4`).
    ///
    /// Enforces `MIN_COMPOSITE_DOMAIN_LEN = 40` on unpadded `.pdom` spans before applying up to
    /// `±8 aa` disjoint terminal envelope padding (capturing Pfam-trimmed terminal cysteines like
    /// HEWL `Cys127` without ever overlapping neighboring domains), `window_template_passes_fold_authority`
    /// on every domain, and `>= 50%` total composite construct coverage.
    fn try_admit_pdom_standalone_composite_domains<'evo>(
        self,
        pdom_spans: &[crate::linkers_orthologs::LabeledDomainSpan],
        ctx: &PdomGapFillCtx<'_, 'evo>,
    ) -> Option<Vec<AdmittedDomainTemplate<'evo>>> {
        let construct_len = ctx.construct_residues.len();
        let disjoint = collect_disjoint_padded_pdom_spans(pdom_spans, construct_len);
        if disjoint.len() < 2 {
            return None;
        }
        let afdb_track = ctx.spine.core.afdb_disorder_track.as_ref();
        let mut admitted: Vec<AdmittedDomainTemplate<'evo>> = Vec::with_capacity(disjoint.len());
        let mut seed_arc: Option<Arc<PrecomputedCluster3d>> = None;
        for span in disjoint {
            let gap = PdomGapSpan {
                padded_span: span,
                unpadded_span: span,
            };
            if let Some(dom) =
                self.resolve_pdom_gap_fill_window(gap, seed_arc.as_ref(), ctx, afdb_track)
            {
                if seed_arc.is_none() {
                    seed_arc = Some(Arc::clone(&dom.p3d));
                }
                admitted.push(dom);
            }
        }
        if admitted.len() < 2 {
            return None;
        }
        let rank_policy = self.template_ranking_policy(ctx.monomer_pref);
        unclip_composite_terminal_overhangs(&mut admitted, ctx.construct_residues, ctx.stage2);
        harmonize_identical_tandem_repeat_templates(
            &mut admitted,
            ctx.construct_residues,
            rank_policy,
        );
        if !composite_domains_meet_coverage_floor(&admitted, construct_len) {
            return None;
        }
        for dom in &mut admitted {
            let win_res = dom.residue_map.extract_residues(ctx.construct_residues);
            dom.holo = Some(self.resolve_window_holo_vetting(
                dom.p3d.as_ref(),
                &win_res,
                &dom.residue_map,
                construct_len,
                ctx.parent_redox_ctx,
            ));
        }
        Some(admitted)
    }

    #[cfg(test)]
    pub(crate) fn try_admit_pdom_gap_fill_for_test<'evo>(
        self,
        construct_residues: &[Residue],
        pdom_spans: &[crate::linkers_orthologs::LabeledDomainSpan],
        primary_arc: &Arc<PrecomputedCluster3d>,
        primary_proj: &AtomConstructProjection,
        spine: &PrecomputedChainSpine,
        stage2: &'evo ChainHomologyStage2,
    ) -> Option<Vec<AdmittedDomainTemplate<'evo>>> {
        let ctx = PdomGapFillCtx {
            construct_residues,
            spine,
            stage2,
            parent_redox_ctx: SecretoryRedoxContext::from_has_signal_peptide(false),
            monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral,
        };
        let primary_surface_eligible =
            primary_proj.has_sufficient_surface_3d_coverage(primary_arc, construct_residues);
        self.try_admit_pdom_gap_fill_domains(
            pdom_spans,
            primary_arc,
            primary_proj,
            primary_surface_eligible,
            &ctx,
        )
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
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
        let p3d_reader = self.structure_vault().map(Arc::as_ref);
        let afdb_track = spine.core.afdb_disorder_track.as_ref();
        let mut admitted = Vec::with_capacity(segments.len());
        for seg in segments {
            if seg.residue_map.domain_len() < MIN_COMPOSITE_DOMAIN_LEN {
                continue;
            }
            let win_res = seg.residue_map.extract_residues(construct_residues);
            let Some((p3d, proj, provenance_segments)) = self.resolve_window_best_match(
                &win_res,
                &seg.residue_map,
                seg.hit.cluster_id,
                spine,
                monomer_pref,
            ) else {
                continue;
            };
            let heteromeric = is_p3d_chain_heteromeric_assembly1(p3d_reader, &p3d);
            if !window_template_passes_fold_authority_with_policy(
                &p3d,
                &proj,
                win_res.len(),
                &seg.residue_map,
                heteromeric,
                afdb_track,
                WindowAdmissionPolicy::Standard,
            ) {
                continue;
            }
            let modality = Domain3dModality::classify_with_reader(&p3d, heteromeric, p3d_reader);
            let evo = stage2
                .domain_evo_cache
                .iter()
                .find(|e| e.residue_map == seg.residue_map && e.cluster_id == seg.hit.cluster_id)
                .map(DomainEvoView::from_cached);
            admitted.push(AdmittedDomainTemplate {
                topology: seg.topology.clone(),
                residue_map: seg.residue_map.clone(),
                p3d,
                modality,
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
        let policy = self.template_ranking_policy(monomer_pref);
        unclip_composite_terminal_overhangs(&mut admitted, construct_residues, stage2);
        harmonize_identical_tandem_repeat_templates(&mut admitted, construct_residues, policy);
        if !composite_domains_meet_coverage_floor(&admitted, construct_len) {
            return None;
        }
        let primary_validly_covers_40 = primary_template_covers_all_domains_with_min_id(
            spine,
            construct_residues,
            segments,
            usize::from(MIN_COMPOSITE_DOMAIN_IDENTITY_PCT),
        );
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
    fn try_admit_pdom_override_or_gap_fill<'evo>(
        self,
        pdom_spans: &[crate::linkers_orthologs::LabeledDomainSpan],
        p3d_arc: &Arc<PrecomputedCluster3d>,
        proj: &AtomConstructProjection<Construct>,
        surface_eligible: bool,
        gap_ctx: &PdomGapFillCtx<'_, 'evo>,
    ) -> Option<Vec<AdmittedDomainTemplate<'evo>>> {
        // INV-W8-7 (`A5`): when the primary template has low whole-construct identity (`< 65%`,
        // e.g., `7PKL_L` 42% on Trastuzumab HC:LC) and `.pdom` resolves `>= 2` domains, let an
        // all-experimental `>= 85%`-ID standalone `.pdom` composite override the low-ID primary.
        let primary_whole_id = proj
            .projected_identity_and_coverage(
                p3d_arc.active_3d_residues(),
                gap_ctx.construct_residues,
                0,
            )
            .pct_id_1d;
        if primary_whole_id < LOW_ID_PRIMARY_COMPOSITE_OVERRIDE_PCT
            && pdom_spans.len() >= 2
            && let Some(pdom_composite) =
                self.try_admit_pdom_standalone_composite_domains(pdom_spans, gap_ctx)
            && high_id_exp_composite_overrides_low_id_primary(
                &pdom_composite,
                p3d_arc,
                proj,
                gap_ctx.construct_residues,
            )
        {
            return Some(pdom_composite);
        }
        self.try_admit_pdom_gap_fill_domains(pdom_spans, p3d_arc, proj, surface_eligible, gap_ctx)
    }

    /// (`INV-W3-RW6-STAGE3-ORDER-4`, `INV-W3-UNIFIED-N1-NGE2-5`, `INV-W3B-PDOM-GAPFILL-4`).
    pub(crate) fn admit_chain_3d_domains<'evo>(
        self,
        construct_slice: PolypeptideSlice<'_>,
        query: &ConstructAuditQuery<'_>,
        spine: &PrecomputedChainSpine,
        stage1: &ChainBiologyStage1<'_>,
        stage2: &'evo ChainHomologyStage2,
        monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference,
    ) -> AdmittedChainDomains<'evo> {
        let construct_residues = construct_slice.residues();
        let construct_len = construct_residues.len();
        if construct_len == 0 {
            return AdmittedChainDomains {
                cover_kind: TemplateCoverKind::None,
                domains: Vec::new(),
            };
        }
        let parent_redox_ctx =
            SecretoryRedoxContext::from_has_signal_peptide(stage1.resolved_sp.is_active());
        let segments = stage1.domain_arch.segments();
        if segments.len() >= 2
            && query.cluster_selector.is_none()
            && let Some(composite) = self.try_admit_composite_3d_domains(
                construct_residues,
                segments,
                spine,
                stage2,
                parent_redox_ctx,
                monomer_pref,
            )
        {
            return AdmittedChainDomains {
                cover_kind: TemplateCoverKind::CompositeMultiCluster,
                domains: composite,
            };
        }
        let gap_ctx = PdomGapFillCtx {
            construct_residues,
            spine,
            stage2,
            parent_redox_ctx,
            monomer_pref,
        };
        let pdom_spans = &stage1.domain_arch.pre_domak_pdom().spans;
        let Some(p3d_arc) = spine.pre_resolved_3d.as_ref() else {
            if query.cluster_selector.is_none()
                && let Some(pdom_composite) =
                    self.try_admit_pdom_standalone_composite_domains(pdom_spans, &gap_ctx)
            {
                return AdmittedChainDomains {
                    cover_kind: TemplateCoverKind::CompositePdomGapFill,
                    domains: pdom_composite,
                };
            }
            return AdmittedChainDomains {
                cover_kind: TemplateCoverKind::None,
                domains: Vec::new(),
            };
        };
        let proj = spine
            .core
            .projection
            .clone()
            .unwrap_or_else(|| AtomConstructProjection::build(p3d_arc, construct_residues));
        let surface_eligible = proj.has_sufficient_surface_3d_coverage(p3d_arc, construct_residues);
        if query.cluster_selector.is_none()
            && let Some(pdom_domains) = self.try_admit_pdom_override_or_gap_fill(
                pdom_spans,
                p3d_arc,
                &proj,
                surface_eligible,
                &gap_ctx,
            )
        {
            return AdmittedChainDomains {
                cover_kind: TemplateCoverKind::CompositePdomGapFill,
                domains: pdom_domains,
            };
        }
        let residue_map = DomainResidueMap::identity(construct_len);
        let Some(topology) = residue_map.to_topology_span(construct_len) else {
            return AdmittedChainDomains {
                cover_kind: TemplateCoverKind::None,
                domains: Vec::new(),
            };
        };
        let p3d_reader = self.structure_vault().map(Arc::as_ref);
        let modality = Domain3dModality::classify_with_reader(
            p3d_arc,
            is_p3d_chain_heteromeric_assembly1(p3d_reader, p3d_arc),
            p3d_reader,
        );
        AdmittedChainDomains {
            cover_kind: TemplateCoverKind::SingleSpine,
            domains: vec![AdmittedDomainTemplate {
                topology,
                residue_map,
                p3d: Arc::clone(p3d_arc),
                modality,
                proj,
                provenance_segments: Vec::new(),
                evo: DomainEvoView::from_primary_stage2(stage2),
                holo: None,
                from_primary_spine: true,
                surface_eligible,
            }],
        }
    }
}

#[cfg(test)]
mod gap_fill_disjointness_tests {
    use super::*;
    use crate::linkers_orthologs::LabeledDomainSpan;
    use pvault_core::types::{ConstructSpan1, ModelAtomIdx0};

    fn mk_proj(construct_len: usize, mapped_ranges: &[(usize, usize)]) -> AtomConstructProjection {
        let mut construct_to_atom = vec![None; construct_len];
        let mut atom_idx = 0u16;
        for &(lo, hi) in mapped_ranges {
            for slot in construct_to_atom.iter_mut().take(hi).skip(lo) {
                *slot = ModelAtomIdx0::new(atom_idx);
                atom_idx = atom_idx.saturating_add(1);
            }
        }
        AtomConstructProjection {
            construct_to_atom,
            atom_to_construct: Vec::new(),
            is_identity: false,
            template_gap_runs: Vec::new(),
        }
    }

    fn mk_pdom(start1: u16, end1: u16) -> LabeledDomainSpan {
        LabeledDomainSpan {
            span: ConstructSpan1::from_raw_1based(start1, end1).expect("valid span"),
            family_name: Some("C1-set (PF07654)".to_owned()),
            canonical_len_bounds: None,
        }
    }

    #[test]
    fn wave3b_gap_fill_trims_mapped_boundaries_before_flank_padding_and_preserves_primary_extent() {
        // Construct length 260:
        // - Unmapped N-terminal tail: 0..20
        // - Primary mapped residues: 20..25 (5 aa overlapping left edge of pdom1!) + 110..240
        // - pdom1: 1-based 21..=90 (0-based 20..90, len=70, mapped=5 < 25%):
        //   left edge 20..25 is mapped by primary_proj right after unmapped 0..20!
        //   Must trim 20..25 -> [25, 90), MUST NOT pad left across 20..25, MAY pad right -> [25, 100).
        let proj_left = mk_proj(260, &[(20, 25), (110, 240)]);
        let gaps_left: Vec<ConstructSpan0> =
            collect_uncovered_pdom_gap_spans(&[mk_pdom(21, 90)], &proj_left, 260)
                .into_iter()
                .map(|g| g.padded_span)
                .collect();
        let gaps_left_pairs: Vec<(usize, usize)> = gaps_left
            .iter()
            .map(|sp| (sp.start_usize(), sp.end_usize()))
            .collect();
        assert_eq!(
            gaps_left_pairs,
            vec![(25, 100)],
            "mapped left boundary 20..25 must be trimmed before flank padding (never padded over)"
        );
        for &sp in &gaps_left {
            for q0 in sp.start_usize()..sp.end_usize() {
                assert!(
                    proj_left.construct_to_atom_usize(q0).is_none(),
                    "INV-5 violation: gap-fill span contains primary_proj-mapped q0={q0}"
                );
            }
        }
        let primary_kept: Vec<(usize, usize)> =
            subtract_spans_from_primary_mapped_extent(&proj_left, 260, &gaps_left)
                .into_iter()
                .map(|sp| (sp.start_usize(), sp.end_usize()))
                .collect();
        assert_eq!(primary_kept, vec![(20, 25), (100, 240)]);
        for q0 in 0..260 {
            if proj_left.construct_to_atom_usize(q0).is_some() {
                assert!(
                    primary_kept.iter().any(|&(s, e)| q0 >= s && q0 < e),
                    "primary_proj-mapped residue q0={q0} must never be stripped from primary_3d"
                );
            }
        }

        // Symmetric right-edge mapped boundary + unmapped C-terminal tail:
        // - Primary mapped: 10..120 and 195..200 (5 aa overlapping right edge of pdom2)
        // - Unmapped C-terminal tail: 200..260
        // - pdom2: 1-based 131..=200 (0-based 130..200, len=70, mapped=5 < 25%):
        //   Must trim 195..200 -> [130, 195), MAY pad left -> [120, 195), MUST NOT pad right over 195..200!
        let proj_right = mk_proj(260, &[(10, 120), (195, 200)]);
        let gaps_right: Vec<(usize, usize)> =
            collect_uncovered_pdom_gap_spans(&[mk_pdom(131, 200)], &proj_right, 260)
                .into_iter()
                .map(|g| (g.padded_span.start_usize(), g.padded_span.end_usize()))
                .collect();
        assert_eq!(
            gaps_right,
            vec![(120, 195)],
            "mapped right boundary 195..200 must be trimmed before flank padding"
        );
        for &(gs, ge) in &gaps_right {
            for q0 in gs..ge {
                assert!(proj_right.construct_to_atom_usize(q0).is_none());
            }
        }

        // Stray interior mapped island inside an uncovered pdom span (0-based 10..90 with 15..18 mapped):
        // Must pick the longest unmapped sub-run [18, 90) and NOT pad left across 15..18.
        let proj_mid = mk_proj(260, &[(15, 18), (110, 240)]);
        let gaps_mid: Vec<(usize, usize)> =
            collect_uncovered_pdom_gap_spans(&[mk_pdom(11, 90)], &proj_mid, 260)
                .into_iter()
                .map(|g| (g.padded_span.start_usize(), g.padded_span.end_usize()))
                .collect();
        assert_eq!(gaps_mid, vec![(18, 100)]);
        for &(gs, ge) in &gaps_mid {
            for q0 in gs..ge {
                assert!(proj_mid.construct_to_atom_usize(q0).is_none());
            }
        }
    }

    #[test]
    fn collect_disjoint_padded_pdom_spans_enforces_40aa_floor_and_midpoint_disjointness() {
        // Two 126-aa PF00062 tandem spans separated by an 18-aa linker (like HEWL-(GGGGS)3-HEWL)
        // plus a 32-aa short fragment (< 40 aa, like p53 7NMI_A) that must be dropped pre-padding.
        let spans = vec![
            mk_pdom(1, 126),
            mk_pdom(145, 271),
            mk_pdom(272, 303), // 32 aa < 40 aa -> rejected before padding
        ];
        let padded = collect_disjoint_padded_pdom_spans(&spans, 303);
        assert_eq!(padded.len(), 2);
        // Copy 1 pads right across Cys127 (0-based 126) without crossing midpoint 135.
        assert_eq!(padded[0].start_usize(), 0);
        assert!(padded[0].end_usize() >= 129 && padded[0].end_usize() <= 135);
        // Copy 2 stays strictly disjoint from copy 1 and pads right to capture C-terminal Cys271/273.
        assert!(padded[1].start_usize() >= padded[0].end_usize());
        assert!(padded[1].end_usize() >= 273);
    }
}
