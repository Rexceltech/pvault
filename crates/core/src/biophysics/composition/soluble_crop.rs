//! Deterministic 1-click soluble folded-core cropping, structural metal/disulfide core anchors
//! (`INV-WAVE4-CORE-ANCHOR-UNION-1`), and compartment-aware 3D surface/dipole exclusion masks.

use super::super::Residue;
use super::super::cassette::{
    ExtremeCTagPolicy, LocalizedSignalPeptide, localize_tag_aware_signal_peptide,
};
use super::super::developability::{
    ConstructCompartmentIntent, MIN_MATURE_CORE_LEN, PredictedSpClampPolicy,
    mark_coiled_coil_heptad_core_mask,
};
use super::topology::SignalPeptideOverride;
use super::topology_spans::{
    CoiledCoilOligomerState, IDR_UNION_GAP_BRIDGE_RESIDUES, MatureChainIdrScanCtx,
    ResidueSpan1Based, TopologySpanDto, TopologySpanKind, append_coiled_coil_topology_spans,
    append_idr_propensity_topology_spans, append_seg_idr_topology_spans, append_tm_topology_spans,
    trim_coiled_coil_terminal_pg_overhangs,
};
use crate::types::{ConstructPos1, ConstructSpan1};
use serde::{Deserialize, Serialize};

/// Canonical rationale prefix for trimming an N-terminal secretory signal peptide, shared between
/// `soluble_crop.rs` emitters and `pvault-audit::crop_3d` retraction filters.
pub const SP_TRIM_RATIONALE_PREFIX: &str = "Trimmed N-terminal secretory signal peptide";

/// High-specificity terminal trafficking, lipidation, or nuclear sorting motif excised by auto-cropping.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RemovedFunctionalMotifDto {
    pub motif_id: String,
    pub name: String,
    pub span: ConstructSpan1,
}

use crate::wire::serde_skip::is_zero_u16;

/// Deterministic 1-click soluble folded-core crop recommendation and construct topology span audit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SolubleCoreCropDto {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_span: Option<ConstructSpan1>,
    #[serde(default, skip_serializing_if = "core::ops::Not::not")]
    pub crop_applied: bool,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub trimmed_n_term_residues: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub trimmed_c_term_residues: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal_peptide_cleavage_pos: Option<ConstructPos1>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub topology_spans: Vec<TopologySpanDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rationale: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed_functional_motifs: Vec<RemovedFunctionalMotifDto>,
}

impl SolubleCoreCropDto {
    /// Returns `true` iff cropping did not apply and no topology spans, signal-peptide cleavage
    /// sites, or excised functional motifs are present (omitted in `Standard` wire mode).
    #[inline]
    #[must_use]
    pub fn is_wire_noop(&self) -> bool {
        !self.crop_applied
            && self.topology_spans.is_empty()
            && self.signal_peptide_cleavage_pos.is_none()
            && self.removed_functional_motifs.is_empty()
    }
    /// Populates [`Self::removed_functional_motifs`] from high-specificity terminal signaling motifs
    /// excised outside `recommended_span` whenever `crop_applied == true`,
    /// excluding hits embedded inside cleaved hydrophobic `SignalPeptide` or `TransmembraneHelix` spans.
    pub fn populate_removed_functional_motifs(
        &mut self,
        slice: crate::types::PolypeptideSlice<'_>,
    ) {
        let Some(rec_span) = self.recommended_span.filter(|_| self.crop_applied) else {
            self.removed_functional_motifs.clear();
            return;
        };
        self.removed_functional_motifs =
            crate::prosite::scan_excised_terminal_functional_motifs(slice, rec_span)
                .into_iter()
                .filter(|hit| {
                    hit.motif_id != crate::prosite::ExcisedFunctionalMotifId::NesCrm1
                        && !self.topology_spans.iter().any(|sp| {
                            matches!(
                                sp.kind,
                                TopologySpanKind::SignalPeptide
                                    | TopologySpanKind::TransmembraneHelix
                            ) && hit.span.overlaps(sp.span)
                        })
                })
                .map(|hit| RemovedFunctionalMotifDto {
                    motif_id: hit.motif_id.as_str().to_owned(),
                    name: hit.name.to_owned(),
                    span: hit.span,
                })
                .collect();
    }
    /// Returns the sorted, permutation-invariant contiguous union of all `LowComplexityIdr`
    /// topology spans across both provenances (`Confirmed3d` and `Fallback1d`), bridging
    /// adjacent/overlapping intervals separated by `<= IDR_UNION_GAP_BRIDGE_RESIDUES` (`3 aa`).
    #[must_use]
    pub fn contiguous_idr_union_spans(&self) -> Vec<ConstructSpan1> {
        let mut raw: Vec<ConstructSpan1> = self
            .topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::LowComplexityIdr)
            .map(|s| s.span)
            .collect();
        if raw.len() <= 1 {
            return raw;
        }
        raw.sort_unstable_by_key(|s| (s.start_1based(), s.end_1based()));
        let mut merged: Vec<ConstructSpan1> = Vec::with_capacity(raw.len());
        let max_step = IDR_UNION_GAP_BRIDGE_RESIDUES.saturating_add(1);
        for span in raw {
            if let Some(last) = merged.last_mut()
                && span.start_1based() <= last.end_1based().saturating_add(max_step)
            {
                let new_end = last.end_1based().max(span.end_1based());
                if let Some(u) = ConstructSpan1::from_raw_1based(last.start_1based(), new_end) {
                    *last = u;
                }
            } else {
                merged.push(span);
            }
        }
        merged
    }

    /// Returns the exact count of residues inside `target` covered by
    /// [`Self::contiguous_idr_union_spans`] (`INV-CROP-ALL-IDR-ABSTAIN-1`).
    #[must_use]
    pub fn idr_covered_residues_in_span(&self, target: ConstructSpan1) -> u16 {
        let t_start = target.start_1based();
        let t_end = target.end_1based();
        let mut covered = 0u16;
        for sp in self.contiguous_idr_union_spans() {
            let ov_start = t_start.max(sp.start_1based());
            let ov_end = t_end.min(sp.end_1based());
            if ov_start <= ov_end {
                let ov_len = ov_end.saturating_sub(ov_start).saturating_add(1);
                covered = covered.saturating_add(ov_len);
            }
        }
        covered
    }

    /// Returns the maximum length (in residues) over the contiguous union of all `LowComplexityIdr`
    /// topology spans across both provenances bridging `<= 3 aa` gaps (`INV-IDR-PROPENSITY-SEPARATION-1`).
    #[inline]
    #[must_use]
    pub fn max_idr_span_len(&self) -> u16 {
        self.contiguous_idr_union_spans()
            .into_iter()
            .map(|s| s.len_u16())
            .max()
            .unwrap_or(0)
    }

    /// Returns [`Self::max_idr_span_len`] quantized to `u8` with saturation sentinel `255`
    /// (`TOPOLOGY_IDR_SENTINEL`).
    #[inline]
    #[must_use]
    pub fn max_idr_span_len_q(&self) -> u8 {
        let len = self.max_idr_span_len();
        u8::try_from(len).unwrap_or(crate::types::TOPOLOGY_IDR_SENTINEL)
    }

    /// Returns `true` if `recommended_span` still overlaps any `TransmembraneHelix` topology span
    /// (e.g. when a multi-pass membrane protein lacks a contiguous $\ge 40\text{ aa}$ soluble domain,
    /// `INV-CROP-TM-PARTITION-1`).
    #[inline]
    #[must_use]
    pub fn contains_transmembrane_helix(&self) -> bool {
        let Some(rec_span) = self.recommended_span else {
            return false;
        };
        self.topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::TransmembraneHelix && s.span.overlaps(rec_span))
    }

    /// Returns `true` if the construct contains at least one `TransmembraneHelix` topology span.
    #[inline]
    #[must_use]
    pub fn has_any_transmembrane_span(&self) -> bool {
        self.topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::TransmembraneHelix)
    }

    /// Returns the 1-based closed [`ConstructSpan1`] of the primary (highest-scoring,
    /// earliest-start tie-broken) `TransmembraneHelix` span when present (`INV-DIAG-OFFENDING-SPAN-1`).
    #[inline]
    #[must_use]
    pub fn primary_tm_span(&self) -> Option<ConstructSpan1> {
        self.topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .max_by(|a, b| {
                a.peak_score
                    .total_cmp(&b.peak_score)
                    .then_with(|| b.span.start().cmp(&a.span.start()))
            })
            .map(|s| s.span)
    }

    /// Returns the insertion stability (`peak_score = -DeltaG_app` in kcal/mol, higher = stronger
    /// membrane insertion) of the primary `TransmembraneHelix` span when present.
    #[inline]
    #[must_use]
    pub fn primary_tm_peak_score(&self) -> Option<f32> {
        self.topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .max_by(|a, b| {
                a.peak_score
                    .total_cmp(&b.peak_score)
                    .then_with(|| b.span.start().cmp(&a.span.start()))
            })
            .map(|s| s.peak_score)
    }

    /// Returns the 1-based closed [`ConstructSpan1`] of the longest contiguous-union
    /// `LowComplexityIdr` span (earliest-start tie-broken) when present (`INV-DIAG-OFFENDING-SPAN-1`).
    #[inline]
    #[must_use]
    pub fn longest_idr_span(&self) -> Option<ConstructSpan1> {
        self.contiguous_idr_union_spans()
            .into_iter()
            .max_by_key(|s| (s.len(), core::cmp::Reverse(s.start())))
    }

    /// Builds 0-based per-residue boolean exclusion masks (`len == seq_len`) for 3D surface
    /// aggregation/thiol/PROSS/SERp (`surface_exclude_mask`, covering `SignalPeptide` and
    /// `TransmembraneHelix`) and 3D Debye dipole integration (`dipole_exclude_mask`, additionally
    /// covering cationic juxtamembrane stop-transfer flanks and $\ge 25\text{-aa}$ `LowComplexityIdr`
    /// spans, `INV-3D-TOPOLOGY-SURFACE-MASK-1`).
    #[must_use]
    pub fn build_surface_and_dipole_exclusion_masks(
        &self,
        seq_len: usize,
    ) -> (Vec<bool>, Vec<bool>) {
        let mut surface_mask = vec![false; seq_len];
        let mut dipole_mask = vec![false; seq_len];
        for span in &self.topology_spans {
            let start_idx = usize::from(span.span.start_1based().saturating_sub(1)).min(seq_len);
            let end_idx = usize::from(span.span.end_1based()).min(seq_len);
            if start_idx >= end_idx {
                continue;
            }
            match span.kind {
                TopologySpanKind::SignalPeptide | TopologySpanKind::TransmembraneHelix => {
                    surface_mask[start_idx..end_idx].fill(true);
                    let dipole_end = if span.kind == TopologySpanKind::TransmembraneHelix {
                        end_idx.saturating_add(6).min(seq_len)
                    } else {
                        end_idx
                    };
                    dipole_mask[start_idx..dipole_end].fill(true);
                }
                TopologySpanKind::LowComplexityIdr => {
                    dipole_mask[start_idx..end_idx].fill(true);
                }
                TopologySpanKind::CoiledCoil => {}
            }
        }
        (surface_mask, dipole_mask)
    }

    /// Builds compartment-aware 0-based `(topology_exclude_mask, dipole_exclude_mask)` (`len == seq_len`,
    /// `INV-3D-COMPARTMENT-AND-DOMAIN-DIPOLE-1`).
    ///
    /// Under soluble intents (`Cytosolic` or `Secreted`), whenever [`SolubleCoreCropDto`] isolates a
    /// non-TM soluble core (`crop_applied && !contains_transmembrane_helix()`), all positions outside
    /// `recommended_span` (both 0-TM excised unstructured tails and excised
    /// post-TM cytosolic/lumenal tails) are excluded in both masks.
    #[must_use]
    pub fn build_compartment_surface_and_dipole_masks(
        &self,
        seq_len: usize,
        intent: ConstructCompartmentIntent,
    ) -> (Vec<bool>, Vec<bool>) {
        let (mut surface_mask, mut dipole_mask) =
            self.build_surface_and_dipole_exclusion_masks(seq_len);
        if intent != ConstructCompartmentIntent::Membrane
            && self.crop_applied
            && !self.contains_transmembrane_helix()
            && let Some(rec_span) = self.recommended_span
        {
            let core_start_idx =
                usize::from(rec_span.start_1based().saturating_sub(1)).min(seq_len);
            let core_end_idx = usize::from(rec_span.end_1based()).min(seq_len);
            surface_mask[..core_start_idx].fill(true);
            dipole_mask[..core_start_idx].fill(true);
            if core_end_idx < seq_len {
                surface_mask[core_end_idx..seq_len].fill(true);
                dipole_mask[core_end_idx..seq_len].fill(true);
            }
        }
        (surface_mask, dipole_mask)
    }

    /// Marks hydrophobic `a` and `d` coiled-coil heptad core positions strictly within intervals
    /// validated as [`TopologySpanKind::CoiledCoil`] by the windowless `MARCOIL-64` MRF-HMM
    /// (`INV-OLIGOMER-MASK-CANONICAL-CC-AND-TM-EXEMPT-1`, `INV-W2A-CC-MASK-1`).
    ///
    /// Decodes the full parent `residues` slice once so `MARCOIL-64` boundary posteriors remain
    /// 100% consistent across cropped vs. full-length coordinates, then OR-intersects the full
    /// heptad mask strictly onto each `CoiledCoil` span's `start_idx..end_idx`.
    pub fn mark_canonical_coiled_coil_heptad_mask(&self, residues: &[Residue], mask: &mut [bool]) {
        const STACK_CAP: usize = 1024;
        let cap = residues.len().min(mask.len());
        if cap == 0
            || !self
                .topology_spans
                .iter()
                .any(|s| s.kind == TopologySpanKind::CoiledCoil)
        {
            return;
        }
        let apply_intersection = |full_mask: &[bool], dst: &mut [bool]| {
            for span in &self.topology_spans {
                if span.kind != TopologySpanKind::CoiledCoil {
                    continue;
                }
                let start_idx = usize::from(span.span.start_1based().saturating_sub(1)).min(cap);
                let end_idx = usize::from(span.span.end_1based()).min(cap);
                for i in start_idx..end_idx {
                    dst[i] |= full_mask[i];
                }
            }
        };
        if residues.len() <= STACK_CAP {
            let mut full_mask = [false; STACK_CAP];
            mark_coiled_coil_heptad_core_mask(residues, &mut full_mask[..residues.len()]);
            apply_intersection(&full_mask[..cap], mask);
        } else {
            let mut full_mask = vec![false; residues.len()];
            mark_coiled_coil_heptad_core_mask(residues, &mut full_mask);
            apply_intersection(&full_mask[..cap], mask);
        }
    }

    /// Returns `true` if 1-based position `pos_1based` falls within a `SignalPeptide` span or within
    /// $\pm 5\text{ aa}$ of any `TransmembraneHelix` span under soluble intents (`Cytosolic` or `Secreted`,
    /// `INV-OLIGOMER-MASK-CANONICAL-CC-AND-TM-EXEMPT-1`).
    #[inline]
    #[must_use]
    pub fn is_soluble_tm_or_leader_exempt(
        &self,
        pos_1based: u16,
        intent: ConstructCompartmentIntent,
    ) -> bool {
        if intent == ConstructCompartmentIntent::Membrane {
            return false;
        }
        self.topology_spans.iter().any(|span| match span.kind {
            TopologySpanKind::SignalPeptide => {
                pos_1based >= span.span.start_1based() && pos_1based <= span.span.end_1based()
            }
            TopologySpanKind::TransmembraneHelix => {
                pos_1based >= span.span.start_1based().saturating_sub(5)
                    && pos_1based <= span.span.end_1based().saturating_add(5)
            }
            TopologySpanKind::CoiledCoil | TopologySpanKind::LowComplexityIdr => false,
        })
    }

    /// Returns `true` if `crop_applied` excises at least one residue belonging to a canonical
    /// [`TopologySpanKind::CoiledCoil`] span.
    #[inline]
    #[must_use]
    pub fn has_excised_coiled_coil_span(&self, seq_len: usize) -> bool {
        let Some(rec_span) = self
            .recommended_span
            .filter(|_| self.crop_applied && seq_len > 0)
        else {
            return false;
        };
        let end_1based = u16::try_from(seq_len).unwrap_or(u16::MAX);
        self.topology_spans.iter().any(|span| {
            span.kind == TopologySpanKind::CoiledCoil
                && (span.span.start_1based() < rec_span.start_1based()
                    || (span.span.end_1based() > rec_span.end_1based()
                        && span.span.start_1based() <= end_1based))
        })
    }
}

/// Closed classification of hard no-cut structural anchors during soluble folded-core cropping
/// (`INV-WAVE4-CORE-ANCHOR-UNION-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CoreAnchorKind {
    /// Canonical heptad coiled-coil oligomerization span (`[start_pos, end_pos]`).
    CoiledCoil = 1,
    /// Multi-knuckle structural metal-coordination cluster (`[max(1, s - 6), min(L, e + 6)]`).
    MetalCluster = 2,
    /// Verified 3D structural disulfide bridge (`[max(1, i - 2), min(L, j + 2)]`).
    DisulfideBridge = 3,
    /// 3D-confirmed folded globular core span protected from false 1D IDR overlap without
    /// fabricating a metal-coordination rationale (`INV-S3B-COMPARTMENT-TOPOLOGY-3`).
    Folded3dCore = 4,
    /// Speculative 3D apo pocket/motif anchor (`HxxxH` / non-metal cofactor pocket) protected from
    /// terminal IDR cropping without fabricating a structural metal-coordination rationale
    /// (`INV-P2-2-METAL-ANCHOR-TRUTHFULNESS`).
    PutativePocketAnchor = 5,
    /// Intact Pfam `.pdom` domain envelope (`[start_pos, end_pos]`) guarded strictly against
    /// mid-domain TM partitioning and crop bisection (`INV-CROP-DOMAIN-GUARD-1`, `INV-W1B-SP-CLAMP-1`).
    PfamPdom = 6,
    /// Intact 3D-folded globular domain envelope (`[start_pos, end_pos]`) guarded strictly against
    /// mid-domain TM partitioning and crop bisection (`INV-CROP-DOMAIN-GUARD-1`).
    Fold3dDomain = 7,
}

const _: () = assert!(core::mem::size_of::<CoreAnchorKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CoreAnchorKind>>() == 1);

impl CoreAnchorKind {
    /// Returns `true` iff this anchor kind represents an intact globular/Pfam domain envelope
    /// enforced by [`span_bisects_intact_domain_anchor`] (`INV-CROP-DOMAIN-GUARD-1`).
    #[inline]
    #[must_use]
    pub const fn is_domain_bisection_guard(self) -> bool {
        matches!(
            self,
            Self::PfamPdom | Self::Fold3dDomain | Self::Folded3dCore
        )
    }

    /// Returns `true` iff this anchor kind is a compact structural core anchor (`CoiledCoil`,
    /// `MetalCluster`, `DisulfideBridge`, `Folded3dCore`, `PutativePocketAnchor`) rather than a
    /// broad domain-bisection guard envelope (`PfamPdom`, `Fold3dDomain`).
    #[inline]
    #[must_use]
    pub const fn is_compact_core_anchor(self) -> bool {
        !matches!(self, Self::PfamPdom | Self::Fold3dDomain)
    }
}

/// Minimum excised domain residues (`>= 20 aa`) on a trimmed terminus for a soluble-core crop to
/// constitute an illegal domain bisection (`INV-CROP-DOMAIN-GUARD-1`, matching `coherence.rs`
/// Rule 10 `CropBisectsIntactDomain`).
pub const CROP_DOMAIN_BISECTION_MIN_EXCISED_AA: u16 = 20;

/// Maximum terminal-cap boundary slack (`<= 2 aa`) when shrinking a domain envelope against a
/// `Confirmed3d` `LowComplexityIdr` terminal tail (`INV-AUDIT-ADT-TRUST-1`): prevents 1-residue
/// off-by-one drift between `crop_3d.rs` and `coherence.rs` (e.g., `HLA-A` `PF06623` `[337..=364]`
/// vs. `confirmed_3d` C-terminal IDR `[340..=363]`).
pub const CONFIRMED_3D_IDR_DOMAIN_BOUNDARY_TOLERANCE_AA: u16 = 2;

/// Single-authority domain-bisection predicate shared between `crop_3d.rs` and `coherence.rs`
/// (`INV-CROP-DOMAIN-GUARD-1`, `INV-AUDIT-ADT-TRUST-1`).
///
/// Evaluates whether cropping to `[rec_start..=rec_end]` overlaps an intact domain span
/// `[dom_start..=dom_end]` and excises `>= 20 aa` on either terminus after clamping out:
/// 1. N-terminal secretory signal peptides on whole-precursor / N-terminal domains (`sp_end`),
/// 2. Excised `TransmembraneHelix` spans outside `[rec_start..=rec_end]`, and
/// 3. `Confirmed3d` `LowComplexityIdr` terminal tails overlapping the domain terminus within
///    [`CONFIRMED_3D_IDR_DOMAIN_BOUNDARY_TOLERANCE_AA`] (`<= 2 aa`).
#[must_use]
pub fn domain_span_bisected_by_crop_with_topology(
    rec_span: ConstructSpan1,
    dom_span: ConstructSpan1,
    is_whole_precursor_pdom: bool,
    sp_end: u16,
    topology_spans: &[TopologySpanDto],
) -> bool {
    let (rec_start, rec_end) = (rec_span.start_1based(), rec_span.end_1based());
    let (dom_start, dom_end) = (dom_span.start_1based(), dom_span.end_1based());
    let mut es = if (is_whole_precursor_pdom
        || (dom_start == 1 && sp_end > 0 && sp_end < rec_start))
        && sp_end > 0
    {
        sp_end.saturating_add(1)
    } else {
        dom_start
    };
    let mut ee = dom_end;
    for t in topology_spans {
        let (s, e) = (t.span.start_1based(), t.span.end_1based());
        if t.kind == TopologySpanKind::TransmembraneHelix {
            if s > rec_end && s <= ee {
                ee = s.saturating_sub(1);
            }
            if e < rec_start && e >= es {
                es = e.saturating_add(1);
            }
        } else if t.kind == TopologySpanKind::LowComplexityIdr
            && t.provenance == Some(super::topology_spans::DisorderSpanProvenance::Confirmed3d)
        {
            if s <= es.saturating_add(CONFIRMED_3D_IDR_DOMAIN_BOUNDARY_TOLERANCE_AA) && e >= es {
                es = es.max(e.saturating_add(1).min(rec_start));
            }
            if e.saturating_add(CONFIRMED_3D_IDR_DOMAIN_BOUNDARY_TOLERANCE_AA) >= ee && s <= ee {
                ee = ee.min(s.saturating_sub(1).max(rec_end));
            }
        }
    }
    es <= ee
        && rec_end >= es
        && rec_start <= ee
        && (rec_start.saturating_sub(es) >= CROP_DOMAIN_BISECTION_MIN_EXCISED_AA
            || ee.saturating_sub(rec_end) >= CROP_DOMAIN_BISECTION_MIN_EXCISED_AA)
}

/// Returns `true` iff retaining `rec_span` bisects any domain-guard anchor in `anchors` under the
/// single-authority [`domain_span_bisected_by_crop_with_topology`] predicate (`INV-AUDIT-ADT-TRUST-1`).
#[must_use]
pub fn anchors_bisected_by_crop_with_topology(
    rec_span: ConstructSpan1,
    anchors: &[ProtectedCoreAnchor],
    seq_len: u16,
    sp_end: u16,
    topology_spans: &[TopologySpanDto],
) -> bool {
    anchors.iter().any(|anchor| {
        if !anchor.kind.is_domain_bisection_guard() {
            return false;
        }
        let dom_start = anchor.core_start_pos();
        let dom_end = anchor.core_end_pos();
        let Some(dom_span) = ConstructSpan1::from_raw_1based(dom_start, dom_end) else {
            return false;
        };
        let is_whole_precursor_pdom =
            anchor.kind == CoreAnchorKind::PfamPdom && dom_start == 1 && dom_end >= seq_len;
        domain_span_bisected_by_crop_with_topology(
            rec_span,
            dom_span,
            is_whole_precursor_pdom,
            sp_end,
            topology_spans,
        )
    })
}

/// Returns `true` iff retaining `[rec_start..=rec_end]` overlaps an intact domain-guard anchor
/// (`PfamPdom`, `Fold3dDomain`, or `Folded3dCore`) and excises `>= 20 aa` on either terminus,
/// honoring `INV-W1B-SP-CLAMP-1` for whole-precursor `[1..=seq_len]` `PfamPdom` envelopes.
///
/// Disjoint excluded domains (removed intact) are permitted.
#[must_use]
pub fn span_bisects_intact_domain_anchor(
    rec_start: u16,
    rec_end: u16,
    anchors: &[ProtectedCoreAnchor],
    seq_len: u16,
    sp_end: u16,
) -> bool {
    if rec_start > rec_end {
        return false;
    }
    for anchor in anchors {
        if !anchor.kind.is_domain_bisection_guard() {
            continue;
        }
        let dom_start = anchor.core_start_pos();
        let dom_end = anchor.core_end_pos();
        let is_whole_precursor_pdom =
            anchor.kind == CoreAnchorKind::PfamPdom && dom_start == 1 && dom_end >= seq_len;
        let effective_dom_start = if is_whole_precursor_pdom && sp_end > 0 {
            sp_end.saturating_add(1)
        } else {
            dom_start
        };
        if effective_dom_start > dom_end {
            continue;
        }
        if rec_end < effective_dom_start || rec_start > dom_end {
            continue;
        }
        let excised_n = rec_start.saturating_sub(effective_dom_start);
        let excised_c = dom_end.saturating_sub(rec_end);
        if excised_n >= CROP_DOMAIN_BISECTION_MIN_EXCISED_AA
            || excised_c >= CROP_DOMAIN_BISECTION_MIN_EXCISED_AA
        {
            return true;
        }
    }
    false
}

/// 1-based inclusive `[start_pos, end_pos]` structural core anchor protected from terminal IDR cropping
/// (`INV-WAVE4-CORE-ANCHOR-UNION-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ProtectedCoreAnchor {
    pub start_pos: u16,
    pub end_pos: u16,
    pub kind: CoreAnchorKind,
    core_start_pos: u16,
    core_end_pos: u16,
}

impl ProtectedCoreAnchor {
    #[inline]
    const fn expanded(kind: CoreAnchorKind, a: u16, b: u16, cap_aa: u16, seq_len: u16) -> Self {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let core_s = if lo < 1 {
            1
        } else if lo > seq_len {
            seq_len
        } else {
            lo
        };
        let core_e = if hi < 1 {
            1
        } else if hi > seq_len {
            seq_len
        } else {
            hi
        };
        let s = core_s.saturating_sub(cap_aa);
        let clamped_s = if s < 1 { 1 } else { s };
        let e = core_e.saturating_add(cap_aa);
        let clamped_e = if e > seq_len { seq_len } else { e };
        Self {
            start_pos: clamped_s,
            end_pos: clamped_e,
            kind,
            core_start_pos: core_s,
            core_end_pos: core_e,
        }
    }

    /// Expands a multi-knuckle metal-chelation span `[start_pos, end_pos]` by a `±6 aa` structural cap.
    #[inline]
    #[must_use]
    pub const fn metal_cluster(start_pos: u16, end_pos: u16, seq_len: u16) -> Self {
        Self::expanded(CoreAnchorKind::MetalCluster, start_pos, end_pos, 6, seq_len)
    }

    /// Marks a 3D-confirmed folded globular core span `[start_pos, end_pos]` with a `0-aa` cap so
    /// raw 1D IDR propensity cannot veto a 3D-verified folded intracellular domain.
    #[inline]
    #[must_use]
    pub const fn folded_3d_core(start_pos: u16, end_pos: u16, seq_len: u16) -> Self {
        Self::expanded(CoreAnchorKind::Folded3dCore, start_pos, end_pos, 0, seq_len)
    }

    /// Expands a speculative apo pocket/motif anchor `[start_pos, end_pos]` by a `±6 aa` cap
    /// without emitting a structural metal-coordination retention rationale
    /// (`INV-P2-2-METAL-ANCHOR-TRUTHFULNESS`).
    #[inline]
    #[must_use]
    pub const fn putative_pocket(start_pos: u16, end_pos: u16, seq_len: u16) -> Self {
        Self::expanded(
            CoreAnchorKind::PutativePocketAnchor,
            start_pos,
            end_pos,
            6,
            seq_len,
        )
    }

    /// Expands a 3D structural disulfide bridge `[res_i, res_j]` by a `±2 aa` structural cap.
    #[inline]
    #[must_use]
    pub const fn disulfide_bridge(res_i: u16, res_j: u16, seq_len: u16) -> Self {
        Self::expanded(CoreAnchorKind::DisulfideBridge, res_i, res_j, 2, seq_len)
    }

    /// Marks an intact Pfam `.pdom` domain envelope `[start_pos, end_pos]` with a `0-aa` cap
    /// strictly for domain-bisection guarding (`INV-CROP-DOMAIN-GUARD-1`, `INV-W1B-SP-CLAMP-1`).
    #[inline]
    #[must_use]
    pub const fn pfam_pdom(start_pos: u16, end_pos: u16, seq_len: u16) -> Self {
        Self::expanded(CoreAnchorKind::PfamPdom, start_pos, end_pos, 0, seq_len)
    }

    /// Marks an intact 3D-folded globular domain envelope `[start_pos, end_pos]` with a `0-aa` cap
    /// strictly for domain-bisection guarding (`INV-CROP-DOMAIN-GUARD-1`).
    #[inline]
    #[must_use]
    pub const fn fold_3d_domain(start_pos: u16, end_pos: u16, seq_len: u16) -> Self {
        Self::expanded(CoreAnchorKind::Fold3dDomain, start_pos, end_pos, 0, seq_len)
    }

    /// Returns the un-padded 1-based start residue of the underlying structural anchor core.
    #[inline]
    #[must_use]
    pub const fn core_start_pos(self) -> u16 {
        self.core_start_pos
    }

    /// Returns the un-padded 1-based inclusive end residue of the underlying structural anchor core.
    #[inline]
    #[must_use]
    pub const fn core_end_pos(self) -> u16 {
        self.core_end_pos
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
enum TmCropPolicy {
    ExciseTmForSolubleCore = 1,
    ExciseTmSecretedEctodomain = 2,
    ExciseTmCytosolicIntracellular = 3,
    PreserveTmHelices = 4,
}

const _: () = assert!(core::mem::size_of::<Option<TmCropPolicy>>() == 1);

/// Authoritative transmembrane-span source passed into [`compute_soluble_core_crop_with_request`]
/// (`INV-W2A-TM-COOP-DSSP-3`).
///
/// **Coordinate-Frame Invariant**: All spans supplied via [`Self::Corroborated3d`] MUST be in full
/// `request.slice` 1-based coordinates (`1..=seq_len`) and are inserted directly without applying
/// any cassette `+core_offset_u16` shift.
#[derive(Copy, Clone, Debug, Default)]
pub enum TmSpanOverride<'a> {
    /// Detect Hessa et al. (2007) 1D $\alpha$-TM spans directly on the mature chain.
    #[default]
    Predicted1d,
    /// Suppress all 1D predicted TM spans (structurally refuted single buried soluble helix).
    SuppressAllRefuted,
    /// Use 3D-corroborated `TransmembraneHelix` spans in full `request.slice` 1-based coordinates.
    Corroborated3d(&'a [TopologySpanDto]),
}

/// Cohesive request bundle for [`compute_soluble_core_crop_with_request`] (`C3`).
///
/// When `intent` is `None`, applies intent-agnostic soluble-core TM excision
/// (`TmCropPolicy::ExciseTmForSolubleCore`); when `Some(intent)`, applies compartment-aware
/// cropping (`Membrane` preserves TM helices, `Secreted` isolates Type-I ectodomains, `Cytosolic`
/// isolates Type-I intracellular domains).
#[derive(Copy, Clone, Debug)]
pub struct SolubleCoreCropRequest<'a> {
    pub slice: crate::types::PolypeptideSlice<'a>,
    pub explicit_anchors: &'a [ProtectedCoreAnchor],
    pub sp_override: SignalPeptideOverride,
    pub intent: Option<ConstructCompartmentIntent>,
    pub tm_override: TmSpanOverride<'a>,
}

impl<'a> SolubleCoreCropRequest<'a> {
    /// Intent-agnostic soluble-core crop request with empty anchors, predicted SP, and 1D Hessa TM.
    #[inline]
    #[must_use]
    pub const fn new(slice: crate::types::PolypeptideSlice<'a>) -> Self {
        Self {
            slice,
            explicit_anchors: &[],
            sp_override: SignalPeptideOverride::Predicted,
            intent: None,
            tm_override: TmSpanOverride::Predicted1d,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_anchors(mut self, explicit_anchors: &'a [ProtectedCoreAnchor]) -> Self {
        self.explicit_anchors = explicit_anchors;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_sp_override(mut self, sp_override: SignalPeptideOverride) -> Self {
        self.sp_override = sp_override;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_intent(mut self, intent: ConstructCompartmentIntent) -> Self {
        self.intent = Some(intent);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_tm_override(mut self, tm_override: TmSpanOverride<'a>) -> Self {
        self.tm_override = tm_override;
        self
    }

    /// Suppresses all structurally refuted 1D predicted TM spans (`TmSpanOverride::SuppressAllRefuted`).
    #[inline]
    #[must_use]
    pub const fn ignoring_tm(mut self) -> Self {
        self.tm_override = TmSpanOverride::SuppressAllRefuted;
        self
    }
}

fn push_corroborated_tm_spans_full_frame(
    corroborated: &[TopologySpanDto],
    sp_span: Option<ConstructSpan1>,
    seq_len_u16: u16,
    out: &mut Vec<TopologySpanDto>,
) {
    for &sp in corroborated {
        if sp.kind != TopologySpanKind::TransmembraneHelix {
            continue;
        }
        if sp.span.start_1based() < 1 || sp.span.end_1based() > seq_len_u16 {
            continue;
        }
        if sp_span.is_some_and(|s| s.overlaps(sp.span)) {
            continue;
        }
        out.push(sp);
    }
}

/// Minimum residue clearance (`>= 14 aa`) required between an N-glycosylation sequon `Asn`
/// positioned **N-terminal (upstream)** to a following transmembrane helix (`pos < tm_s`, where
/// `Thr/Ser` at `pos + 2` lies 2 residues closer to the bilayer) for ER oligosaccharyltransferase
/// (OST) accessibility (Nilsson & von Heijne 1993, *J. Biol. Chem.* 268:5798; Popov et al. 1997,
/// *J. Biol. Chem.* 272:18325; `INV-S3B-COMPARTMENT-TOPOLOGY-3`).
pub const NILSSON_TM_N_FLANK_CLEARANCE_AA: u16 = 14;

/// Minimum residue clearance (`>= 12 aa`) required between an N-glycosylation sequon `Asn`
/// positioned **C-terminal (downstream)** to a preceding transmembrane helix (`pos > tm_e`) for
/// ER oligosaccharyltransferase (OST) accessibility (Nilsson & von Heijne 1993, *J. Biol. Chem.*
/// 268:5798; Popov et al. 1997, *J. Biol. Chem.* 272:18325).
pub const NILSSON_TM_C_FLANK_CLEARANCE_AA: u16 = 12;

/// Minimum C-flank / lower-bound ER-membrane OST clearance (`12 aa`) retained as an alias for
/// [`NILSSON_TM_C_FLANK_CLEARANCE_AA`].
pub const NILSSON_TM_CLEARANCE_AA: u16 = NILSSON_TM_C_FLANK_CLEARANCE_AA;

/// Returns `true` if `pos_1based` falls inside a [`TopologySpanKind::TransmembraneHelix`] span or
/// violates Nilsson & von Heijne (1993) / Popov et al. (1997) asymmetric ER-membrane OST clearance
/// (`< 14 aa` upstream/N-terminal of a following TM helix, or `< 12 aa` downstream/C-terminal of a
/// preceding TM helix).
#[inline]
#[must_use]
pub fn is_within_tm_clearance_1based(pos_1based: u16, topology_spans: &[TopologySpanDto]) -> bool {
    topology_spans.iter().any(|sp| {
        if sp.kind != TopologySpanKind::TransmembraneHelix {
            return false;
        }
        let tm_s = sp.span.start_1based();
        let tm_e = sp.span.end_1based();
        if pos_1based < tm_s {
            tm_s.saturating_sub(pos_1based) < NILSSON_TM_N_FLANK_CLEARANCE_AA
        } else if pos_1based > tm_e {
            pos_1based.saturating_sub(tm_e) < NILSSON_TM_C_FLANK_CLEARANCE_AA
        } else {
            true
        }
    })
}

fn collect_construct_topology_spans_and_anchors(
    residues: &[Residue],
    sp_end: u16,
    tm_scan_start: usize,
    seq_len_u16: u16,
    explicit_anchors: &[ProtectedCoreAnchor],
    tm_override: TmSpanOverride<'_>,
) -> (Vec<TopologySpanDto>, Vec<ProtectedCoreAnchor>) {
    let mut spans = Vec::new();
    let seq_len = usize::from(seq_len_u16);
    let sp_span_opt = ConstructSpan1::from_raw_1based(1, sp_end);
    if let Some(sp_span) = sp_span_opt {
        spans.push(TopologySpanDto {
            kind: TopologySpanKind::SignalPeptide,
            span: sp_span,
            peak_score: f32::from(sp_end),
            provenance: None,
            oligomer_state: None,
            heptad_stutters: None,
        });
    }
    let mature_start = tm_scan_start.max(usize::from(sp_end)).min(seq_len);
    match tm_override {
        TmSpanOverride::Predicted1d => {
            append_tm_topology_spans(residues, mature_start, seq_len_u16, &mut spans);
        }
        TmSpanOverride::SuppressAllRefuted => {}
        TmSpanOverride::Corroborated3d(corroborated) => {
            push_corroborated_tm_spans_full_frame(
                corroborated,
                sp_span_opt,
                seq_len_u16,
                &mut spans,
            );
        }
    }
    append_coiled_coil_topology_spans(residues, seq_len_u16, &mut spans);
    trim_coiled_coil_terminal_pg_overhangs(residues, &mut spans);

    let soluble_anchors = filter_soluble_core_anchors(
        explicit_anchors,
        &spans,
        sp_end,
        ResidueSpan1Based::new(1, seq_len_u16),
    );
    let metal_exclusions: Vec<ResidueSpan1Based> = soluble_anchors
        .iter()
        .filter(|a| {
            matches!(
                a.kind,
                CoreAnchorKind::MetalCluster | CoreAnchorKind::Folded3dCore
            )
        })
        .map(|a| ResidueSpan1Based::new(a.start_pos, a.end_pos))
        .collect();

    let idr_ctx = MatureChainIdrScanCtx {
        residues,
        mature_start,
        seq_len_u16,
        metal_exclusions: &metal_exclusions,
    };
    append_seg_idr_topology_spans(&idr_ctx, &mut spans);
    append_idr_propensity_topology_spans(&idr_ctx, &mut spans);
    spans.sort_by_key(|s| (s.span, s.kind as u8));
    (spans, soluble_anchors)
}

#[inline]
fn has_tm_in_range(topology_spans: &[TopologySpanDto], lo: u16, hi: u16) -> bool {
    let Some(range) = ConstructSpan1::from_raw_1based(lo, hi) else {
        return false;
    };
    topology_spans
        .iter()
        .any(|s| s.kind == TopologySpanKind::TransmembraneHelix && s.span.overlaps(range))
}

/// Borrowed unfiltered intact-domain guard context passed into [`CoreCropWindowState`]
/// (`INV-CROP-DOMAIN-GUARD-1`, `INV-W1B-SP-CLAMP-1`).
#[derive(Copy, Clone)]
struct DomainGuardCtx<'a> {
    explicit_anchors: &'a [ProtectedCoreAnchor],
    seq_len: u16,
    sp_end: u16,
}

/// Cohesive mutable crop state machine encapsulating segment bounds, active crop bounds,
/// intact-domain bisection guards, and human-readable rationale during N/C-terminal overhang
/// trimming and internal TM partitioning.
struct CoreCropWindowState<'a> {
    topology_spans: &'a [TopologySpanDto],
    soluble_anchors: &'a [ProtectedCoreAnchor],
    domain_guard: DomainGuardCtx<'a>,
    seg_bounds: ResidueSpan1Based,
    crop_bounds: ResidueSpan1Based,
    preserve_tm_helices: bool,
    has_curated_sp: bool,
    rationale: Vec<String>,
}

impl<'a> CoreCropWindowState<'a> {
    const MIN_FOLDED_CORE_LEN: u16 = 30;
    const TERMINAL_TM_ANCHOR_REACH: u16 = 5;
    const MIN_PARTITIONED_ECTODOMAIN_LEN: u16 = 40;

    fn new(
        topology_spans: &'a [TopologySpanDto],
        soluble_anchors: &'a [ProtectedCoreAnchor],
        domain_guard: DomainGuardCtx<'a>,
        initial_bounds: ResidueSpan1Based,
        preserve_tm_helices: bool,
        has_curated_sp: bool,
    ) -> Self {
        Self {
            topology_spans,
            soluble_anchors,
            domain_guard,
            seg_bounds: initial_bounds,
            crop_bounds: initial_bounds,
            preserve_tm_helices,
            has_curated_sp,
            rationale: Vec::new(),
        }
    }

    #[inline]
    fn bisects_intact_domain(&self, bounds: ResidueSpan1Based) -> bool {
        span_bisects_intact_domain_anchor(
            bounds.start_pos,
            bounds.end_pos,
            self.domain_guard.explicit_anchors,
            self.domain_guard.seq_len,
            self.domain_guard.sp_end,
        )
    }

    fn preserve_core_anchor_boundaries(&mut self) {
        let seg_min = self.seg_bounds.start_pos;
        let seg_max = self.seg_bounds.end_pos;
        if self.preserve_tm_helices {
            for tm in self
                .topology_spans
                .iter()
                .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            {
                let tm_start = tm.span.start_1based();
                let tm_end = tm.span.end_1based();
                if tm_start < seg_min || tm_end > seg_max {
                    continue;
                }
                if self.crop_bounds.start_pos > tm_start {
                    self.crop_bounds.start_pos = tm_start;
                }
                if self.crop_bounds.end_pos < tm_end {
                    self.crop_bounds.end_pos = tm_end;
                }
            }
        }
        for cc in self
            .topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::CoiledCoil)
        {
            let cc_start = cc.span.start_1based();
            let cc_end = cc.span.end_1based();
            if cc_start < seg_min || cc_end > seg_max {
                continue;
            }
            if self.crop_bounds.start_pos > cc_start
                && self.crop_bounds.start_pos <= cc_end
                && !has_tm_in_range(
                    self.topology_spans,
                    cc_start,
                    self.crop_bounds.start_pos.saturating_sub(1),
                )
            {
                self.crop_bounds.start_pos = cc_start;
            }
            if self.crop_bounds.end_pos >= cc_start
                && self.crop_bounds.end_pos < cc_end
                && !has_tm_in_range(
                    self.topology_spans,
                    self.crop_bounds.end_pos.saturating_add(1),
                    cc_end,
                )
            {
                self.crop_bounds.end_pos = cc_end;
            }
            if cc_start >= self.crop_bounds.start_pos && cc_end <= self.crop_bounds.end_pos {
                let olig = cc
                    .oligomer_state
                    .unwrap_or(CoiledCoilOligomerState::ParallelDimer)
                    .as_str();
                let stutters = cc.heptad_stutters.unwrap_or(0);
                if stutters > 0 {
                    self.rationale.push(format!(
                        "Retained intact coiled-coil heptad domain (aa {cc_start}..{cc_end}, {olig}, {stutters} heptad stutter shift(s))"
                    ));
                } else {
                    self.rationale.push(format!(
                        "Retained intact coiled-coil heptad domain (aa {cc_start}..{cc_end}, {olig})"
                    ));
                }
            }
        }

        for anchor in self.soluble_anchors {
            if anchor.start_pos < seg_min || anchor.end_pos > seg_max {
                continue;
            }
            if self.crop_bounds.start_pos > anchor.start_pos
                && !has_tm_in_range(
                    self.topology_spans,
                    anchor.start_pos,
                    self.crop_bounds.start_pos.saturating_sub(1),
                )
            {
                self.crop_bounds.start_pos = anchor.start_pos;
            }
            if self.crop_bounds.end_pos < anchor.end_pos
                && !has_tm_in_range(
                    self.topology_spans,
                    self.crop_bounds.end_pos.saturating_add(1),
                    anchor.end_pos,
                )
            {
                self.crop_bounds.end_pos = anchor.end_pos;
            }
            if anchor.kind == CoreAnchorKind::MetalCluster
                && anchor.start_pos >= self.crop_bounds.start_pos
                && anchor.end_pos <= self.crop_bounds.end_pos
            {
                self.rationale.push(format!(
                    "Retained intact structural metal-coordination core (aa {}..{})",
                    anchor.start_pos, anchor.end_pos
                ));
            }
        }
    }

    fn trim_n_terminal_overhangs(&mut self) {
        let mut n_reach = Self::TERMINAL_TM_ANCHOR_REACH;
        while let Some(span) = self.topology_spans.iter().find(|s| {
            s.kind == TopologySpanKind::TransmembraneHelix
                && s.span.start_1based() <= self.crop_bounds.start_pos.saturating_add(n_reach)
                && s.span.end_1based() >= self.crop_bounds.start_pos
        }) {
            let trim_from = self.crop_bounds.start_pos.max(span.span.start_1based());
            let trim_end = span.span.end_1based();
            if trim_end < trim_from {
                break;
            }
            let cand_start = trim_end.saturating_add(1);
            let cand_bounds = ResidueSpan1Based::new(cand_start, self.crop_bounds.end_pos);
            if cand_bounds.len() >= Self::MIN_FOLDED_CORE_LEN
                && !self.bisects_intact_domain(cand_bounds)
            {
                self.rationale.push(format!(
                    "Trimmed N-terminal transmembrane anchor (aa {trim_from}..{trim_end})"
                ));
                self.crop_bounds.start_pos = cand_start;
                self.seg_bounds.start_pos = cand_start;
                n_reach = 0;
            } else {
                break;
            }
        }
    }

    fn trim_c_terminal_overhangs(&mut self) {
        let mut c_reach = Self::TERMINAL_TM_ANCHOR_REACH;
        while let Some(span) = self.topology_spans.iter().rev().find(|s| {
            s.kind == TopologySpanKind::TransmembraneHelix
                && s.span.end_1based().saturating_add(c_reach) >= self.crop_bounds.end_pos
                && s.span.start_1based() <= self.crop_bounds.end_pos
                && s.span.start_1based() > self.crop_bounds.start_pos
        }) {
            let trim_to = self.crop_bounds.end_pos.min(span.span.end_1based());
            let trim_start = span.span.start_1based();
            if trim_start > trim_to || trim_start <= self.crop_bounds.start_pos {
                break;
            }
            let cand_end = trim_start.saturating_sub(1);
            let cand_bounds = ResidueSpan1Based::new(self.crop_bounds.start_pos, cand_end);
            if cand_bounds.len() >= Self::MIN_FOLDED_CORE_LEN
                && !self.bisects_intact_domain(cand_bounds)
            {
                self.rationale.push(format!(
                    "Trimmed C-terminal transmembrane anchor (aa {trim_start}..{trim_to})"
                ));
                self.crop_bounds.end_pos = cand_end;
                self.seg_bounds.end_pos = cand_end;
                c_reach = 0;
            } else {
                break;
            }
        }
    }

    fn is_type1_single_pass(&self) -> bool {
        let mut tm_count = 0usize;
        let mut has_sp = self.has_curated_sp;
        for s in self.topology_spans {
            match s.kind {
                TopologySpanKind::TransmembraneHelix => tm_count += 1,
                TopologySpanKind::SignalPeptide => has_sp = true,
                TopologySpanKind::CoiledCoil | TopologySpanKind::LowComplexityIdr => {}
            }
        }
        tm_count == 1 && has_sp
    }

    fn apply_terminal_core_trims(&mut self, tm_policy: TmCropPolicy) {
        // Universal 1D IDR Abstention: cleave strictly high-confidence SignalPeptide and
        // soluble-intent TransmembraneHelix spans in 1D; under Membrane intent, Hessa TM helices
        // are unconditionally preserved. IDR tail cropping requires 3D/MSA corroboration.
        self.seg_bounds = self.crop_bounds;
        if !self.preserve_tm_helices {
            let is_type1 = self.is_type1_single_pass();
            if !(is_type1 && tm_policy == TmCropPolicy::ExciseTmSecretedEctodomain) {
                self.trim_n_terminal_overhangs();
            }
            if !(is_type1 && tm_policy == TmCropPolicy::ExciseTmCytosolicIntracellular) {
                self.trim_c_terminal_overhangs();
            }
        }
        self.preserve_core_anchor_boundaries();
    }

    fn non_idr_residue_count(&self, bounds: ResidueSpan1Based) -> u16 {
        if bounds.start_pos > bounds.end_pos {
            return 0;
        }
        let mut ordered = 0u16;
        for pos in bounds.start_pos..=bounds.end_pos {
            let in_idr = self.topology_spans.iter().any(|s| {
                s.kind == TopologySpanKind::LowComplexityIdr
                    && pos >= s.span.start_1based()
                    && pos <= s.span.end_1based()
            });
            if !in_idr {
                ordered = ordered.saturating_add(1);
            }
        }
        ordered
    }

    /// Evaluates a candidate non-TM segment `[seg.start_pos..=seg.end_pos]` via terminal trimming
    /// and returns `(ordered_non_idr_len, trimmed_len, crop_bounds, rationale)` when the trimmed
    /// soluble core meets `MIN_PARTITIONED_ECTODOMAIN_LEN` (`>= 40 aa`).
    fn evaluate_partition_segment(
        &self,
        seg: ResidueSpan1Based,
    ) -> Option<((u16, u16), ResidueSpan1Based, Vec<String>)> {
        if seg.len() < Self::MIN_PARTITIONED_ECTODOMAIN_LEN {
            return None;
        }
        let mut sub_state = Self::new(
            self.topology_spans,
            self.soluble_anchors,
            self.domain_guard,
            seg,
            false,
            self.has_curated_sp,
        );
        sub_state.apply_terminal_core_trims(TmCropPolicy::ExciseTmForSolubleCore);
        let trimmed_len = sub_state.crop_bounds.len();
        if trimmed_len < Self::MIN_PARTITIONED_ECTODOMAIN_LEN
            || self.bisects_intact_domain(sub_state.crop_bounds)
        {
            return None;
        }
        let ordered_len = self.non_idr_residue_count(sub_state.crop_bounds);
        Some((
            (ordered_len, trimmed_len),
            sub_state.crop_bounds,
            sub_state.rationale,
        ))
    }

    /// When one or more internal `TransmembraneHelix` spans remain inside `self.crop_bounds`
    /// after terminal trimming (e.g., Type-I single-pass receptors like `EGFR` or `DAG1_HUMAN`),
    /// partitions the range around internal TM spans without 1D IDR trimming and selects the
    /// intent-aligned soluble compartment (`INV-D2-TYPE1-CROP-ORIENTATION-9`,
    /// `INV-CROP-TM-PARTITION-1`).
    ///
    /// For Type-I single-pass receptors (`SignalPeptide` + 1 internal `TransmembraneHelix`):
    /// - [`TmCropPolicy::ExciseTmSecretedEctodomain`] selects the pre-TM1 ectodomain when its
    ///   ordered non-IDR core is `>= 40 aa`.
    /// - [`TmCropPolicy::ExciseTmCytosolicIntracellular`] selects the post-TM1 intracellular
    ///   domain when its ordered non-IDR core is `>= 40 aa`.
    /// - Otherwise falls back to the compartment (`>= 40 aa`) with the largest ordered core.
    ///
    /// Returns `true` when unpartitionable multi-pass/short TM topology resets `self.crop_bounds`
    /// to `fallback_bounds` (lacking any $\ge 40\text{ aa}$ soluble domain).
    fn select_type1_intent_segment(
        &self,
        segments: &[ResidueSpan1Based],
        tm1_start: u16,
        tm1_end: u16,
        tm_policy: TmCropPolicy,
    ) -> Option<(ResidueSpan1Based, Vec<String>, &'static str)> {
        let (cand, label) = match tm_policy {
            TmCropPolicy::ExciseTmSecretedEctodomain => (
                segments.iter().copied().find(|seg| seg.end_pos < tm1_start),
                "secreted ectodomain",
            ),
            TmCropPolicy::ExciseTmCytosolicIntracellular => (
                segments.iter().copied().find(|seg| seg.start_pos > tm1_end),
                "cytosolic intracellular domain",
            ),
            _ => return None,
        };
        let ((ordered_len, _), bounds, rat) = self.evaluate_partition_segment(cand?)?;
        (ordered_len >= Self::MIN_PARTITIONED_ECTODOMAIN_LEN).then_some((bounds, rat, label))
    }

    fn segment_has_disjoint_soluble_anchor(&self, seg: ResidueSpan1Based) -> bool {
        self.domain_guard.explicit_anchors.iter().any(|a| {
            a.start_pos >= seg.start_pos
                && a.end_pos <= seg.end_pos
                && a.end_pos.saturating_sub(a.start_pos).saturating_add(1) >= 60
        })
    }

    fn partition_around_internal_tm_spans(
        &mut self,
        fallback_bounds: ResidueSpan1Based,
        tm_policy: TmCropPolicy,
    ) -> bool {
        let internal_tms: Vec<&TopologySpanDto> = self
            .topology_spans
            .iter()
            .filter(|s| {
                s.kind == TopologySpanKind::TransmembraneHelix
                    && s.span.start_1based() <= self.crop_bounds.end_pos
                    && s.span.end_1based() >= self.crop_bounds.start_pos
            })
            .collect();
        if internal_tms.is_empty() {
            return false;
        }
        let is_multipass = internal_tms.len() >= 2;

        let mut segments: Vec<ResidueSpan1Based> = Vec::new();
        let mut cursor = self.crop_bounds.start_pos;
        for tm in &internal_tms {
            let tm_start = tm.span.start_1based();
            if tm_start > cursor {
                segments.push(ResidueSpan1Based::new(cursor, tm_start.saturating_sub(1)));
            }
            cursor = tm.span.end_1based().saturating_add(1);
        }
        if cursor <= self.crop_bounds.end_pos {
            segments.push(ResidueSpan1Based::new(cursor, self.crop_bounds.end_pos));
        }

        let is_type1 = internal_tms.len() == 1
            && (self.has_curated_sp
                || self
                    .topology_spans
                    .iter()
                    .any(|s| s.kind == TopologySpanKind::SignalPeptide));
        let tm1_start = internal_tms[0].span.start_1based();
        let tm1_end = internal_tms[0].span.end_1based();

        if is_type1 {
            if let Some((pref_bounds, seg_rat, domain_label)) =
                self.select_type1_intent_segment(&segments, tm1_start, tm1_end, tm_policy)
            {
                self.rationale
                    .retain(|r| !r.starts_with("Retained intact "));
                self.rationale.push(format!(
                    "Partitioned around Type I single-pass transmembrane helix (aa {tm1_start}..{tm1_end}) to isolate {domain_label} (aa {}..{})",
                    pref_bounds.start_pos, pref_bounds.end_pos
                ));
                self.rationale.extend(seg_rat);
                self.crop_bounds = pref_bounds;
                return false;
            }
            if tm_policy == TmCropPolicy::ExciseTmCytosolicIntracellular {
                self.crop_bounds = fallback_bounds;
                self.rationale.clear();
                self.rationale.push(
                    "Type I single-pass transmembrane protein lacks a contiguous >= 40 aa folded intracellular cytosolic core; cytosolic cropping abstained (use Secreted intent for the ectodomain or Membrane intent)"
                        .to_owned(),
                );
                return true;
            }
        }

        let mut best_seg: Option<((u16, u16), ResidueSpan1Based, Vec<String>)> = None;
        let mut any_rejected_for_domain_bisection = false;
        for &seg in &segments {
            if is_multipass && !self.segment_has_disjoint_soluble_anchor(seg) {
                continue;
            }
            if let Some((rank_key, bounds, rat)) = self.evaluate_partition_segment(seg) {
                if best_seg
                    .as_ref()
                    .is_none_or(|(best_rank, _, _)| rank_key > *best_rank)
                {
                    best_seg = Some((rank_key, bounds, rat));
                }
            } else if seg.len() >= Self::MIN_PARTITIONED_ECTODOMAIN_LEN
                && self.bisects_intact_domain(seg)
            {
                any_rejected_for_domain_bisection = true;
            }
        }

        if let Some((_, best_bounds, seg_rat)) = best_seg {
            self.rationale
                .retain(|r| !r.starts_with("Retained intact "));
            self.rationale.push(format_partition_flanking_tm_rationale(
                &internal_tms,
                best_bounds,
            ));
            self.rationale.extend(seg_rat);
            self.crop_bounds = best_bounds;
            false
        } else {
            self.crop_bounds = fallback_bounds;
            self.rationale.clear();
            let note = if any_rejected_for_domain_bisection {
                "Internal transmembrane helix lies inside an intact globular domain; soluble-core partitioning abstained to avoid domain bisection (use Membrane/Detergent intent or verify in 3D)"
            } else {
                "Multi-pass or short transmembrane topology lacks a contiguous >= 40 aa soluble domain; use Membrane/Detergent intent"
            };
            self.rationale.push(note.to_owned());
            true
        }
    }
}

fn format_partition_flanking_tm_rationale(
    internal_tms: &[&TopologySpanDto],
    best_bounds: ResidueSpan1Based,
) -> String {
    let left_tm = internal_tms
        .iter()
        .rev()
        .find(|tm| tm.span.end_1based() < best_bounds.start_pos)
        .map(|tm| (tm.span.start_1based(), tm.span.end_1based()));
    let right_tm = internal_tms
        .iter()
        .find(|tm| tm.span.start_1based() > best_bounds.end_pos)
        .map(|tm| (tm.span.start_1based(), tm.span.end_1based()));
    match (left_tm, right_tm) {
        (Some((ls, le)), Some((rs, re))) => format!(
            "Partitioned between internal transmembrane helices (aa {ls}..{le} and aa {rs}..{re}) to isolate primary soluble core (aa {}..{})",
            best_bounds.start_pos, best_bounds.end_pos
        ),
        (Some((ts, te)), None) | (None, Some((ts, te))) => format!(
            "Partitioned around internal transmembrane helix (aa {ts}..{te}) to isolate primary soluble core (aa {}..{})",
            best_bounds.start_pos, best_bounds.end_pos
        ),
        (None, None) => {
            let (ts, te) = internal_tms
                .first()
                .map_or((0, 0), |tm| (tm.span.start_1based(), tm.span.end_1based()));
            format!(
                "Partitioned around internal transmembrane helix (aa {ts}..{te}) to isolate primary soluble core (aa {}..{})",
                best_bounds.start_pos, best_bounds.end_pos
            )
        }
    }
}

fn filter_soluble_core_anchors(
    explicit_anchors: &[ProtectedCoreAnchor],
    topology_spans: &[TopologySpanDto],
    sp_end_u16: u16,
    core_bounds: ResidueSpan1Based,
) -> Vec<ProtectedCoreAnchor> {
    let min_bound = core_bounds.start_pos.max(1);
    let max_bound = core_bounds.end_pos;
    let mut active = Vec::with_capacity(explicit_anchors.len());
    for anchor in explicit_anchors {
        if !anchor.kind.is_compact_core_anchor() {
            continue;
        }
        if anchor.core_start_pos < min_bound || anchor.core_end_pos > max_bound {
            continue;
        }
        let core_s = anchor.core_start_pos.max(min_bound).min(max_bound);
        let core_e = anchor.core_end_pos.max(min_bound).min(max_bound);
        if core_s > core_e || (sp_end_u16 > 0 && core_s <= sp_end_u16) {
            continue;
        }
        let mut comp_min = sp_end_u16.saturating_add(1).max(min_bound);
        let mut comp_max = max_bound;
        let mut overlaps_tm = false;
        for tm in topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        {
            let tm_start = tm.span.start_1based();
            let tm_end = tm.span.end_1based();
            if core_s <= tm_end && core_e >= tm_start {
                overlaps_tm = true;
                break;
            }
            if tm_end < core_s {
                comp_min = comp_min.max(tm_end.saturating_add(1));
            } else if tm_start > core_e {
                comp_max = comp_max.min(tm_start.saturating_sub(1));
            }
        }
        if overlaps_tm || comp_min > comp_max {
            continue;
        }
        let clamped_s = anchor.start_pos.max(comp_min).min(core_s);
        let clamped_e = anchor.end_pos.min(comp_max).max(core_e);
        active.push(ProtectedCoreAnchor {
            start_pos: clamped_s,
            end_pos: clamped_e,
            kind: anchor.kind,
            core_start_pos: core_s,
            core_end_pos: core_e,
        });
    }
    active.sort_by_key(|a| (a.start_pos, a.end_pos, a.kind as u8));
    active.dedup_by_key(|a| (a.start_pos, a.end_pos, a.kind));
    active
}

struct CassetteTopologyEvaluation {
    sp_cleave: Option<u16>,
    sp_span: Option<ResidueSpan1Based>,
    topology_spans: Vec<TopologySpanDto>,
    soluble_anchors: Vec<ProtectedCoreAnchor>,
}

fn resolve_cassette_signal_peptide(
    core_slice: &[Residue],
    core_s0: usize,
    localized_sp: LocalizedSignalPeptide,
) -> (Option<u16>, Option<ResidueSpan1Based>, usize) {
    match localized_sp {
        LocalizedSignalPeptide::NativeLeading { span } => {
            let sp_end = span.end_1based();
            let mature_rel = usize::from(sp_end)
                .saturating_sub(core_s0)
                .min(core_slice.len());
            (
                Some(sp_end),
                Some(ResidueSpan1Based::new(1, sp_end)),
                mature_rel,
            )
        }
        LocalizedSignalPeptide::MisorderedBehindTag { sp_span, .. } => {
            let sp_end = sp_span.end_1based();
            let mature_rel = usize::from(sp_end)
                .saturating_sub(core_s0)
                .min(core_slice.len());
            (
                Some(sp_end),
                Some(ResidueSpan1Based::new(sp_span.start_1based(), sp_end)),
                mature_rel,
            )
        }
        LocalizedSignalPeptide::Absent => (None, None, 0),
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "core_s0 and core_slice.len() are bounded by residues.len() <= u16::MAX"
)]
fn evaluate_cassette_core_topology(
    core_slice: &[Residue],
    params: &CassetteCropParams<'_>,
) -> CassetteTopologyEvaluation {
    let core_s0 = params.core_s0;
    let core_offset_u16 = core_s0 as u16;
    let core_len_u16 = core_slice.len() as u16;
    let core_bounds = ResidueSpan1Based::new(core_offset_u16 + 1, core_offset_u16 + core_len_u16);
    let (sp_cleave, sp_span, mature_start_rel) =
        resolve_cassette_signal_peptide(core_slice, core_s0, params.localized_sp);
    let sp_end = sp_cleave.unwrap_or(0);

    let mut spans: Vec<TopologySpanDto> = Vec::new();
    let sp_span_1b = sp_span.and_then(ResidueSpan1Based::to_span1);
    if let (Some(sp), Some(sp_s1)) = (sp_span, sp_span_1b) {
        spans.push(TopologySpanDto {
            kind: TopologySpanKind::SignalPeptide,
            span: sp_s1,
            peak_score: f32::from(sp.len()),
            oligomer_state: None,
            heptad_stutters: None,
            provenance: None,
        });
    }

    let mut core_spans: Vec<TopologySpanDto> = Vec::new();
    match params.tm_override {
        TmSpanOverride::Predicted1d => {
            append_tm_topology_spans(core_slice, mature_start_rel, core_len_u16, &mut core_spans);
        }
        TmSpanOverride::SuppressAllRefuted => {}
        TmSpanOverride::Corroborated3d(corroborated) => {
            let full_seq_len_u16 = params.slice.len() as u16;
            push_corroborated_tm_spans_full_frame(
                corroborated,
                sp_span_1b,
                full_seq_len_u16,
                &mut spans,
            );
        }
    }
    append_coiled_coil_topology_spans(core_slice, core_len_u16, &mut core_spans);
    trim_coiled_coil_terminal_pg_overhangs(core_slice, &mut core_spans);
    for mut s in core_spans {
        if let Some(shifted) = s.span.checked_shift(core_offset_u16) {
            s.span = shifted;
            spans.push(s);
        }
    }

    let soluble_anchors =
        filter_soluble_core_anchors(params.explicit_anchors, &spans, sp_end, core_bounds);
    let metal_exclusions: Vec<ResidueSpan1Based> = soluble_anchors
        .iter()
        .filter(|a| {
            matches!(
                a.kind,
                CoreAnchorKind::MetalCluster | CoreAnchorKind::Folded3dCore
            )
        })
        .map(|a| {
            ResidueSpan1Based::new(
                a.start_pos.saturating_sub(core_offset_u16),
                a.end_pos.saturating_sub(core_offset_u16),
            )
        })
        .collect();

    let idr_ctx = MatureChainIdrScanCtx {
        residues: core_slice,
        mature_start: mature_start_rel,
        seq_len_u16: core_len_u16,
        metal_exclusions: &metal_exclusions,
    };
    let mut idr_spans: Vec<TopologySpanDto> = Vec::new();
    append_seg_idr_topology_spans(&idr_ctx, &mut idr_spans);
    append_idr_propensity_topology_spans(&idr_ctx, &mut idr_spans);
    for mut s in idr_spans {
        if let Some(shifted) = s.span.checked_shift(core_offset_u16) {
            s.span = shifted;
            spans.push(s);
        }
    }
    spans.sort_by_key(|s| (s.span, s.kind as u8));

    CassetteTopologyEvaluation {
        sp_cleave,
        sp_span,
        topology_spans: spans,
        soluble_anchors,
    }
}

struct CassetteCropParams<'a> {
    slice: crate::types::PolypeptideSlice<'a>,
    core_s0: usize,
    core_e0: usize,
    localized_sp: LocalizedSignalPeptide,
    sp_override: SignalPeptideOverride,
    explicit_anchors: &'a [ProtectedCoreAnchor],
    tm_policy: TmCropPolicy,
    tm_override: TmSpanOverride<'a>,
}

impl CassetteCropParams<'_> {
    fn snap_preserved_cassette_termini(
        &self,
        state: &mut CoreCropWindowState<'_>,
        core_bounds: ResidueSpan1Based,
        seq_len: u16,
    ) {
        if state.crop_bounds.start_pos == core_bounds.start_pos {
            if let LocalizedSignalPeptide::NativeLeading { span } = self.localized_sp {
                let sp_outer = span.end_1based();
                let post_sp_start = sp_outer.saturating_add(1);
                if state
                    .crop_bounds
                    .end_pos
                    .saturating_sub(post_sp_start)
                    .saturating_add(1)
                    >= CoreCropWindowState::MIN_FOLDED_CORE_LEN
                {
                    state.crop_bounds.start_pos = post_sp_start;
                    if self.core_s0 > 0 {
                        state
                            .rationale
                            .insert(0, format!("{SP_TRIM_RATIONALE_PREFIX} (aa 1..{sp_outer})"));
                    }
                } else {
                    state.crop_bounds.start_pos = 1;
                }
            } else {
                state.crop_bounds.start_pos = 1;
            }
        }
        if state.crop_bounds.end_pos == core_bounds.end_pos {
            state.crop_bounds.end_pos = seq_len;
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "residues.len(), core_s0, and core_e0 are bounded by u16::MAX"
)]
fn compute_cassette_aware_core_crop(params: &CassetteCropParams<'_>) -> SolubleCoreCropDto {
    let residues = params.slice.residues();
    let seq_len = residues.len() as u16;
    let core_slice = &residues[params.core_s0..params.core_e0];
    let core_offset_u16 = params.core_s0 as u16;
    let core_len_u16 = core_slice.len() as u16;
    let core_bounds = ResidueSpan1Based::new(core_offset_u16 + 1, core_offset_u16 + core_len_u16);
    let eval = evaluate_cassette_core_topology(core_slice, params);

    let preserve_tm = params.tm_policy == TmCropPolicy::PreserveTmHelices;
    let has_curated_sp = matches!(
        params.sp_override,
        SignalPeptideOverride::Curated {
            has_signal_peptide: true,
            ..
        }
    );
    let mut state = CoreCropWindowState::new(
        &eval.topology_spans,
        &eval.soluble_anchors,
        DomainGuardCtx {
            explicit_anchors: params.explicit_anchors,
            seq_len,
            sp_end: eval.sp_cleave.unwrap_or(0),
        },
        core_bounds,
        preserve_tm,
        has_curated_sp,
    );
    if let Some(sp) = eval.sp_span
        && sp.end_pos >= core_bounds.start_pos
    {
        let cand_start = sp.end_pos.saturating_add(1);
        if core_bounds
            .end_pos
            .saturating_sub(cand_start)
            .saturating_add(1)
            >= CoreCropWindowState::MIN_FOLDED_CORE_LEN
        {
            state.crop_bounds.start_pos = cand_start;
            if sp.start_pos == 1 {
                state
                    .rationale
                    .push(format!("{SP_TRIM_RATIONALE_PREFIX} (aa 1..{})", sp.end_pos));
            } else {
                state.rationale.push(format!(
                    "Trimmed masked N-terminal secretory signal peptide and upstream tag cassette (aa 1..{})",
                    sp.end_pos
                ));
            }
        }
    }

    state.apply_terminal_core_trims(params.tm_policy);
    let unpartitionable_tm_fallback = if preserve_tm {
        false
    } else {
        state.partition_around_internal_tm_spans(
            ResidueSpan1Based::new(1, seq_len),
            params.tm_policy,
        )
    };
    if !unpartitionable_tm_fallback {
        params.snap_preserved_cassette_termini(&mut state, core_bounds, seq_len);
    }

    let CoreCropWindowState {
        crop_bounds,
        rationale,
        ..
    } = state;
    finalize_soluble_core_crop_dto(
        crop_bounds,
        rationale,
        params.slice,
        eval.sp_cleave,
        eval.topology_spans,
        seq_len,
    )
}

fn finalize_soluble_core_crop_dto(
    crop_bounds: ResidueSpan1Based,
    mut rationale: Vec<String>,
    slice: crate::types::PolypeptideSlice<'_>,
    sp_cleave: Option<u16>,
    topology_spans: Vec<TopologySpanDto>,
    seq_len: u16,
) -> SolubleCoreCropDto {
    let start_pos = crop_bounds.start_pos;
    let end_pos = crop_bounds.end_pos;
    let trimmed_n = start_pos.saturating_sub(1);
    let trimmed_c = seq_len.saturating_sub(end_pos);
    let crop_applied = trimmed_n > 0 || trimmed_c > 0;
    if !crop_applied {
        rationale.retain(|r| !r.starts_with("Retained intact structural metal-coordination core"));
    }

    let mut dto = SolubleCoreCropDto {
        recommended_span: crop_bounds.to_span1(),
        crop_applied,
        trimmed_n_term_residues: trimmed_n,
        trimmed_c_term_residues: trimmed_c,
        signal_peptide_cleavage_pos: sp_cleave.and_then(ConstructPos1::new),
        topology_spans,
        rationale,
        removed_functional_motifs: Vec::new(),
    };
    // INV-CROP-ALL-IDR-ABSTAIN-1 (aligned with `coherence.rs` Rule 11 `CropLeavesAllIdr`):
    // abstain cleanly whenever a 100%-disordered full-length chain (`max_idr_span_len() >= seq_len`)
    // would still leave zero non-IDR folded core inside `recommended_span`.
    if dto.crop_applied
        && let Some(rec) = dto.recommended_span
        && dto.max_idr_span_len() >= seq_len
        && dto.idr_covered_residues_in_span(rec) >= rec.len_u16()
    {
        dto.crop_applied = false;
        dto.recommended_span = ConstructSpan1::from_raw_1based(1, seq_len);
        dto.trimmed_n_term_residues = 0;
        dto.trimmed_c_term_residues = 0;
        dto.rationale.clear();
        dto.rationale.push(
            "Full-length chain is 100% intrinsically disordered with zero surviving folded core; soluble-core cropping abstained"
                .to_owned(),
        );
    }
    dto.populate_removed_functional_motifs(slice);
    dto
}

/// Computes the deterministic 1-click soluble folded-core crop (`recommended_span`),
/// topology span intervals, and pH 7.4 isoelectric dead-zone risk with explicit structural core anchors
/// (`INV-WAVE4-CORE-ANCHOR-UNION-1`, `INV-POLYPEPTIDE-SLICE-TOTALITY-1`).
#[must_use]
pub fn compute_soluble_core_crop_with_anchors(
    slice: crate::types::PolypeptideSlice<'_>,
    explicit_anchors: &[ProtectedCoreAnchor],
) -> SolubleCoreCropDto {
    compute_soluble_core_crop_with_request(
        &SolubleCoreCropRequest::new(slice).with_anchors(explicit_anchors),
    )
}

/// Computes the deterministic 1-click core crop honoring optional compartment intent, explicit
/// structural core anchors, [`SignalPeptideOverride`], and [`TmSpanOverride`]
/// (`INV-W2A-TM-COOP-DSSP-3`, `INV-W2A-TM-BUNDLE-RESCUE-4`, `C3`).
#[must_use]
pub fn compute_soluble_core_crop_with_request(
    req: &SolubleCoreCropRequest<'_>,
) -> SolubleCoreCropDto {
    let tm_policy = match req.intent {
        None => TmCropPolicy::ExciseTmForSolubleCore,
        Some(ConstructCompartmentIntent::Membrane) => TmCropPolicy::PreserveTmHelices,
        Some(ConstructCompartmentIntent::Secreted) => TmCropPolicy::ExciseTmSecretedEctodomain,
        Some(ConstructCompartmentIntent::Cytosolic) => TmCropPolicy::ExciseTmCytosolicIntracellular,
    };
    compute_soluble_core_crop_impl(
        req.slice,
        req.explicit_anchors,
        tm_policy,
        req.sp_override,
        req.tm_override,
    )
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "residues.len() is explicitly clamped to usize::from(u16::MAX)"
)]
fn compute_soluble_core_crop_impl(
    input_slice: crate::types::PolypeptideSlice<'_>,
    explicit_anchors: &[ProtectedCoreAnchor],
    tm_policy: TmCropPolicy,
    sp_override: SignalPeptideOverride,
    tm_override: TmSpanOverride<'_>,
) -> SolubleCoreCropDto {
    let seq_len_usize = input_slice.len().min(usize::from(u16::MAX));
    let slice = input_slice
        .subslice(0..seq_len_usize)
        .unwrap_or_else(|| crate::types::PolypeptideSlice::cropped(&[]));
    let residues = slice.residues();
    let seq_len = seq_len_usize as u16;
    if seq_len == 0 {
        return SolubleCoreCropDto {
            recommended_span: None,
            crop_applied: false,
            trimmed_n_term_residues: 0,
            trimmed_c_term_residues: 0,
            signal_peptide_cleavage_pos: None,
            topology_spans: Vec::new(),
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        };
    }

    let (localized_sp, cassette) = localize_tag_aware_signal_peptide(
        slice,
        sp_override,
        PredictedSpClampPolicy::Unclamped,
        ExtremeCTagPolicy::Detect,
    );
    let sp_cleave = localized_sp.cleavage_end();
    let core_s0 = cassette.n_synthetic_end.min(seq_len_usize);
    let core_e0 = cassette.c_synthetic_start.min(seq_len_usize).max(core_s0);
    if (core_s0 > 0 || core_e0 < seq_len_usize) && (core_e0 - core_s0) >= MIN_MATURE_CORE_LEN {
        return compute_cassette_aware_core_crop(&CassetteCropParams {
            slice,
            core_s0,
            core_e0,
            localized_sp,
            sp_override,
            explicit_anchors,
            tm_policy,
            tm_override,
        });
    }

    let sp_end = sp_cleave.unwrap_or(0);
    let tm_scan_start =
        super::topology::tm_n_term_exclusion_end_residues(slice, sp_end, sp_override);

    let (topology_spans, soluble_anchors) = collect_construct_topology_spans_and_anchors(
        residues,
        sp_end,
        tm_scan_start,
        seq_len,
        explicit_anchors,
        tm_override,
    );

    let preserve_tm = tm_policy == TmCropPolicy::PreserveTmHelices;
    let has_curated_sp = matches!(
        sp_override,
        SignalPeptideOverride::Curated {
            has_signal_peptide: true,
            ..
        }
    );
    let mut state = CoreCropWindowState::new(
        &topology_spans,
        &soluble_anchors,
        DomainGuardCtx {
            explicit_anchors,
            seq_len,
            sp_end,
        },
        ResidueSpan1Based::new(1, seq_len),
        preserve_tm,
        has_curated_sp,
    );

    if sp_end > 0 {
        let cand_start = sp_end.saturating_add(1);
        if seq_len.saturating_sub(cand_start).saturating_add(1)
            >= CoreCropWindowState::MIN_FOLDED_CORE_LEN
        {
            state.crop_bounds.start_pos = cand_start;
            state
                .rationale
                .push(format!("{SP_TRIM_RATIONALE_PREFIX} (aa 1..{sp_end})"));
        }
    }

    state.apply_terminal_core_trims(tm_policy);
    if !preserve_tm {
        let _ =
            state.partition_around_internal_tm_spans(ResidueSpan1Based::new(1, seq_len), tm_policy);
    }

    let CoreCropWindowState {
        crop_bounds,
        rationale,
        ..
    } = state;
    finalize_soluble_core_crop_dto(
        crop_bounds,
        rationale,
        slice,
        sp_cleave,
        topology_spans,
        seq_len,
    )
}

/// Computes the deterministic 1-click soluble folded-core crop (`recommended_span`),
/// topology span intervals, and pH 7.4 isoelectric dead-zone risk for a [`crate::types::PolypeptideSlice`]
/// (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`).
///
/// Automatically extracts 1D curated multi-knuckle structural metal-chelation core anchors via
/// [`crate::prosite::extract_curated_structural_metal_clusters`] (`INV-WAVE4-CORE-ANCHOR-UNION-1`),
/// ensuring 100% parity across Rust CLI, REST, MCP, and `wasm32-unknown-unknown` (`workbench-wasm`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "slice.len() is explicitly clamped to usize::from(u16::MAX)"
)]
pub fn compute_soluble_core_crop(slice: crate::types::PolypeptideSlice<'_>) -> SolubleCoreCropDto {
    let seq_len = slice.len().min(usize::from(u16::MAX)) as u16;
    if seq_len == 0 {
        return compute_soluble_core_crop_with_anchors(slice, &[]);
    }
    let anchors: Vec<ProtectedCoreAnchor> =
        crate::prosite::extract_curated_structural_metal_clusters(slice.residues())
            .into_iter()
            .map(|span| ProtectedCoreAnchor::metal_cluster(span.start_pos, span.end_pos, seq_len))
            .collect();
    compute_soluble_core_crop_with_anchors(slice, &anchors)
}

/// Closed 3-variant N-terminal membrane topology prediction (`size_of::<Option<...>>() == 1`)
/// used to gate cytosolic Arg/N-end rule (`ClpS`/`UBR`) accessibility under `Membrane` intent.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MembraneNTermTopology {
    /// N-terminus faces the cytosol (e.g., Type-II / positive-inside `N_in` TM protein without SP).
    #[default]
    CytosolicInside = 1,
    /// N-terminus faces the ER lumen, extracellular space, or periplasm (N-terminal signal peptide
    /// present or von Heijne positive-inside rule predicts `N_out`).
    LumenalOrPeriplasmicOutside = 2,
    /// No TM helix or SP detected, or flanking positive-charge sums are tied/uninformative.
    Indeterminate = 3,
}

const _: () = assert!(core::mem::size_of::<MembraneNTermTopology>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MembraneNTermTopology>>() == 1);

/// Closed 1-byte wire-facing transmembrane N-terminal orientation emitted on
/// `ChainViabilityDto::tm_orientation` strictly when `tm_helices > 0`
/// (`INV-W11B-TOPO-SIDEDNESS-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TmOrientation {
    /// N-terminus faces the ER lumen, extracellular space, or periplasm (`"n_out"`).
    #[serde(rename = "n_out")]
    NOut = 1,
    /// N-terminus faces the cytosol / intracellular space (`"n_in"`).
    #[serde(rename = "n_in")]
    NIn = 2,
    /// Orientation abstained (low `PVTOPO01` confidence `< 0.85`, conflicting 3D disulfide
    /// sidedness, or uninformative orientation; `"indeterminate"`).
    #[serde(rename = "indeterminate")]
    Indeterminate = 3,
}

const _: () = assert!(core::mem::size_of::<TmOrientation>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TmOrientation>>() == 1);

impl TmOrientation {
    /// Converts internal [`MembraneNTermTopology`] into its canonical wire representation.
    #[inline]
    #[must_use]
    pub const fn from_n_term_topology(topo: MembraneNTermTopology) -> Self {
        match topo {
            MembraneNTermTopology::LumenalOrPeriplasmicOutside => Self::NOut,
            MembraneNTermTopology::CytosolicInside => Self::NIn,
            MembraneNTermTopology::Indeterminate => Self::Indeterminate,
        }
    }

    /// Returns the canonical lowercase wire string (`"n_out"` | `"n_in"` | `"indeterminate"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NOut => "n_out",
            Self::NIn => "n_in",
            Self::Indeterminate => "indeterminate",
        }
    }
}

impl From<MembraneNTermTopology> for TmOrientation {
    #[inline]
    fn from(topo: MembraneNTermTopology) -> Self {
        Self::from_n_term_topology(topo)
    }
}

#[inline]
fn count_basic_kr(slice: &[Residue]) -> usize {
    slice
        .iter()
        .filter(|&&r| matches!(r, Residue::K | Residue::R))
        .count()
}

#[inline]
fn count_inter_tm_flank_kr(residues: &[Residue], lo: usize, hi: usize) -> usize {
    if lo >= hi {
        return 0;
    }
    if hi - lo <= 30 {
        count_basic_kr(&residues[lo..hi])
    } else {
        count_basic_kr(&residues[lo..(lo + 15)]) + count_basic_kr(&residues[(hi - 15)..hi])
    }
}

/// Single-source-of-truth von Heijne (1986, 1992) positive-inside membrane orientation evidence
/// (`INV-W2A-TM-BUNDLE-RESCUE-4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MembraneTopologyEvidence {
    pub topology: MembraneNTermTopology,
    pub n_side_kr: u16,
    pub opp_side_kr: u16,
}

impl MembraneTopologyEvidence {
    /// Absolute positive-inside `K + R` contrast `|opp_side_kr - n_side_kr|`.
    #[inline]
    #[must_use]
    pub const fn kr_contrast(self) -> u16 {
        self.opp_side_kr.abs_diff(self.n_side_kr)
    }
}

/// Evaluates N-terminal membrane orientation and flanking `K + R` counts via von Heijne's
/// positive-inside rule (1986, 1992).
#[must_use]
pub fn evaluate_membrane_n_term_topology_evidence(
    residues: &[Residue],
    topology_spans: &[TopologySpanDto],
    has_signal_peptide: bool,
) -> MembraneTopologyEvidence {
    if has_signal_peptide
        || topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::SignalPeptide)
    {
        return MembraneTopologyEvidence {
            topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
            n_side_kr: 0,
            opp_side_kr: 0,
        };
    }
    let n = residues.len();
    let mut tms: Vec<(usize, usize)> = topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .filter_map(|s| {
            let s0 = usize::from(s.span.start_1based().saturating_sub(1)).min(n);
            let e0 = usize::from(s.span.end_1based()).min(n);
            (s0 < e0).then_some((s0, e0))
        })
        .collect();
    if tms.is_empty() {
        return MembraneTopologyEvidence {
            topology: MembraneNTermTopology::Indeterminate,
            n_side_kr: 0,
            opp_side_kr: 0,
        };
    }
    tms.sort_unstable();

    // Type-IV tail-anchored (TA) membrane proteins (Kutay et al. 1993, *Trends Cell Biol.*
    // 3:399-404; Borgese et al. 2007): lack an N-terminal signal peptide, carry a single TM
    // helix terminating within <= 30 aa of the C-terminus, and expose a larger N-terminal
    // cytosolic domain (`N_in / C_out`).
    if tms.len() == 1 {
        let n_flank_len = tms[0].0;
        let c_tail_len = n.saturating_sub(tms[0].1);
        if c_tail_len <= 30 && n_flank_len > c_tail_len && n_flank_len >= 30 {
            return MembraneTopologyEvidence {
                topology: MembraneNTermTopology::CytosolicInside,
                n_side_kr: 0,
                opp_side_kr: 0,
            };
        }
    }

    let mut n_side_kr = count_basic_kr(&residues[tms[0].0.saturating_sub(15)..tms[0].0]);
    let mut opp_side_kr = 0usize;

    for (loop_idx, pair) in tms.windows(2).enumerate() {
        let kr = count_inter_tm_flank_kr(residues, pair[0].1, pair[1].0);
        if (loop_idx + 1).is_multiple_of(2) {
            n_side_kr += kr;
        } else {
            opp_side_kr += kr;
        }
    }

    let last_end = tms[tms.len() - 1].1;
    let tail_kr = count_basic_kr(&residues[last_end..(last_end + 15).min(n)]);
    if tms.len().is_multiple_of(2) {
        n_side_kr += tail_kr;
    } else {
        opp_side_kr += tail_kr;
    }

    let topology = match opp_side_kr.cmp(&n_side_kr) {
        core::cmp::Ordering::Greater => MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        core::cmp::Ordering::Less => MembraneNTermTopology::CytosolicInside,
        core::cmp::Ordering::Equal => MembraneNTermTopology::Indeterminate,
    };
    MembraneTopologyEvidence {
        topology,
        n_side_kr: u16::try_from(n_side_kr).unwrap_or(u16::MAX),
        opp_side_kr: u16::try_from(opp_side_kr).unwrap_or(u16::MAX),
    }
}

/// Predicts N-terminal membrane orientation via von Heijne's positive-inside rule (1986):
/// - Any detected N-terminal signal peptide places the mature N-terminus in the ER lumen /
///   periplasm (`MembraneNTermTopology::LumenalOrPeriplasmicOutside`).
/// - Otherwise, for chains with `>= 1` `TransmembraneHelix`, sums `K + R` in `15 aa` flanking
///   windows across alternating even (N-term side) vs odd (opposite side) loops, counting short
///   inter-TM loops (`<= 30 aa`) exactly once without double-counting.
#[must_use]
pub fn predict_membrane_n_term_topology(
    residues: &[Residue],
    topology_spans: &[TopologySpanDto],
    has_signal_peptide: bool,
) -> MembraneNTermTopology {
    evaluate_membrane_n_term_topology_evidence(residues, topology_spans, has_signal_peptide)
        .topology
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cassette_signal_peptide_cleavage_pos_preserves_offsets_above_255() {
        let mut seq = "G".repeat(250);
        seq.push_str("MKTIIALSYIFCLVFADDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG");
        let full: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
        let core_s0 = 250usize;
        let core_slice = &full[core_s0..];
        let localized_sp = LocalizedSignalPeptide::MisorderedBehindTag {
            tag_end: ConstructPos1::new(250).expect("pos"),
            sp_span: ConstructSpan1::from_raw_1based(251, 266).expect("span"),
        };
        let (sp_cleave, sp_span, mature_rel) =
            resolve_cassette_signal_peptide(core_slice, core_s0, localized_sp);
        assert_eq!(sp_cleave, Some(266));
        assert_eq!(sp_span, Some(ResidueSpan1Based::new(251, 266)));
        assert_eq!(mature_rel, 16);

        let crop = compute_cassette_aware_core_crop(&CassetteCropParams {
            slice: crate::types::PolypeptideSlice::full_length(&full),
            core_s0,
            core_e0: full.len(),
            localized_sp,
            sp_override: SignalPeptideOverride::Predicted,
            explicit_anchors: &[],
            tm_policy: TmCropPolicy::ExciseTmForSolubleCore,
            tm_override: TmSpanOverride::Predicted1d,
        });
        assert_eq!(crop.signal_peptide_cleavage_pos, ConstructPos1::new(266));
        assert_eq!(crop.recommended_span.map(|s| s.start_1based()), Some(267));
    }

    #[test]
    fn mark_canonical_coiled_coil_heptad_mask_matches_full_length_marcoil_intersection() {
        // Canonical GCN4-like leucine zipper embedded inside neutral flanks (both <= 1024 and > 1024 spill path)
        let zipper = "RMKQLEDKVEELLSKNYHLENEVARLKKLVGER";
        for flank_len in [40usize, 600usize] {
            let mut seq_str = "A".repeat(flank_len);
            seq_str.push_str(zipper);
            seq_str.push_str(&"A".repeat(flank_len));
            let res: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
            let crop = compute_soluble_core_crop(crate::types::PolypeptideSlice::full_length(&res));
            assert!(
                crop.topology_spans
                    .iter()
                    .any(|s| s.kind == TopologySpanKind::CoiledCoil),
                "expected canonical CoiledCoil span for flank_len={flank_len}"
            );

            let mut expected = vec![false; res.len()];
            let mut raw_full = vec![false; res.len()];
            mark_coiled_coil_heptad_core_mask(&res, &mut raw_full);
            for sp in &crop.topology_spans {
                if sp.kind == TopologySpanKind::CoiledCoil {
                    let s0 = usize::from(sp.span.start_1based().saturating_sub(1));
                    let e0 = usize::from(sp.span.end_1based()).min(res.len());
                    for (dst, &src) in expected[s0..e0].iter_mut().zip(&raw_full[s0..e0]) {
                        *dst |= src;
                    }
                }
            }
            let mut actual = vec![false; res.len()];
            crop.mark_canonical_coiled_coil_heptad_mask(&res, &mut actual);
            assert_eq!(
                actual, expected,
                "MARCOIL-64 full-length mask intersection must match exactly (flank_len={flank_len})"
            );
            assert!(
                actual.iter().any(|&b| b),
                "heptad core mask must mark at least one a/d position"
            );
        }
    }

    #[test]
    fn corroborated_3d_tm_override_uses_full_slice_frame_without_cassette_double_shift() {
        // N-term His6-TEV tag (19 aa) + 70-aa soluble domain + 21-aa TM (90..=110) + 70-aa cytosolic domain
        let mut seq_str = String::from("MGSSHHHHHHSSGENLYFQ");
        seq_str.push_str(&"AETKDGQVNLS".repeat(7)); // 77 aa
        seq_str.push_str("LLLLLLLLLLLLLLLLLLLLL"); // 21 aa at 97..=117
        seq_str.push_str(&"AETKDGQVNLS".repeat(7)); // 77 aa
        let res: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
        let tm_span = ConstructSpan1::from_raw_1based(97, 117).expect("tm span");
        let corrob = [TopologySpanDto {
            kind: TopologySpanKind::TransmembraneHelix,
            span: tm_span,
            peak_score: 3.5,
            provenance: None,
            oligomer_state: None,
            heptad_stutters: None,
        }];
        let crop = compute_soluble_core_crop_with_request(
            &SolubleCoreCropRequest::new(crate::types::PolypeptideSlice::full_length(&res))
                .with_sp_override(SignalPeptideOverride::curated_flag(false))
                .with_intent(ConstructCompartmentIntent::Membrane)
                .with_tm_override(TmSpanOverride::Corroborated3d(&corrob)),
        );
        let emitted_tms: Vec<ConstructSpan1> = crop
            .topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .map(|s| s.span)
            .collect();
        assert_eq!(
            emitted_tms,
            vec![tm_span],
            "Corroborated3d span must stay in full request.slice 1-based frame without +core_offset shift"
        );
    }

    fn make_tm_span(start: u16, end: u16, peak_score: f32) -> TopologySpanDto {
        TopologySpanDto {
            kind: TopologySpanKind::TransmembraneHelix,
            span: ConstructSpan1::from_raw_1based(start, end).expect("tm span"),
            peak_score,
            provenance: None,
            oligomer_state: None,
            heptad_stutters: None,
        }
    }

    #[test]
    fn domain_bisection_guard_protects_intact_pdom_and_sp_clamp() {
        // CYP3A4-like architecture: N-term TM1 (3..25) + intact PF00067 (38..493) spanning a
        // putative internal TM2 (218..240). Partitioning across TM2 bisects PF00067 by >= 20 aa
        // on either side -> must abstain cleanly (`crop_applied == false`).
        let mut seq_str = String::from("MA");
        seq_str.push_str("LLLLLLLLLLLLLLLLLLLLLLL");
        seq_str.push_str(&"AETKDGQVNLS".repeat(17));
        seq_str.push_str("DGQVN");
        seq_str.push_str("LLLLLLLLLLLLLLLLLLLLLLL");
        seq_str.push_str(&"AETKDGQVNLS".repeat(24));
        let res: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
        let len_u16 = u16::try_from(res.len()).expect("len fits u16");
        let tms = [make_tm_span(3, 25, 3.2), make_tm_span(218, 240, 2.1)];
        let pdom = [ProtectedCoreAnchor::pfam_pdom(38, 493, len_u16)];
        let guarded = compute_soluble_core_crop_with_request(
            &SolubleCoreCropRequest::new(crate::types::PolypeptideSlice::full_length(&res))
                .with_anchors(&pdom)
                .with_sp_override(SignalPeptideOverride::curated_flag(false))
                .with_intent(ConstructCompartmentIntent::Cytosolic)
                .with_tm_override(TmSpanOverride::Corroborated3d(&tms)),
        );
        assert!(
            !guarded.crop_applied,
            "internal TM strictly inside intact PfamPdom must abstain instead of bisecting domain: {guarded:?}"
        );
        assert_eq!(
            guarded.recommended_span,
            ConstructSpan1::from_raw_1based(1, len_u16)
        );
        assert!(
            guarded
                .rationale
                .iter()
                .any(|r| r.contains("intact globular domain")),
            "expected domain-protection abstention rationale: {:?}",
            guarded.rationale
        );

        // Whole-precursor [1..=seq_len] PfamPdom honors INV-W1B-SP-CLAMP-1 when SP 1..=24 is cleaved.
        let wp_anchors = [ProtectedCoreAnchor::pfam_pdom(1, 300, 300)];
        assert!(
            !span_bisects_intact_domain_anchor(25, 300, &wp_anchors, 300, 24),
            "SP cleavage past whole-precursor PfamPdom must satisfy INV-W1B-SP-CLAMP-1"
        );
        assert!(
            span_bisects_intact_domain_anchor(60, 300, &wp_anchors, 300, 24),
            "excising >= 20 aa past SP inside whole-precursor PfamPdom must be flagged"
        );
    }

    #[test]
    fn multidomain_tm_preserves_disjoint_soluble_domain_and_cites_actual_flanking_tm() {
        // Multi-domain TM protein (ABC_membrane Pfam 10..233 + disjoint ABC_tran NBD 245..495):
        // disjoint intact soluble domain 234..=508 MUST still be isolated, AND the rationale must
        // cite the actual flanking TM2 (211..233) instead of hardcoded TM1 (56..78).
        let mut two_dom_seq = "AETKDGQVNLS".repeat(5);
        two_dom_seq.push_str("LLLLLLLLLLLLLLLLLLLLLLL");
        two_dom_seq.push_str(&"AETKDGQVNLS".repeat(12));
        two_dom_seq.push_str("LLLLLLLLLLLLLLLLLLLLLLL");
        two_dom_seq.push_str(&"AETKDGQVNLS".repeat(25));
        let two_res: Vec<Residue> = two_dom_seq
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let two_len = u16::try_from(two_res.len()).expect("len fits u16");
        let two_tms = [make_tm_span(56, 78, 3.1), make_tm_span(211, 233, 3.0)];
        let two_anchors = [
            ProtectedCoreAnchor::pfam_pdom(10, 233, two_len),
            ProtectedCoreAnchor::pfam_pdom(245, 495, two_len),
        ];
        let isolated = compute_soluble_core_crop_with_request(
            &SolubleCoreCropRequest::new(crate::types::PolypeptideSlice::full_length(&two_res))
                .with_anchors(&two_anchors)
                .with_sp_override(SignalPeptideOverride::curated_flag(false))
                .with_intent(ConstructCompartmentIntent::Cytosolic)
                .with_tm_override(TmSpanOverride::Corroborated3d(&two_tms)),
        );
        assert!(isolated.crop_applied);
        assert_eq!(
            isolated.recommended_span,
            ConstructSpan1::from_raw_1based(234, two_len)
        );
        assert!(
            isolated
                .rationale
                .iter()
                .any(|r| r.contains("aa 211..233") && !r.contains("aa 56..78")),
            "flanking rationale must report actual excised TM2 (211..233), not hardcoded TM1 (56..78): {:?}",
            isolated.rationale
        );
    }

    #[test]
    fn all_idr_full_length_chain_abstains_in_1d_finalize() {
        let len_u16 = 120u16;
        let res = vec![Residue::G; usize::from(len_u16)];
        let slice = crate::types::PolypeptideSlice::full_length(&res);
        let idr_full = vec![TopologySpanDto {
            kind: TopologySpanKind::LowComplexityIdr,
            span: ConstructSpan1::from_raw_1based(1, len_u16).expect("full span"),
            peak_score: 1.0,
            provenance: None,
            oligomer_state: None,
            heptad_stutters: None,
        }];
        let dto = finalize_soluble_core_crop_dto(
            ResidueSpan1Based::new(30, 90),
            vec!["Hypothetical crop".to_owned()],
            slice,
            None,
            idr_full,
            len_u16,
        );
        assert!(
            !dto.crop_applied,
            "100%-IDR chain leaving zero non-IDR core must abstain (INV-CROP-ALL-IDR-ABSTAIN-1)"
        );
        assert_eq!(
            dto.recommended_span,
            ConstructSpan1::from_raw_1based(1, len_u16)
        );
        assert_eq!(dto.trimmed_n_term_residues, 0);
        assert_eq!(dto.trimmed_c_term_residues, 0);
    }

    #[test]
    fn shared_domain_bisection_predicate_honors_confirmed_3d_idr_terminal_tolerance() {
        // HLA-A (`P04439`): cytoplasmic tail Pfam domain `PF06623` `[337..=364]` with
        // single-pass TM `[309..=332]` and confirmed-3D IDR tail `[340..=363]` (1 aa shy of 364).
        // Under Membrane intent (`crop = [25..=339]`), trimming the disordered tail `[340..=365]`
        // must NOT flag `PF06623` `[337..=364]` as bisected (`INV-AUDIT-ADT-TRUST-1`).
        let spans = [
            TopologySpanDto {
                kind: TopologySpanKind::SignalPeptide,
                span: ConstructSpan1::from_raw_1based(1, 24).expect("sp"),
                peak_score: 0.99,
                provenance: None,
                oligomer_state: None,
                heptad_stutters: None,
            },
            make_tm_span(309, 332, 3.2),
            TopologySpanDto {
                kind: TopologySpanKind::LowComplexityIdr,
                span: ConstructSpan1::from_raw_1based(340, 363).expect("idr"),
                peak_score: 0.35,
                provenance: Some(crate::biophysics::DisorderSpanProvenance::Confirmed3d),
                oligomer_state: None,
                heptad_stutters: None,
            },
        ];
        let mem_crop = ConstructSpan1::from_raw_1based(25, 339).expect("crop");
        let pf06623 = ConstructSpan1::from_raw_1based(337, 364).expect("pf06623");
        assert!(
            !domain_span_bisected_by_crop_with_topology(mem_crop, pf06623, false, 24, &spans),
            "membrane crop [25..=339] must not flag PF06623 [337..=364] when confirmed-3D IDR covers [340..=363]"
        );
        // Cutting inside an intact folded domain `[120..=290]` that has NO TM/IDR overlap MUST still flag bisection.
        let bad_crop = ConstructSpan1::from_raw_1based(25, 200).expect("bad_crop");
        let ecto = ConstructSpan1::from_raw_1based(120, 290).expect("ecto");
        assert!(
            domain_span_bisected_by_crop_with_topology(bad_crop, ecto, false, 24, &spans),
            "cutting through folded ectodomain [120..=290] must still report bisection"
        );
    }
}
