//! Coordinate-frame projection mode for 1-based residue positions emitted inside
//! [`super::SpatialConservationSummaryDto`] (`INV-GEOM-COORD-PROJECTION-1`,
//! `INV-HSE-REF-SEGMENT-EXCLUSION-1`).

use core::num::NonZeroU16;
use pvault_core::types::{
    ModelAtomPos1, PolymerGapRun, Pos1, RawRefSeqSegment, RefSegmentTarget,
    canonical_pos_1based_for_atom_with_segments, resolve_target_ref_accession,
};

/// Coordinate-frame projection mode for 1-based residue positions emitted inside
/// [`super::SpatialConservationSummaryDto`] (`INV-GEOM-COORD-PROJECTION-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum HseCoordinateMode<'a> {
    /// Dense `1..=atoms.len()` `ModelAtomPos1` (`atom_idx0 + 1`), used by `evaluate_construct`
    /// so downstream construct-to-atom projections never double-step internal polymer gaps.
    #[default]
    DenseModelAtom1Based,
    /// Canonical polymer-rebased 1-based coordinate `origin_0based + polymer_offset_0based(gap_runs, atom_idx0) + 1`,
    /// used by `Geometry3dReportDto` so all 6 spatial conservation residue lists align with `canonical_span`.
    PolymerRebased { origin_0based: u16 },
    /// Segment-aware canonical projection for chimeric `PV3DREF1` chains (`INV-HSE-REF-SEGMENT-EXCLUSION-1`).
    /// Foreign fusion atoms return `None` from [`Self::atom_to_pos1_opt`] and are excluded prior to
    /// all cysteine, holo-metal, hotspot, SAP-8Å, mean, and Moran's $I$ aggregations while keeping
    /// their Cartesian coordinates for physical steric occlusion.
    RefSegmentRebased {
        ref_segments: &'a [RawRefSeqSegment],
        target: RefSegmentTarget<'a>,
    },
}

impl HseCoordinateMode<'_> {
    /// Returns `true` iff `atom_idx0` belongs to the active target coordinate frame (`INV-HSE-REF-SEGMENT-EXCLUSION-1`).
    #[inline]
    #[must_use]
    pub fn includes_atom(self, modeled_len: usize, atom_idx0: usize) -> bool {
        if atom_idx0 >= modeled_len {
            return false;
        }
        match self {
            Self::DenseModelAtom1Based | Self::PolymerRebased { .. } => true,
            Self::RefSegmentRebased {
                ref_segments,
                target,
            } => {
                if ref_segments.is_empty() {
                    return true;
                }
                let Some(key) = resolve_target_ref_accession(ref_segments, target) else {
                    return false;
                };
                ref_segments.iter().any(|seg| {
                    seg.ref_accession == key
                        && usize::from(seg.chain_atom_end) <= modeled_len
                        && atom_idx0 >= usize::from(seg.chain_atom_start)
                        && atom_idx0 < usize::from(seg.chain_atom_end)
                })
            }
        }
    }

    /// Fallibly maps `atom_idx0` (`0..modeled_len`) into its active 1-based [`ModelAtomPos1`],
    /// returning `None` strictly for out-of-bounds indices or foreign fusion atoms under
    /// [`Self::RefSegmentRebased`].
    #[inline]
    #[must_use]
    pub fn atom_to_pos1_opt(
        self,
        canon_gap_runs: &[PolymerGapRun],
        modeled_len: usize,
        atom_idx0: usize,
    ) -> Option<ModelAtomPos1> {
        if atom_idx0 >= modeled_len {
            return None;
        }
        match self {
            Self::DenseModelAtom1Based => {
                let raw = super::saturating_1based_u16(atom_idx0);
                Some(Pos1::from_nonzero(
                    NonZeroU16::new(raw).unwrap_or(NonZeroU16::MIN),
                ))
            }
            Self::PolymerRebased { origin_0based } => {
                let poly_off =
                    pvault_core::types::polymer_offset_0based_slice(canon_gap_runs, atom_idx0);
                let poly_u16 = u16::try_from(poly_off).unwrap_or(u16::MAX);
                let raw = origin_0based.saturating_add(poly_u16).saturating_add(1);
                Some(Pos1::from_nonzero(
                    NonZeroU16::new(raw).unwrap_or(NonZeroU16::MIN),
                ))
            }
            Self::RefSegmentRebased {
                ref_segments,
                target,
            } => canonical_pos_1based_for_atom_with_segments(
                0,
                modeled_len,
                canon_gap_runs,
                ref_segments,
                target,
                atom_idx0,
            )
            .and_then(|p| u16::try_from(p).ok())
            .and_then(NonZeroU16::new)
            .map(Pos1::from_nonzero),
        }
    }

    /// Maps a `0-based` `ModelAtomIdx0` (`0..atoms.len()`) into the active 1-based output frame (`>= 1`).
    #[inline]
    #[must_use]
    pub fn atom_to_pos_1based(self, canon_gap_runs: &[PolymerGapRun], atom_idx0: usize) -> u16 {
        match self {
            Self::DenseModelAtom1Based => super::saturating_1based_u16(atom_idx0),
            Self::PolymerRebased { origin_0based } => {
                let poly_off =
                    pvault_core::types::polymer_offset_0based_slice(canon_gap_runs, atom_idx0);
                let poly_u16 = u16::try_from(poly_off).unwrap_or(u16::MAX);
                origin_0based.saturating_add(poly_u16).saturating_add(1)
            }
            Self::RefSegmentRebased {
                ref_segments,
                target,
            } => canonical_pos_1based_for_atom_with_segments(
                0,
                usize::from(u16::MAX),
                canon_gap_runs,
                ref_segments,
                target,
                atom_idx0,
            )
            .and_then(|p| u16::try_from(p).ok())
            .unwrap_or_else(|| super::saturating_1based_u16(atom_idx0)),
        }
    }

    /// Maps `atom_idx0` into a validated non-zero [`ModelAtomPos1`] witness (`>= 1`).
    #[inline]
    #[must_use]
    pub fn atom_to_pos1(self, canon_gap_runs: &[PolymerGapRun], atom_idx0: usize) -> ModelAtomPos1 {
        let raw = self.atom_to_pos_1based(canon_gap_runs, atom_idx0);
        Pos1::from_nonzero(NonZeroU16::new(raw).unwrap_or(NonZeroU16::MIN))
    }
}
