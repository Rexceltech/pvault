//! Single-Authority Biological Classification (`pvault_audit::chain_eval::biology`).
//!
//! Resolves transmembrane topology class (`ChainTopologyClass`), signal-peptide authority
//! including upstream cytosolic false-positive suppression (`ResolvedSignalPeptide`, `INV-1B-5`,
//! `INV-W0-2`), and authoritative antibody Ig-V/C1 identity (`antibody_ig_v`, `INV-1B-2`) once
//! upstream in `chain_eval/` so cropping, cleavage, ortholog rescue, and pure `diagnostics/`
//! rendering share one consistent biological ground truth.

use pvault_core::biophysics::{SignalPeptideOverride, SignalPeptideProvenance};
use pvault_core::types::{ConstructPos1, ConstructSpan1};

/// Closed 1-byte niche classification of chain membrane topology (`INV-W0-6`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum ChainTopologyClass {
    #[default]
    Globular = 0,
    SinglePassTm = 1,
    MultiPassTm = 2,
    OuterMembraneBetaBarrel = 3,
}

const _: () = assert!(core::mem::size_of::<ChainTopologyClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ChainTopologyClass>>() == 1);

impl ChainTopologyClass {
    /// Returns `true` when `compartment_hints` contains an outer-membrane hint
    /// (`INV-D2-OUTER-MEMBRANE-BETA-BARREL-10`).
    #[inline]
    #[must_use]
    pub(crate) fn has_outer_membrane_hint(compartment_hints: &[String]) -> bool {
        compartment_hints.iter().any(|h| {
            h.eq_ignore_ascii_case("outer_membrane")
                || h.eq_ignore_ascii_case("cell_outer_membrane")
        })
    }

    /// Classifies chain topology once from Hessa α-helical TM count, pre-DOMAK `.pdom`
    /// outer-membrane β-barrel Pfam classification, and curated compartment hints.
    #[must_use]
    pub(crate) fn classify(
        tm_helices: u8,
        has_omp_beta_barrel_pdom: bool,
        compartment_hints: &[String],
    ) -> Self {
        if tm_helices == 0
            && (has_omp_beta_barrel_pdom || Self::has_outer_membrane_hint(compartment_hints))
        {
            Self::OuterMembraneBetaBarrel
        } else if tm_helices == 1 {
            Self::SinglePassTm
        } else if tm_helices >= 2 {
            Self::MultiPassTm
        } else {
            Self::Globular
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_outer_membrane_beta_barrel(self) -> bool {
        matches!(self, Self::OuterMembraneBetaBarrel)
    }
}

/// Single-authority signal-peptide classification resolved upstream before cropping and
/// diagnostics (`INV-1B-5`, `INV-W0-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum ResolvedSignalPeptide {
    #[default]
    None,
    /// Assessed negative signal peptide (`has_signal_peptide == false`, `provenance == Some(p)`):
    /// preserves symmetric `"curated"` or `"predicted"` provenance on `ChainViabilityDto` across
    /// all 4 surfaces (`INV-SP-VONHEIJNE86-CURATED-1`) while keeping `is_active() == false`.
    Absent(SignalPeptideProvenance),
    /// Localized signal peptide active on the expressed construct.
    Active {
        cleavage_pos: ConstructPos1,
        provenance: SignalPeptideProvenance,
    },
    /// Curated positive signal peptide (`has_signal_peptide == true`) whose cleavage site could
    /// not be localized.
    ActiveUnlocalizedCurated,
    /// Predicted N-terminal signal peptide suppressed upstream by `INV-1B-5` (native cytoplasmic
    /// N-terminus aligned to a pure-cytoplasm homolog under `Cytosolic` intent, e.g. `GPX1`).
    SuppressedCytoplasmic { raw_cleavage_pos: ConstructPos1 },
}

const _: () = assert!(core::mem::size_of::<ResolvedSignalPeptide>() <= 4);

impl ResolvedSignalPeptide {
    /// Builds [`Self`] from raw biophysical SP flags and provenance (without `INV-1B-5`
    /// suppression; used for test helpers and non-suppressed paths).
    #[must_use]
    pub(crate) const fn from_raw_flags(
        has_signal_peptide: bool,
        cleavage_pos: Option<ConstructPos1>,
        provenance: Option<SignalPeptideProvenance>,
    ) -> Self {
        match (has_signal_peptide, cleavage_pos, provenance) {
            (_, Some(pos), prov) => Self::Active {
                cleavage_pos: pos,
                provenance: match prov {
                    Some(p) => p,
                    None => SignalPeptideProvenance::Predicted,
                },
            },
            (true, None, Some(SignalPeptideProvenance::Curated)) => Self::ActiveUnlocalizedCurated,
            (false, None, Some(prov)) => Self::Absent(prov),
            _ => Self::None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_active(self) -> bool {
        matches!(self, Self::Active { .. } | Self::ActiveUnlocalizedCurated)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn cleavage_pos(self) -> Option<ConstructPos1> {
        match self {
            Self::Active { cleavage_pos, .. } => Some(cleavage_pos),
            Self::None
            | Self::Absent(_)
            | Self::ActiveUnlocalizedCurated
            | Self::SuppressedCytoplasmic { .. } => None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn provenance(self) -> Option<SignalPeptideProvenance> {
        match self {
            Self::Active { provenance, .. } | Self::Absent(provenance) => Some(provenance),
            Self::ActiveUnlocalizedCurated => Some(SignalPeptideProvenance::Curated),
            Self::None | Self::SuppressedCytoplasmic { .. } => None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_suppressed_cytoplasmic(self) -> bool {
        matches!(self, Self::SuppressedCytoplasmic { .. })
    }

    /// Returns the authoritative [`SignalPeptideOverride`] to bind across `BiophysicsSummaryDto`,
    /// cleavage options, and 3D-guarded initial crop construction (`INV-W0-2`).
    #[inline]
    #[must_use]
    pub(crate) const fn effective_sp_override(
        self,
        raw_override: SignalPeptideOverride,
    ) -> SignalPeptideOverride {
        match self {
            Self::SuppressedCytoplasmic { .. } => SignalPeptideOverride::curated_flag(false),
            Self::None | Self::Absent(_) | Self::Active { .. } | Self::ActiveUnlocalizedCurated => {
                raw_override
            }
        }
    }

    /// Projects signal-peptide state onto a cropped slice `[crop_span.start..=crop_span.end]`,
    /// preserving provenance as [`Self::Absent`] when an active SP is cropped off.
    #[must_use]
    pub(crate) const fn for_cropped_span(self, crop_span: ConstructSpan1) -> Self {
        let cs = crop_span.start_1based();
        let ce = crop_span.end_1based();
        match self {
            Self::Active {
                cleavage_pos,
                provenance,
            } => {
                if cs == 1 && cleavage_pos.get() <= ce {
                    Self::Active {
                        cleavage_pos,
                        provenance,
                    }
                } else {
                    Self::Absent(provenance)
                }
            }
            Self::ActiveUnlocalizedCurated => {
                if cs == 1 {
                    Self::ActiveUnlocalizedCurated
                } else {
                    Self::Absent(SignalPeptideProvenance::Curated)
                }
            }
            Self::Absent(prov) => Self::Absent(prov),
            Self::SuppressedCytoplasmic { raw_cleavage_pos } => {
                Self::SuppressedCytoplasmic { raw_cleavage_pos }
            }
            Self::None => Self::None,
        }
    }
}

/// Consolidated single-authority biological identity for a single construct chain.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChainBiologyClass {
    pub(crate) topology: ChainTopologyClass,
    pub(crate) signal_peptide: ResolvedSignalPeptide,
    pub(crate) antibody_ig_v: bool,
}

impl ChainBiologyClass {
    /// Derives a cropped-slice biological view without re-running biological classifiers.
    #[must_use]
    pub(crate) const fn for_cropped_slice(
        self,
        cropped_tm_helices: u8,
        crop_span: ConstructSpan1,
    ) -> Self {
        let topology = if self.topology.is_outer_membrane_beta_barrel() && cropped_tm_helices == 0 {
            ChainTopologyClass::OuterMembraneBetaBarrel
        } else if cropped_tm_helices == 1 {
            ChainTopologyClass::SinglePassTm
        } else if cropped_tm_helices >= 2 {
            ChainTopologyClass::MultiPassTm
        } else {
            ChainTopologyClass::Globular
        };
        Self {
            topology,
            signal_peptide: self.signal_peptide.for_cropped_span(crop_span),
            antibody_ig_v: self.antibody_ig_v,
        }
    }
}
