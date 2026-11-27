//! Single-Authority Biological Classification (`pvault_audit::chain_eval::biology`).
//!
//! Resolves transmembrane topology class (`ChainTopologyClass`), signal-peptide authority
//! including upstream cytosolic false-positive suppression (`ResolvedSignalPeptide`, `INV-1B-5`,
//! `INV-W0-2`), and authoritative immunoglobulin biology (`IgBiologyClass`, `INV-1B-2`, `RW-3`)
//! once upstream in `chain_eval/` so cropping, cleavage, ortholog rescue, and pure `diagnostics/`
//! rendering share one consistent biological ground truth.

use pvault_core::biophysics::{SignalPeptideOverride, SignalPeptideProvenance};
use pvault_core::types::{ConstructPos1, ConstructSpan1, Residue};

/// Maximum cargo residue length (`< 120 aa`) below which an outer-membrane compartment hint
/// lacking an explicit β-barrel Pfam domain (`PF01389`/`CL0193`) is guarded against short
/// α-helical coiled-coil or Signal Peptidase II lipobox outer-membrane lipoproteins (e.g.
/// Braun's lipoprotein `Lpp`, `P69776`, 78 aa; Juncker et al. 2003; Wimley 2003: minimum
/// 8-stranded outer-membrane β-barrel exceeds `140 aa`, `0/221` `DeepTMHMM` OMPs `< 120 aa`).
const SHORT_OM_LIPOPROTEIN_MAX_LEN: usize = 120;

/// 0-based inclusive start (`11` = 1-based aa `12`) and exclusive end (`35` = 1-based aa `35`)
/// of the N-terminal Signal Peptidase II (`LspA`) lipobox scan window (`INV-OMP-LIPOPROTEIN-EXCLUSION-3`).
const SP2_LIPOBOX_WIN_START0: usize = 11;
const SP2_LIPOBOX_WIN_END0_EXCL: usize = 35;

/// Cohesive cargo-frame input descriptor for [`ChainTopologyClass::classify`]
/// (`INV-OMP-LIPOPROTEIN-EXCLUSION-3`, `INV-W2A-THREE-PHASE-BIFURCATION-2`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct ChainTopologyClassifyInput<'a> {
    pub(crate) tm_helices: u8,
    pub(crate) coiled_coils: u8,
    pub(crate) residues: &'a [Residue],
    pub(crate) has_omp_beta_barrel_pdom: bool,
    pub(crate) compartment_hints: &'a [String],
}

/// Returns `true` iff `residues` contains a canonical bacterial Signal Peptidase II (`LspA`)
/// lipobox (`[LVI][ASTVI][GAS]C`; Juncker et al. 2003, *Protein Sci.* 12:1652–1662; PROSITE
/// `PS51257`) completely within 1-based positions `12..=35` (e.g., `Lpp` `P69776` `LAGC` at
/// `18..=21`).
#[must_use]
pub(crate) fn has_sp2_lipobox_in_n_term_window(residues: &[Residue]) -> bool {
    let hi = residues.len().min(SP2_LIPOBOX_WIN_END0_EXCL);
    residues.get(SP2_LIPOBOX_WIN_START0..hi).is_some_and(|win| {
        win.windows(4).any(|w| {
            matches!(w[0], Residue::L | Residue::V | Residue::I)
                && matches!(
                    w[1],
                    Residue::A | Residue::S | Residue::T | Residue::V | Residue::I
                )
                && matches!(w[2], Residue::G | Residue::A | Residue::S)
                && w[3] == Residue::C
        })
    })
}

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

    /// Classifies chain topology once from cargo-frame Hessa α-helical TM count, coiled-coil
    /// count, cargo sequence, pre-DOMAK `.pdom` outer-membrane β-barrel Pfam classification, and
    /// curated compartment hints (`INV-D2-OUTER-MEMBRANE-BETA-BARREL-10`,
    /// `INV-OMP-LIPOPROTEIN-EXCLUSION-3`).
    #[must_use]
    pub(crate) fn classify(input: &ChainTopologyClassifyInput<'_>) -> Self {
        let is_short_om_lipoprotein = !input.has_omp_beta_barrel_pdom
            && !input.residues.is_empty()
            && input.residues.len() < SHORT_OM_LIPOPROTEIN_MAX_LEN
            && (input.coiled_coils > 0 || has_sp2_lipobox_in_n_term_window(input.residues));
        if input.tm_helices == 0
            && (input.has_omp_beta_barrel_pdom
                || (!is_short_om_lipoprotein
                    && Self::has_outer_membrane_hint(input.compartment_hints)))
        {
            Self::OuterMembraneBetaBarrel
        } else if input.tm_helices == 1 {
            Self::SinglePassTm
        } else if input.tm_helices >= 2 {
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

/// Minimum cropped residue length (`350 aa`) required to retain [`IgBiologyClass::FullIgHeavy`]
/// stoichiometry semantics after terminal cropping (preserving SP-trimmed full `IgG` heavy chains
/// while downgrading Fc/Fab-excised single-domain slices to [`IgBiologyClass::OtherIgDomain`]).
const MIN_FULL_IG_HEAVY_CROPPED_LEN: u16 = 350;

/// Closed 1-byte immunoglobulin and engineered-antibody biology classification (`INV-1B-2`,
/// `RW-3`, `size_of::<Option<IgBiologyClass>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum IgBiologyClass {
    /// Non-immunoglobulin polypeptide chain (zero authoritative Ig-domain evidence).
    #[default]
    None = 0,
    /// Single-domain camelid/heavy-chain nanobody (VHH).
    Vhh = 1,
    /// Single-V heavy-chain Fab fragment (`VH + CH1`).
    FabHeavy = 2,
    /// Single-V kappa/lambda light-chain subunit (`VL + CL`).
    FabLight = 3,
    /// Full-length immunoglobulin heavy chain (`VH + CH1 + hinge + CH2 + CH3` Fc).
    FullIgHeavy = 4,
    /// Single-chain variable fragment (`VH-linker-VL` / `VL-linker-VH`).
    ScFv = 5,
    /// Any other authoritative Ig-superfamily / Ig-domain chain (standalone VH/VL, Fc-only,
    /// tandem VHH, chimeric VHH-enzyme fusions, Ig-domain RTKs, Ig-CAMs, MHC/CD domains).
    OtherIgDomain = 6,
}

const _: () = assert!(core::mem::size_of::<IgBiologyClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<IgBiologyClass>>() == 1);

impl IgBiologyClass {
    /// Returns `true` for any authoritative immunoglobulin / Ig-V/C1 chain (preserving existing
    /// PROSS somatic-hypermutation abstention, SAP-8Å ortholog gating, and backup ortholog veto).
    #[inline]
    #[must_use]
    pub(crate) const fn is_antibody_ig_v(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns `true` iff this chain is classified as a single-domain camelid VHH / nanobody.
    #[inline]
    #[must_use]
    pub(crate) const fn is_vhh(self) -> bool {
        matches!(self, Self::Vhh)
    }

    /// Returns `true` iff this chain is classified as a full-length immunoglobulin heavy chain
    /// (`VH + CH1 + hinge + Fc`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_full_ig_heavy(self) -> bool {
        matches!(self, Self::FullIgHeavy)
    }

    /// Returns `true` strictly for canonical non-enzymatic antibody formats (`Vhh`, `FabHeavy`,
    /// `FabLight`, `FullIgHeavy`, `ScFv`), excluding generic [`Self::OtherIgDomain`] chains such
    /// as Ig-domain RTKs (`FGFR1`/`VEGFR2`/`KIT`), `MLCK`/`Titin`, or VHH-enzyme chimeras.
    #[inline]
    #[must_use]
    pub(crate) const fn is_canonical_antibody_format(self) -> bool {
        self.is_vhh()
            || self.is_full_ig_heavy()
            || matches!(self, Self::FabHeavy | Self::FabLight | Self::ScFv)
    }
}

/// Closed 1-byte per-chain copy stoichiometry within the submitted construct complex (`RW-3`,
/// `size_of::<Option<ChainCopyStoichiometry>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum ChainCopyStoichiometry {
    /// Chain equivalence class has 1 expressed copy (e.g. monomer `H1` or `H1L1` heterodimer).
    #[default]
    SingleCopy = 0,
    /// Chain equivalence class has `>= 2` expressed copies (e.g. `H2L2` `IgG` tetramer or homodimer).
    MultiCopy = 1,
}

const _: () = assert!(core::mem::size_of::<ChainCopyStoichiometry>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ChainCopyStoichiometry>>() == 1);

impl ChainCopyStoichiometry {
    #[inline]
    #[must_use]
    pub(crate) const fn from_is_multi_copy(is_multi_copy: bool) -> Self {
        if is_multi_copy {
            Self::MultiCopy
        } else {
            Self::SingleCopy
        }
    }
}

/// Consolidated single-authority biological identity for a single construct chain.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChainBiologyClass {
    pub(crate) topology: ChainTopologyClass,
    pub(crate) signal_peptide: ResolvedSignalPeptide,
    pub(crate) ig_class: IgBiologyClass,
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
        let ig_class = if matches!(self.ig_class, IgBiologyClass::FullIgHeavy)
            && crop_span.len_u16() < MIN_FULL_IG_HEAVY_CROPPED_LEN
        {
            IgBiologyClass::OtherIgDomain
        } else {
            self.ig_class
        };
        Self {
            topology,
            signal_peptide: self.signal_peptide.for_cropped_span(crop_span),
            ig_class,
        }
    }
}
