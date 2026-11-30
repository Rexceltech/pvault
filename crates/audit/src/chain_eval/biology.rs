//! Single-Authority Biological Classification (`pvault_audit::chain_eval::biology`).
//!
//! Resolves transmembrane topology class (`ChainTopologyClass`), signal-peptide authority
//! including upstream cytosolic false-positive suppression (`ResolvedSignalPeptide`, `INV-1B-5`,
//! `INV-W0-2`), and authoritative immunoglobulin biology (`IgBiologyClass`, `INV-1B-2`, `RW-3`)
//! once upstream in `chain_eval/` so cropping, cleavage, ortholog rescue, and pure `diagnostics/`
//! rendering share one consistent biological ground truth.

use pvault_core::biophysics::{
    ProteinSolEvalOutcome, SignalPeptideOverride, SignalPeptideProvenance,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, Residue};

/// Closed 2-byte bitflags encoding canonical subcellular compartment hints parsed once in Stage 1
/// (`INV-AUDIT-STAGE-SSOT-2`, `INV-AUDIT-STAGE-SSOT-6`, `INV-AUDIT-ADT-TRUST-2`), eliminating
/// downstream string scanning and `Vec<String>` cloning across Stages 1–5.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct CompartmentHintFlags(u16);

const _: () = assert!(core::mem::size_of::<CompartmentHintFlags>() == 2);

impl CompartmentHintFlags {
    pub(crate) const NONE: Self = Self(0);
    pub(crate) const CYTOPLASM: u16 = 1 << 0;
    pub(crate) const NUCLEUS: u16 = 1 << 1;
    pub(crate) const SECRETED: u16 = 1 << 2;
    pub(crate) const CELL_MEMBRANE: u16 = 1 << 3;
    pub(crate) const OUTER_MEMBRANE: u16 = 1 << 4;
    pub(crate) const MITOCHONDRIA: u16 = 1 << 5;
    pub(crate) const CHLOROPLAST: u16 = 1 << 6;
    pub(crate) const ER_GOLGI: u16 = 1 << 7;
    pub(crate) const LYSOSOME: u16 = 1 << 8;
    pub(crate) const SYNAPTIC: u16 = 1 << 9;
    pub(crate) const PERIPLASM: u16 = 1 << 10;
    pub(crate) const METAZOAN_EXPLICIT: u16 = 1 << 11;
    pub(crate) const PROKARYOTIC_EXPLICIT: u16 = 1 << 12;

    /// Parses canonical vault / `UniProt` compartment hint strings once into a 2-byte bitmask.
    #[must_use]
    pub(crate) fn from_hint_strings(hints: &[String]) -> Self {
        let mut bits = 0u16;
        for raw in hints {
            let lower = raw.trim().to_ascii_lowercase();
            let s = lower.as_str();
            if s.contains("outer_membrane")
                || s.contains("outer membrane")
                || s == "cell_outer_membrane"
            {
                bits |= Self::OUTER_MEMBRANE;
            }
            if s.contains("cytoplasm") || s.contains("cytosol") {
                bits |= Self::CYTOPLASM;
            }
            if s.contains("nucleus") || s.contains("nuclear") {
                bits |= Self::NUCLEUS;
            }
            if s.contains("periplasm") {
                bits |= Self::PERIPLASM | Self::SECRETED;
            } else if s.contains("secreted") || s.contains("extracellular") || s.contains("lumen") {
                bits |= Self::SECRETED;
            }
            if s.contains("cell_membrane")
                || s.contains("plasma_membrane")
                || s.contains("membrane")
            {
                bits |= Self::CELL_MEMBRANE;
            }
            if s.contains("mitochondr") {
                bits |= Self::MITOCHONDRIA;
            }
            if s.contains("chloroplast") || s.contains("plastid") || s.contains("thylakoid") {
                bits |= Self::CHLOROPLAST;
            }
            if s.contains("endoplasmic_reticulum")
                || s.contains("golgi")
                || s == "er"
                || s == "er_golgi"
            {
                bits |= Self::ER_GOLGI;
            }
            if s.contains("lysosom") {
                bits |= Self::LYSOSOME;
            }
            if s.contains("synap") {
                bits |= Self::SYNAPTIC;
            }
            if s.contains("metazo") {
                bits |= Self::METAZOAN_EXPLICIT;
            }
            if s.contains("bacterial") || s.contains("archaeal") || s.contains("prokaryot") {
                bits |= Self::PROKARYOTIC_EXPLICIT;
            }
        }
        Self(bits)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn contains(self, flag: u16) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_outer_membrane(self) -> bool {
        self.contains(Self::OUTER_MEMBRANE)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_chloroplast(self) -> bool {
        self.contains(Self::CHLOROPLAST)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_prokaryotic_compartment(self) -> bool {
        (self.0 & (Self::PERIPLASM | Self::OUTER_MEMBRANE | Self::PROKARYOTIC_EXPLICIT)) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_non_plastid_compartment(self) -> bool {
        const NON_PLASTID: u16 = CompartmentHintFlags::SECRETED
            | CompartmentHintFlags::ER_GOLGI
            | CompartmentHintFlags::MITOCHONDRIA
            | CompartmentHintFlags::LYSOSOME
            | CompartmentHintFlags::SYNAPTIC
            | CompartmentHintFlags::METAZOAN_EXPLICIT
            | CompartmentHintFlags::PERIPLASM
            | CompartmentHintFlags::OUTER_MEMBRANE
            | CompartmentHintFlags::PROKARYOTIC_EXPLICIT;
        (self.0 & NON_PLASTID) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_metazoan_or_mitochondrial_hint(self) -> bool {
        const MASK: u16 = CompartmentHintFlags::MITOCHONDRIA
            | CompartmentHintFlags::LYSOSOME
            | CompartmentHintFlags::SYNAPTIC
            | CompartmentHintFlags::METAZOAN_EXPLICIT;
        (self.0 & MASK) != 0
    }
}

/// Closed 1-byte native evolutionary kingdom resolved once from the matched sequence's NCBI
/// `TaxId` via `tax.pvtax` Euler-interval containment (or canonical model-organism / Swiss-Prot
/// mnemonic fallback) (`INV-AUDIT-ADT-TRUST-2`).
///
/// Explicitly distinct from `ExpressionHost` (which describes the recombinant production host,
/// never the sequence's native evolutionary origin).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum TaxonomicKingdom {
    #[default]
    Unknown = 0,
    Bacteria = 1,
    Archaea = 2,
    Metazoa = 3,
    Fungi = 4,
    Viridiplantae = 5,
    OtherEukaryota = 6,
    Virus = 7,
}

const _: () = assert!(core::mem::size_of::<TaxonomicKingdom>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TaxonomicKingdom>>() == 1);

impl TaxonomicKingdom {
    /// Resolves native evolutionary kingdom from `tax.pvtax` (when attached), with deterministic
    /// fallback on canonical model-organism `TaxIDs` and Swiss-Prot organism mnemonics.
    #[must_use]
    pub(crate) fn resolve(
        tax_id: Option<pvault_core::types::TaxId>,
        taxonomy: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
        accession_or_entry_hint: Option<&str>,
    ) -> Self {
        if let Some(tid) = tax_id {
            if let Some(pvtax) = taxonomy
                && let Some(k) = Self::from_pvtax(tid, pvtax)
            {
                return k;
            }
            if let Some(k) = Self::from_known_tax_id(tid.get()) {
                return k;
            }
        }
        if let Some(hint) = accession_or_entry_hint
            && let Some(k) = Self::from_uniprot_mnemonic(hint)
        {
            return k;
        }
        Self::Unknown
    }

    fn from_pvtax(
        tid: pvault_core::types::TaxId,
        pvtax: &pvault_storage::taxonomy::TaxPvtaxView,
    ) -> Option<Self> {
        let rank = pvtax.dfs_rank(tid)?;
        let in_clade = |clade_raw: u32| -> bool {
            pvault_core::types::TaxId::new(clade_raw)
                .and_then(|c| pvtax.euler_interval(c))
                .is_some_and(|iv| iv.contains(rank))
        };
        if in_clade(2) {
            return Some(Self::Bacteria);
        }
        if in_clade(2157) {
            return Some(Self::Archaea);
        }
        if in_clade(10239) {
            return Some(Self::Virus);
        }
        if in_clade(33208) {
            return Some(Self::Metazoa);
        }
        if in_clade(4751) {
            return Some(Self::Fungi);
        }
        if in_clade(33090) {
            return Some(Self::Viridiplantae);
        }
        if in_clade(2759) {
            return Some(Self::OtherEukaryota);
        }
        None
    }

    const fn from_known_tax_id(raw: u32) -> Option<Self> {
        match raw {
            2 | 562 | 83333 | 1423 | 1773 | 287 | 1280 | 99287 | 2336 => Some(Self::Bacteria),
            2157 | 2190 | 2287 | 243_232 => Some(Self::Archaea),
            10239 | 10665 | 2_697_049 => Some(Self::Virus),
            33208 | 9606 | 9913 | 10090 | 10116 | 9823 | 9986 | 9031 | 7227 | 6239 | 7955
            | 8355 | 6100 => Some(Self::Metazoa),
            4751 | 4932 | 559_292 | 284_812 => Some(Self::Fungi),
            33090 | 3702 | 3562 | 4577 | 39947 | 3055 | 3888 | 4097 => Some(Self::Viridiplantae),
            2759 => Some(Self::OtherEukaryota),
            _ => None,
        }
    }

    fn from_uniprot_mnemonic(hint: &str) -> Option<Self> {
        let (_, suffix) = hint.rsplit_once('_')?;
        match suffix.to_ascii_uppercase().as_str() {
            "HUMAN" | "BOVIN" | "MOUSE" | "RAT" | "PIG" | "RABIT" | "CHICK" | "DROME" | "CAEEL"
            | "DANRE" | "XENLA" | "SHEEP" | "HORSE" | "CANLF" | "FELCA" | "MACFA" => {
                Some(Self::Metazoa)
            }
            "YEAST" | "SCHPO" | "NEUCR" | "ASPNC" | "CANAL" => Some(Self::Fungi),
            "ARATH" | "SPIOL" | "PEA" | "MAIZE" | "ORYSJ" | "CHLRE" | "TOBAC" | "SOYBN"
            | "WHEAT" => Some(Self::Viridiplantae),
            "ECOLI" | "ECOLX" | "BACSU" | "MYCTU" | "PSEAE" | "SALTY" | "STAAU" | "THEMA"
            | "THETH" | "VIBCH" => Some(Self::Bacteria),
            "METJA" | "PYRFU" | "SACS2" | "HALSA" => Some(Self::Archaea),
            "BPT4" | "LAMBD" | "SARS2" | "HV1H2" => Some(Self::Virus),
            _ => None,
        }
    }

    /// Selects the mnemonic fallback hint for [`Self::resolve`], gating `matched_accession` on
    /// high-confidence homology (`exact_member_anchor` or `pct_id_to_query >= 50%`) so remote
    /// cross-kingdom centroids (`*_ECOLI`) cannot coerce eukaryotic constructs to `Bacteria`
    /// (`INV-AUDIT-ADT-TRUST-2`).
    #[inline]
    #[must_use]
    pub(crate) fn select_accession_hint<'a>(
        has_trusted_homology: bool,
        matched_accession: Option<&'a str>,
        chain_header: &'a str,
    ) -> Option<&'a str> {
        has_trusted_homology
            .then_some(matched_accession)
            .flatten()
            .or(Some(chain_header))
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_prokaryotic(self) -> bool {
        matches!(self, Self::Bacteria | Self::Archaea)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn forbids_chloroplast(self) -> bool {
        matches!(
            self,
            Self::Metazoa | Self::Fungi | Self::Bacteria | Self::Archaea | Self::Virus
        )
    }
}

/// Closed Stage-1 sequence complexity classification (`INV-AUDIT-STAGE-SSOT-2`,
/// `INV-AUDIT-STAGE-SSOT-4`), replacing downstream `LowComplexityEntropyEvidence::resolve`.
///
/// Stores exact Wootton–Federhen (1993) 20-AA Shannon entropy in milli-bits (`< 500` = `< 0.50 bits`)
/// or `None` when classified via the provable Cys-homopolymer grouping bound (`H_max <= 0.4988 < 0.50`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum SequenceComplexityClass {
    #[default]
    Normal,
    LowComplexity {
        /// Exact Wootton–Federhen Shannon entropy in milli-bits (`None` = proven Cys-homopolymer bound).
        shannon_entropy_milli_bits: Option<u16>,
    },
}

const _: () = assert!(core::mem::size_of::<SequenceComplexityClass>() <= 6);

impl SequenceComplexityClass {
    /// Resolves Stage-1 complexity once from `Protein-Sol` outcome, exact mature Shannon entropy,
    /// and sequence length / cysteine count.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped entropy in [0.0, 0.50) * 1000 fits strictly in 0..=499 (u16)"
    )]
    pub(crate) fn classify(
        seq_len: usize,
        cys_count: u16,
        protein_sol_outcome: Option<ProteinSolEvalOutcome>,
        shannon_entropy_bits: Option<f32>,
    ) -> Self {
        let to_milli = |h: f32| -> u16 { (h.clamp(0.0, 0.50) * 1000.0).round() as u16 };
        if let Some(ProteinSolEvalOutcome::SkippedLowComplexity {
            shannon_entropy_bits: h,
        }) = protein_sol_outcome
        {
            return Self::LowComplexity {
                shannon_entropy_milli_bits: h.is_finite().then(|| to_milli(h)),
            };
        }
        if let Some(h) = shannon_entropy_bits.filter(|&h| h.is_finite() && h < 0.50) {
            return Self::LowComplexity {
                shannon_entropy_milli_bits: Some(to_milli(h)),
            };
        }
        let cys = usize::from(cys_count);
        if seq_len >= 10
            && (cys.saturating_mul(20) >= seq_len.saturating_mul(19)
                || seq_len.saturating_sub(cys) <= 1)
        {
            Self::LowComplexity {
                shannon_entropy_milli_bits: None,
            }
        } else {
            Self::Normal
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_normal(self) -> bool {
        matches!(self, Self::Normal)
    }
}

/// Stage-1 tract-level homopolymer / aggregation hazards (`Copy`, `INV-AUDIT-STAGE-SSOT-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct TractHazards {
    /// Full-length expressed 1-based span of the longest contiguous poly-glutamine tract (`>= 36 aa`).
    pub(crate) poly_gln_span: Option<ConstructSpan1>,
    /// Full-length expressed 1-based span of an extreme contiguous aromatic homopolymer / `[FWY]` tract.
    pub(crate) aromatic_run_span: Option<ConstructSpan1>,
}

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
    pub(crate) compartment_flags: CompartmentHintFlags,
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
    /// Classifies chain topology once from cargo-frame Hessa α-helical TM count, coiled-coil
    /// count, cargo sequence, pre-DOMAK `.pdom` outer-membrane β-barrel Pfam classification, and
    /// Stage-1 [`CompartmentHintFlags`] (`INV-D2-OUTER-MEMBRANE-BETA-BARREL-10`,
    /// `INV-OMP-LIPOPROTEIN-EXCLUSION-3`, `INV-AUDIT-STAGE-SSOT-2`).
    #[must_use]
    pub(crate) fn classify(input: &ChainTopologyClassifyInput<'_>) -> Self {
        let is_short_om_lipoprotein = !input.has_omp_beta_barrel_pdom
            && !input.residues.is_empty()
            && input.residues.len() < SHORT_OM_LIPOPROTEIN_MAX_LEN
            && (input.coiled_coils > 0 || has_sp2_lipobox_in_n_term_window(input.residues));
        if input.tm_helices == 0
            && (input.has_omp_beta_barrel_pdom
                || (!is_short_om_lipoprotein && input.compartment_flags.has_outer_membrane()))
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

    #[inline]
    #[must_use]
    pub(crate) const fn is_multi_pass_tm(self) -> bool {
        matches!(self, Self::MultiPassTm)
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
    pub(crate) complexity: SequenceComplexityClass,
    pub(crate) compartment_flags: CompartmentHintFlags,
}

impl ChainBiologyClass {
    /// Derives a cropped-slice biological view without re-running biological classifiers.
    #[must_use]
    pub(crate) const fn for_cropped_slice(
        self,
        cropped_tm_helices: u8,
        crop_span: ConstructSpan1,
        cropped_complexity: SequenceComplexityClass,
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
            complexity: cropped_complexity,
            compartment_flags: self.compartment_flags,
        }
    }
}
