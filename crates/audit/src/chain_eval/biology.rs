//! Single-Authority Biological Classification (`pvault_audit::chain_eval::biology`).
//!
//! Resolves transmembrane topology class (`ChainTopologyClass`), de novo 1D/3D-clamped
//! signal-peptide authority (`ResolvedSignalPeptide`, `INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`),
//! and authoritative immunoglobulin biology (`IgBiologyClass`, `INV-1B-2`, `RW-3`)
//! once upstream in `chain_eval/` so cropping, cleavage, ortholog rescue, and pure `diagnostics/`
//! rendering share one consistent biological ground truth.

use pvault_core::biophysics::ProteinSolEvalOutcome;
use pvault_core::types::{ConstructPos1, ConstructSpan1, Residue};

/// Closed 4-byte bitflags encoding canonical subcellular compartment hints parsed once in Stage 1
/// (`INV-AUDIT-STAGE-SSOT-2`, `INV-AUDIT-STAGE-SSOT-6`, `INV-AUDIT-ADT-TRUST-2`), eliminating
/// downstream string scanning and `Vec<String>` cloning across Stages 1–5.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct CompartmentHintFlags(u32);

const _: () = assert!(core::mem::size_of::<CompartmentHintFlags>() == 4);

impl CompartmentHintFlags {
    pub(crate) const NONE: Self = Self(0);
    pub(crate) const NON_EMPTY: u32 = 1 << 0;
    pub(crate) const CYTOPLASM: u32 = 1 << 1;
    pub(crate) const INTRACELLULAR_EXPLICIT: u32 = 1 << 2;
    pub(crate) const NUCLEUS: u32 = 1 << 3;
    pub(crate) const NUCLEAR_ADJECTIVE: u32 = 1 << 4;
    pub(crate) const MITOCHONDRIA: u32 = 1 << 5;
    pub(crate) const CHLOROPLAST: u32 = 1 << 6;
    pub(crate) const PLASTID_THYLAKOID: u32 = 1 << 7;
    pub(crate) const PEROXISOME: u32 = 1 << 8;
    pub(crate) const SECRETED: u32 = 1 << 9;
    pub(crate) const PERIPLASM: u32 = 1 << 10;
    pub(crate) const LUMEN: u32 = 1 << 11;
    pub(crate) const PLASMA_MEMBRANE: u32 = 1 << 12;
    pub(crate) const OTHER_MEMBRANE: u32 = 1 << 13;
    pub(crate) const OUTER_MEMBRANE: u32 = 1 << 14;
    pub(crate) const ER_GOLGI: u32 = 1 << 15;
    pub(crate) const ER_SHORT_TOKEN: u32 = 1 << 16;
    pub(crate) const LYSOSOME: u32 = 1 << 17;
    pub(crate) const SECRETORY_VESICLE_LUMEN: u32 = 1 << 18;
    pub(crate) const SYNAPTIC: u32 = 1 << 19;
    pub(crate) const METAZOAN_EXPLICIT: u32 = 1 << 20;
    pub(crate) const PROKARYOTIC_EXPLICIT: u32 = 1 << 21;

    /// Parses canonical vault / `UniProt` compartment hint strings once into a 4-byte bitmask.
    #[must_use]
    pub(crate) fn from_hint_strings(hints: &[String]) -> Self {
        if hints.is_empty() {
            return Self::NONE;
        }
        let mut bits = Self::NON_EMPTY;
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
            if s.contains("intracellular") {
                bits |= Self::INTRACELLULAR_EXPLICIT;
            }
            if s.contains("nucleus") {
                bits |= Self::NUCLEUS;
            }
            if s.contains("nuclear") {
                bits |= Self::NUCLEAR_ADJECTIVE;
            }
            if s.contains("periplasm") {
                bits |= Self::PERIPLASM;
            }
            if s.contains("secreted") || s.contains("extracellular") {
                bits |= Self::SECRETED;
            }
            if s.contains("lumen") {
                bits |= Self::LUMEN;
            }
            if s.contains("cell_membrane")
                || s.contains("cell membrane")
                || s.contains("plasma_membrane")
                || s.contains("plasma membrane")
            {
                bits |= Self::PLASMA_MEMBRANE;
            } else if s.contains("membrane") {
                bits |= Self::OTHER_MEMBRANE;
            }
            if s.contains("mitochondr") {
                bits |= Self::MITOCHONDRIA;
            }
            if s.contains("chloroplast") {
                bits |= Self::CHLOROPLAST;
            }
            if s.contains("plastid") || s.contains("thylakoid") {
                bits |= Self::PLASTID_THYLAKOID;
            }
            if s.contains("peroxisom") {
                bits |= Self::PEROXISOME;
            }
            if s.contains("endoplasmic") || s.contains("golgi") {
                bits |= Self::ER_GOLGI;
            } else if s == "er" || s == "er_golgi" {
                bits |= Self::ER_SHORT_TOKEN;
            }
            if s.contains("lysosom") {
                bits |= Self::LYSOSOME;
            }
            if s.contains("vacuole") || s.contains("endosome") || s.contains("exosome") {
                bits |= Self::SECRETORY_VESICLE_LUMEN;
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
    pub(crate) const fn is_non_empty(self) -> bool {
        self.contains(Self::NON_EMPTY)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn contains(self, flag: u32) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn with_outer_membrane(self) -> Self {
        Self(self.0 | Self::NON_EMPTY | Self::OUTER_MEMBRANE | Self::OTHER_MEMBRANE)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_outer_membrane(self) -> bool {
        self.contains(Self::OUTER_MEMBRANE)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_oxidizing_or_secretory_hint(self) -> bool {
        (self.0
            & (Self::SECRETED
                | Self::PERIPLASM
                | Self::LUMEN
                | Self::ER_GOLGI
                | Self::ER_SHORT_TOKEN
                | Self::LYSOSOME
                | Self::OUTER_MEMBRANE))
            != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_prokaryotic_compartment(self) -> bool {
        (self.0 & (Self::PERIPLASM | Self::OUTER_MEMBRANE | Self::PROKARYOTIC_EXPLICIT)) != 0
    }

    /// Returns `true` iff curated compartment hints indicate strictly cytosolic/nuclear
    /// localization with zero organelle or secretory hints (guarding natural disordered
    /// N-termini on cytosolic/nuclear proteins against false organelle presequence warnings).
    #[inline]
    #[must_use]
    pub(crate) const fn is_pure_cytosolic_or_nuclear(self) -> bool {
        let cyto_nuc = Self::CYTOPLASM | Self::NUCLEUS | Self::NUCLEAR_ADJECTIVE;
        let organelle_or_sec = Self::MITOCHONDRIA
            | Self::CHLOROPLAST
            | Self::PLASTID_THYLAKOID
            | Self::SECRETED
            | Self::PERIPLASM
            | Self::LUMEN
            | Self::ER_GOLGI
            | Self::ER_SHORT_TOKEN
            | Self::LYSOSOME;
        (self.0 & cyto_nuc) != 0 && (self.0 & organelle_or_sec) == 0
    }

    /// Returns `true` iff curated compartment hints explicitly cite mitochondria or chloroplast.
    #[inline]
    #[must_use]
    pub(crate) const fn has_explicit_organelle_hint(self) -> bool {
        (self.0 & (Self::MITOCHONDRIA | Self::CHLOROPLAST | Self::PLASTID_THYLAKOID)) != 0
    }

    /// Returns `true` iff curated compartment hints describe a peripheral inner-leaflet cytosolic
    /// protein (explicit plasma/cell membrane + intracellular/organelle localization, zero
    /// secretory/organelle-lumen/other-membrane hints, zero SP/TM topology, and `< 2` oxidizing 3D
    /// disulfides; `INV-PR3-RW7-PERIPHERAL-MEMBRANE-5`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_peripheral_inner_leaflet_cytosolic(
        self,
        has_sp_or_mem_topology: bool,
        oxidizing_3d_disulfides: Option<u16>,
    ) -> bool {
        if has_sp_or_mem_topology {
            return false;
        }
        if let Some(d) = oxidizing_3d_disulfides
            && d >= 2
        {
            return false;
        }
        let disqualifying = Self::SECRETED
            | Self::PERIPLASM
            | Self::OUTER_MEMBRANE
            | Self::ER_GOLGI
            | Self::LYSOSOME
            | Self::SECRETORY_VESICLE_LUMEN
            | Self::OTHER_MEMBRANE;
        let intracellular = Self::CYTOPLASM
            | Self::INTRACELLULAR_EXPLICIT
            | Self::NUCLEUS
            | Self::MITOCHONDRIA
            | Self::CHLOROPLAST
            | Self::PEROXISOME;
        (self.0 & disqualifying) == 0
            && (self.0 & Self::PLASMA_MEMBRANE) != 0
            && (self.0 & intracellular) != 0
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

    /// Returns `true` strictly for authoritative eukaryotic clades (NCBI `TaxId 2759`:
    /// `Metazoa`, `Fungi`, `Viridiplantae`, `OtherEukaryota`), excluding `Unknown`, `Bacteria`,
    /// `Archaea`, and `Virus` (`INV-AUDIT-KI02-CROSS-KINGDOM-HOST-1`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_eukaryotic(self) -> bool {
        matches!(
            self,
            Self::Metazoa | Self::Fungi | Self::Viridiplantae | Self::OtherEukaryota
        )
    }

    /// Concise lowercase evolutionary clade label for cross-kingdom host diagnostics.
    #[inline]
    #[must_use]
    pub(crate) const fn display_label(self) -> &'static str {
        match self {
            Self::Unknown => "unknown-origin",
            Self::Bacteria => "bacterial",
            Self::Archaea => "archaeal",
            Self::Metazoa => "metazoan (eukaryotic)",
            Self::Fungi => "fungal (eukaryotic)",
            Self::Viridiplantae => "plant (eukaryotic)",
            Self::OtherEukaryota => "eukaryotic",
            Self::Virus => "viral",
        }
    }

    /// Resolves a single `TaxId` strictly through an attached `tax.pvtax` side-table after
    /// excluding NCBI synthetic/vector/unidentified taxa (`INV-AUDIT-KI02-CROSS-KINGDOM-HOST-1`,
    /// `INV-SCI-EXTERNAL-ORACLE-1(c)`).
    ///
    /// Never falls back to static model-organism ID tables, Swiss-Prot mnemonics, or untrusted
    /// FASTA headers; returns `None` when `tax_id` is synthetic/unclassified in `pvtax`.
    #[must_use]
    pub(crate) fn from_pvtax_authoritative(
        tid: pvault_core::types::TaxId,
        pvtax: &pvault_storage::taxonomy::TaxPvtaxView,
    ) -> Option<Self> {
        if pvault_query::colabfold::is_synthetic_or_vector_tax_id(Some(pvtax), tid) {
            return None;
        }
        Self::from_pvtax(tid, pvtax)
    }

    /// Resolves cluster-level superkingdom consensus strictly through `tax.pvtax` over at most
    /// `64` evenly strided cluster members using a stack-allocated `[u32; 8]` histogram (zero heap
    /// allocation, `INV-AUDIT-KI02-CROSS-KINGDOM-HOST-1`).
    ///
    /// Requires `>= 80%` superkingdom majority among non-synthetic classified members (`>= 3`
    /// classified members, or `100%` unanimous eukaryotic consensus on tiny clusters `<= 4` members
    /// with zero non-eukaryotic conflict); abstains (`Self::Unknown`) on mixed or empty clusters.
    #[must_use]
    pub(crate) fn from_pvtax_cluster_consensus(
        meta: &pvault_storage::metadata::MetadataIndex,
        pvtax: &pvault_storage::taxonomy::TaxPvtaxView,
        cluster_range: core::ops::Range<u32>,
    ) -> Self {
        const MAX_CONSENSUS_SAMPLES: usize = 64;

        let total_len = cluster_range.len();
        if total_len == 0 {
            return Self::Unknown;
        }
        let step = total_len.div_ceil(MAX_CONSENSUS_SAMPLES).max(1);
        let mut counts = [0u32; 8];
        let mut classified: u32 = 0;

        let mut offset = 0usize;
        while offset < total_len {
            let Ok(off_u32) = u32::try_from(offset) else {
                break;
            };
            let raw_sid = cluster_range.start.saturating_add(off_u32);
            if let Some(sid) = pvault_core::types::SeqId::new(raw_sid)
                && let Some(tid) = meta
                    .species_tax_id_for_seq(sid)
                    .or_else(|| meta.seq_tax_id(sid))
                && let Some(k) = Self::from_pvtax_authoritative(tid, pvtax)
            {
                counts[usize::from(k as u8)] += 1;
                classified += 1;
            }
            offset = offset.saturating_add(step);
        }

        if classified == 0 {
            return Self::Unknown;
        }

        let euk_count = counts[Self::Metazoa as usize]
            + counts[Self::Fungi as usize]
            + counts[Self::Viridiplantae as usize]
            + counts[Self::OtherEukaryota as usize];
        let bact_count = counts[Self::Bacteria as usize];
        let arch_count = counts[Self::Archaea as usize];
        let virus_count = counts[Self::Virus as usize];

        let small_unanimous = total_len <= 4 && classified >= 1;
        let meets_majority = |c: u32| -> bool {
            (classified >= 3 && u64::from(c) * 100 >= u64::from(classified) * 80)
                || (small_unanimous && c == classified)
        };

        if meets_majority(euk_count) {
            // Deterministic modal eukaryotic sub-kingdom (ties break by variant order:
            // Metazoa -> Fungi -> Viridiplantae -> OtherEukaryota).
            let mut best = Self::OtherEukaryota;
            let mut best_cnt = 0u32;
            for cand in [
                Self::Metazoa,
                Self::Fungi,
                Self::Viridiplantae,
                Self::OtherEukaryota,
            ] {
                let c = counts[usize::from(cand as u8)];
                if c > best_cnt {
                    best_cnt = c;
                    best = cand;
                }
            }
            return best;
        }
        if meets_majority(bact_count) {
            return Self::Bacteria;
        }
        if meets_majority(arch_count) {
            return Self::Archaea;
        }
        if meets_majority(virus_count) {
            return Self::Virus;
        }
        Self::Unknown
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

impl TractHazards {
    /// Returns `true` iff the chain's mature `A280` molar absorptivity exceeds `1200 M^-1 cm^-1 / aa`
    /// (extreme Trp/Tyr-enriched aromatic composition).
    #[inline]
    #[must_use]
    fn is_high_aromatic_molar_absorptivity(chain: &crate::dto::ChainViabilityDto) -> bool {
        let Some(cp) = chain.cleavage_profile.as_ref() else {
            return false;
        };
        let len = usize::from(cp.mature_len).max(chain.seq_len);
        len > 0 && usize::try_from(cp.mature_a280_molar).unwrap_or(0) >= len.saturating_mul(1200)
    }

    /// Returns `true` iff either an explicit `[FWY]` homopolymer run or high aromatic molar
    /// absorptivity indicates aromatic π-stacking insolubility.
    #[inline]
    #[must_use]
    pub(crate) fn is_aromatic_insoluble(self, chain: &crate::dto::ChainViabilityDto) -> bool {
        self.aromatic_run_span.is_some() || Self::is_high_aromatic_molar_absorptivity(chain)
    }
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
/// (`INV-OMP-LIPOPROTEIN-EXCLUSION-3`, `INV-W2A-THREE-PHASE-BIFURCATION-2`,
/// `INV-AUDIT-3D-SLAB-SSOT-3`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct ChainTopologyClassifyInput<'a> {
    pub(crate) tm_helices: u8,
    pub(crate) coiled_coils: u8,
    pub(crate) residues: &'a [Residue],
    pub(crate) has_omp_beta_barrel_pdom: bool,
    pub(crate) has_omp_beta_barrel_3d: bool,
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
        let has_confirmed_omp_barrel =
            input.has_omp_beta_barrel_pdom || input.has_omp_beta_barrel_3d;
        let is_short_om_lipoprotein = !has_confirmed_omp_barrel
            && !input.residues.is_empty()
            && input.residues.len() < SHORT_OM_LIPOPROTEIN_MAX_LEN
            && (input.coiled_coils > 0 || has_sp2_lipobox_in_n_term_window(input.residues));
        if input.tm_helices == 0
            && (has_confirmed_omp_barrel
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

/// Single-authority 2-byte niche-optimized signal-peptide classification resolved strictly via
/// de novo 1D `SignalP-HMM` + `Hessa TM1` and homology/3D-anchored clamping
/// (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum ResolvedSignalPeptide {
    #[default]
    Absent,
    /// Localized signal peptide active on the expressed construct.
    Active { cleavage_pos: ConstructPos1 },
}

const _: () = assert!(core::mem::size_of::<ResolvedSignalPeptide>() == 2);

impl ResolvedSignalPeptide {
    /// Builds [`Self`] from a localized cleavage coordinate (`None` -> [`Self::Absent`]).
    #[inline]
    #[must_use]
    pub(crate) const fn from_cleavage_pos(cleavage_pos: Option<ConstructPos1>) -> Self {
        match cleavage_pos {
            Some(pos) => Self::Active { cleavage_pos: pos },
            None => Self::Absent,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_active(self) -> bool {
        matches!(self, Self::Active { .. })
    }

    #[inline]
    #[must_use]
    pub(crate) const fn cleavage_pos(self) -> Option<ConstructPos1> {
        match self {
            Self::Active { cleavage_pos } => Some(cleavage_pos),
            Self::Absent => None,
        }
    }

    /// Projects signal-peptide state onto a cropped slice `[crop_span.start..=crop_span.end]`.
    #[must_use]
    pub(crate) const fn for_cropped_span(self, crop_span: ConstructSpan1) -> Self {
        let cs = crop_span.start_1based();
        let ce = crop_span.end_1based();
        match self {
            Self::Active { cleavage_pos } if cs == 1 && cleavage_pos.get() <= ce => {
                Self::Active { cleavage_pos }
            }
            Self::Active { .. } | Self::Absent => Self::Absent,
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
    const fn is_vhh(self) -> bool {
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
    /// Strictly `.pvtax`-backed authoritative evolutionary kingdom (`TaxonomicKingdom::Unknown`
    /// whenever `tax.pvtax` is absent or taxonomy is unanchored/ambiguous,
    /// `INV-AUDIT-KI02-CROSS-KINGDOM-HOST-1`).
    pub(crate) authoritative_kingdom: TaxonomicKingdom,
    /// Broad chain taxonomic kingdom (resolved from `.pvtax` with accession/header fallback when
    /// `.pvtax` is absent; used for compartment plausibility filtering such as prokaryotic
    /// exclusion of eukaryotic `NLS`/`CRM1 NES` motifs, `INV-CROP-PROKARYOTIC-NUCLEAR-MOTIF-1`).
    pub(crate) taxonomic_kingdom: TaxonomicKingdom,
}

impl ChainBiologyClass {
    /// Returns the most specific available taxonomic kingdom (`taxonomic_kingdom` if known,
    /// otherwise `authoritative_kingdom`).
    #[inline]
    #[must_use]
    pub(crate) const fn effective_taxonomic_kingdom(self) -> TaxonomicKingdom {
        if matches!(self.taxonomic_kingdom, TaxonomicKingdom::Unknown) {
            self.authoritative_kingdom
        } else {
            self.taxonomic_kingdom
        }
    }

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
            authoritative_kingdom: self.authoritative_kingdom,
            taxonomic_kingdom: self.taxonomic_kingdom,
        }
    }
}

/// Minimum number of mature confident-lumenal `N-{P}-[ST]-{P}` sequons triggering eukaryotic
/// glycoprotein host-incompatibility guidance under explicit `ExpressionHost::EColi`
/// (`INV-AUDIT-KI02-CROSS-KINGDOM-HOST-1`).
pub(crate) const EUKARYOTIC_OBLIGATE_NGLYC_MIN_SEQUONS: u8 = 2;

/// Closed 1-byte mechanism classifier for
/// [`HostCompatibilityOutcome::EukaryoticSecretedBiologicInProkaryoticHost`]
/// (`INV-AUDIT-KI02-CROSS-KINGDOM-HOST-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum EukaryoticInProkaryoticReason {
    NativeSignalPeptideOnly = 1,
    ObligateNGlycosylationOnly = 2,
    NativeSignalPeptideAndObligateNGlycosylation = 3,
}

const _: () = assert!(core::mem::size_of::<EukaryoticInProkaryoticReason>() == 1);
const _: () = assert!(core::mem::size_of::<Option<EukaryoticInProkaryoticReason>>() == 1);

/// Cohesive stack-`Copy` inputs to [`HostCompatibilityOutcome::evaluate`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct HostCompatibilityEvalInput {
    canonical_leader: Option<pvault_core::biophysics::ExpressionLeaderKind>,
    sp_span: Option<ConstructSpan1>,
    policy: crate::dto::AuditPolicyContext,
    authoritative_kingdom: TaxonomicKingdom,
    mature_nglyc_count: u8,
}

/// Cohesive stack-`Copy` spans used to anchor `HOST_EXPRESSION_INCOMPATIBILITY` diagnostics.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct HostCompatibilityEmitSpans {
    pub(crate) sp_span: Option<ConstructSpan1>,
    pub(crate) first_nglyc_span: Option<ConstructSpan1>,
}

/// Preserved leading signal peptide provenance forwarded onto `SliceKind::CroppedCore` strictly
/// when `CropDecision::Recommended { preserve_native_sp_in_variant: true, .. }` retains the raw
/// `1..=sp_end` leader on `wt_cropped_core` (`INV-AUDIT-KI02-CROSS-KINGDOM-HOST-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PreservedLeadingSp {
    pub(crate) span: ConstructSpan1,
    pub(crate) canonical_leader: Option<pvault_core::biophysics::ExpressionLeaderKind>,
}

const _: () = assert!(core::mem::size_of::<PreservedLeadingSp>() <= 6);
const _: () = assert!(core::mem::size_of::<Option<PreservedLeadingSp>>() <= 6);

/// Cohesive borrowed slice input for Stage-1 pre-evaluation of [`EvaluatedHostCompatibility`]
/// inside `chain_eval/` (`INV-AUDIT-WRITEONLY-SINK-1`, `INV-AUDIT-KI02-CROSS-KINGDOM-HOST-1`).
#[derive(Copy, Clone)]
pub(crate) struct HostCompatibilitySliceInput<'a> {
    pub(crate) policy: crate::dto::AuditPolicyContext,
    pub(crate) signal_peptide_order: crate::terminal_arch::SignalPeptideOrderStatus,
    pub(crate) chain_canonical_leader: Option<pvault_core::biophysics::ExpressionLeaderKind>,
    pub(crate) preserved_leading_sp: Option<PreservedLeadingSp>,
    pub(crate) authoritative_kingdom: TaxonomicKingdom,
    pub(crate) nglyc_sites: &'a [super::motifs::ClassifiedNglycSite],
}

/// Pre-evaluated host-expression compatibility outcome + anchor spans passed into pure
/// Stage-4 rendering (`INV-AUDIT-WRITEONLY-SINK-1`, `INV-AUDIT-KI02-CROSS-KINGDOM-HOST-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EvaluatedHostCompatibility {
    pub(crate) outcome: HostCompatibilityOutcome,
    pub(crate) spans: HostCompatibilityEmitSpans,
}

const _: () = assert!(core::mem::size_of::<EvaluatedHostCompatibility>() <= 16);

impl EvaluatedHostCompatibility {
    /// Pre-evaluates [`HostCompatibilityOutcome`] and diagnostic anchor spans for an audited slice.
    #[must_use]
    pub(crate) fn evaluate_for_slice(input: HostCompatibilitySliceInput<'_>) -> Self {
        use crate::terminal_arch::SignalPeptideOrderStatus;

        let (sp_span, canonical_leader) = match input.signal_peptide_order {
            SignalPeptideOrderStatus::NativeLeading { span }
            | SignalPeptideOrderStatus::MisorderedBehindTag { sp_span: span, .. } => {
                (Some(span), input.chain_canonical_leader)
            }
            SignalPeptideOrderStatus::Absent => (
                input.preserved_leading_sp.map(|p| p.span),
                input.preserved_leading_sp.and_then(|p| p.canonical_leader),
            ),
        };
        let (mature_nglyc_count, first_nglyc_span) =
            count_confident_mature_nglyc(input.nglyc_sites);
        let outcome = HostCompatibilityOutcome::evaluate(HostCompatibilityEvalInput {
            canonical_leader,
            sp_span,
            policy: input.policy,
            authoritative_kingdom: input.authoritative_kingdom,
            mature_nglyc_count,
        });
        Self {
            outcome,
            spans: HostCompatibilityEmitSpans {
                sp_span,
                first_nglyc_span,
            },
        }
    }
}

/// Closed classification of host-expression compatibility for a construct chain (`P1-1` &
/// `AUDIT-KI-02`, `INV-AUDIT-KI02-CROSS-KINGDOM-HOST-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum HostCompatibilityOutcome {
    #[default]
    Compatible,
    CanonicalLeaderHostMismatch {
        leader_kind: pvault_core::biophysics::ExpressionLeaderKind,
        expected_host: pvault_core::biophysics::ExpressionHost,
        requested_host: pvault_core::biophysics::ExpressionHost,
    },
    EukaryoticSecretedBiologicInProkaryoticHost {
        kingdom: TaxonomicKingdom,
        reason: EukaryoticInProkaryoticReason,
        mature_nglyc_count: u8,
    },
}

const _: () = assert!(core::mem::size_of::<HostCompatibilityOutcome>() <= 4);

impl HostCompatibilityOutcome {
    /// Evaluates canonical secretion leader compatibility (takes precedence) and cross-kingdom
    /// eukaryotic-in-*E. coli* compatibility (`INV-AUDIT-KI02-CROSS-KINGDOM-HOST-1`).
    #[inline]
    #[must_use]
    const fn evaluate(input: HostCompatibilityEvalInput) -> Self {
        use pvault_core::biophysics::{ConstructCompartmentIntent, ExpressionHost};

        if matches!(input.policy.intent, ConstructCompartmentIntent::Cytosolic)
            || matches!(input.policy.host, ExpressionHost::Auto)
        {
            return Self::Compatible;
        }
        if let Some(leader_kind) = input.canonical_leader {
            let expected_host = leader_kind.expected_host();
            if expected_host as u8 != input.policy.host as u8 {
                return Self::CanonicalLeaderHostMismatch {
                    leader_kind,
                    expected_host,
                    requested_host: input.policy.host,
                };
            }
        }
        if matches!(input.policy.host, ExpressionHost::EColi)
            && matches!(input.policy.intent, ConstructCompartmentIntent::Secreted)
            && input.authoritative_kingdom.is_eukaryotic()
        {
            let has_native_euk_sp = input.sp_span.is_some() && input.canonical_leader.is_none();
            let has_obligate_nglyc =
                input.mature_nglyc_count >= EUKARYOTIC_OBLIGATE_NGLYC_MIN_SEQUONS;
            let reason = match (has_native_euk_sp, has_obligate_nglyc) {
                (true, true) => Some(
                    EukaryoticInProkaryoticReason::NativeSignalPeptideAndObligateNGlycosylation,
                ),
                (true, false) => Some(EukaryoticInProkaryoticReason::NativeSignalPeptideOnly),
                (false, true) => Some(EukaryoticInProkaryoticReason::ObligateNGlycosylationOnly),
                (false, false) => None,
            };
            if let Some(reason) = reason {
                return Self::EukaryoticSecretedBiologicInProkaryoticHost {
                    kingdom: input.authoritative_kingdom,
                    reason,
                    mature_nglyc_count: input.mature_nglyc_count,
                };
            }
        }
        Self::Compatible
    }

    /// Returns `true` iff this outcome invalidates the detected signal peptide itself (suppressing
    /// `AuditPassCode::SignalPeptideDetected`).
    #[inline]
    #[must_use]
    pub(crate) const fn suppresses_signal_peptide_pass(self) -> bool {
        matches!(
            self,
            Self::CanonicalLeaderHostMismatch { .. }
                | Self::EukaryoticSecretedBiologicInProkaryoticHost {
                    reason: EukaryoticInProkaryoticReason::NativeSignalPeptideOnly
                        | EukaryoticInProkaryoticReason::NativeSignalPeptideAndObligateNGlycosylation,
                    ..
                }
        )
    }
}

/// Counts confident-lumenal mature `N-{P}-[ST]-{P}` sequons (saturating at `u8::MAX`) and captures
/// the first sequon span for diagnostic anchoring (`INV-AUDIT-KI02-CROSS-KINGDOM-HOST-1`).
#[inline]
#[must_use]
pub(crate) fn count_confident_mature_nglyc(
    nglyc_sites: &[super::motifs::ClassifiedNglycSite],
) -> (u8, Option<ConstructSpan1>) {
    let mut count = 0u8;
    let mut first_span: Option<ConstructSpan1> = None;
    for site in nglyc_sites {
        if site.loop_sidedness_tier
            == pvault_core::biophysics::BayesianDecisionTier::ConfidentPositive
        {
            if first_span.is_none() {
                first_span = Some(site.span);
            }
            count = count.saturating_add(1);
        }
    }
    (count, first_span)
}

/// Single-authority predicate governing BOTH `N_DEGRON_SKIPPED` diagnostic emission and
/// `cleavage_profile.{mature_n_degron, n_degron_summary}` DTO clearing (`INV-PR3-RW16-NDEGRON-CLEAR-8`).
#[inline]
#[must_use]
pub(crate) fn is_cytosolic_n_degron_skipped(
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    biology: ChainBiologyClass,
    raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology,
) -> bool {
    intent == pvault_core::biophysics::ConstructCompartmentIntent::Secreted
        || (intent == pvault_core::biophysics::ConstructCompartmentIntent::Membrane
            && (biology.signal_peptide.is_active()
                || raw_membrane_n_term_topology
                    == pvault_core::biophysics::MembraneNTermTopology::LumenalOrPeriplasmicOutside))
}

/// Disjoint presentation classification for [`SequenceComplexityClass::LowComplexity`].
///
/// Partitions strictly at `shannon_entropy_milli_bits <= 500` vs `> 500` because
/// `classify_sequence_complexity` rounds `h in [0.4995, 0.5000)` to `Some(500)`, while Stage 4's
/// domainless periodic tandem-repeat promotion clamps its `milli_bits` payload to `>= 501`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum LowComplexityPresentation {
    CysHomopolymerBound,
    LowEntropyHomopolymer { bits: f32 },
    DomainlessPeriodicTandemRepeat { bits: f32 },
}

impl LowComplexityPresentation {
    #[inline]
    #[must_use]
    pub(crate) fn from_complexity(complexity: SequenceComplexityClass) -> Option<Self> {
        let SequenceComplexityClass::LowComplexity {
            shannon_entropy_milli_bits,
        } = complexity
        else {
            return None;
        };
        Some(match shannon_entropy_milli_bits {
            None => Self::CysHomopolymerBound,
            Some(milli) if milli <= 500 => Self::LowEntropyHomopolymer {
                bits: f32::from(milli) / 1000.0,
            },
            Some(milli) => Self::DomainlessPeriodicTandemRepeat {
                bits: f32::from(milli) / 1000.0,
            },
        })
    }

    /// Formats the canonical Wootton–Federhen 20-AA Shannon entropy clause shared across
    /// boundary-cap, low-complexity homopolymer, and Protein-Sol skip diagnostics.
    #[must_use]
    pub(crate) fn entropy_clause(self) -> String {
        let floor = pvault_core::biophysics::SEG_APPLICABILITY_MIN_ENTROPY_BITS;
        match self {
            Self::LowEntropyHomopolymer { bits } => {
                format!(
                    "Wootton–Federhen 20-AA Shannon entropy H = {bits:.2} bits < {floor:.2} bits"
                )
            }
            Self::CysHomopolymerBound => format!(
                "Wootton–Federhen 20-AA Shannon entropy upper bound H < {floor:.2} bits from Cys-dominated homopolymer composition"
            ),
            Self::DomainlessPeriodicTandemRepeat { bits } => {
                format!("Wootton–Federhen 20-AA Shannon entropy H = {bits:.2} bits")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linkers_orthologs::CompartmentHintClass;

    #[test]
    fn compartment_hint_flags_edge_cases_and_bitwise_parity() {
        let mk = |items: &[&str]| -> CompartmentHintFlags {
            let owned: Vec<String> = items.iter().map(|s| (*s).to_owned()).collect();
            CompartmentHintFlags::from_hint_strings(&owned)
        };
        let empty = mk(&[]);
        assert!(!empty.is_non_empty());
        assert_eq!(
            CompartmentHintClass::from_flags(empty),
            CompartmentHintClass::Empty
        );

        let unknown = mk(&["Unrecognized compartment"]);
        assert!(unknown.is_non_empty());
        assert_eq!(
            CompartmentHintClass::from_flags(unknown),
            CompartmentHintClass::MixedOrUnknown
        );

        let er_lumen = mk(&["Endoplasmic reticulum lumen"]);
        assert!(er_lumen.has_oxidizing_or_secretory_hint());
        assert!(!er_lumen.is_pure_cytosolic_or_nuclear());
        assert_eq!(
            CompartmentHintClass::from_flags(er_lumen),
            CompartmentHintClass::MembraneOrSecretoryOrganelle
        );

        // Dual Cytoplasm + Periplasm must NOT classify as pure cytosolic/nuclear.
        let cyto_peri = mk(&["Cytoplasm", "Periplasm"]);
        assert!(!cyto_peri.is_pure_cytosolic_or_nuclear());
        assert!(cyto_peri.has_oxidizing_or_secretory_hint());
        assert!(cyto_peri.is_prokaryotic_compartment());
        assert_eq!(
            CompartmentHintClass::from_flags(cyto_peri),
            CompartmentHintClass::MixedOrUnknown
        );

        // Peripheral inner-leaflet cytosolic: plasma/cell membrane + cytoplasm passes,
        // generic/outer membrane or secretory hints or >=2 oxidizing disulfides fail.
        let peripheral = mk(&["Cytoplasm", "Cell membrane"]);
        assert_eq!(
            CompartmentHintClass::from_flags(peripheral),
            CompartmentHintClass::MixedOrUnknown
        );
        assert!(peripheral.is_peripheral_inner_leaflet_cytosolic(false, Some(0)));
        assert!(peripheral.is_peripheral_inner_leaflet_cytosolic(false, None));
        assert!(!peripheral.is_peripheral_inner_leaflet_cytosolic(true, Some(0)));
        assert!(!peripheral.is_peripheral_inner_leaflet_cytosolic(false, Some(2)));

        let generic_mem = mk(&["Cytoplasm", "Membrane"]);
        assert!(!generic_mem.is_peripheral_inner_leaflet_cytosolic(false, Some(0)));

        let outer_mem = mk(&["Cytoplasm", "Outer membrane"]);
        assert!(!outer_mem.is_peripheral_inner_leaflet_cytosolic(false, Some(0)));

        let perox = mk(&["Peroxisome", "Plasma membrane"]);
        assert!(perox.is_peripheral_inner_leaflet_cytosolic(false, Some(0)));

        let intra = mk(&["Intracellular", "Cell membrane"]);
        assert!(intra.is_peripheral_inner_leaflet_cytosolic(false, Some(0)));

        for vesicle in ["Vacuole", "Endosome", "Exosome"] {
            let f = mk(&["Cytoplasm", "Cell membrane", vesicle]);
            assert!(
                !f.is_peripheral_inner_leaflet_cytosolic(false, Some(0)),
                "{vesicle} must disqualify peripheral inner-leaflet cytosolic"
            );
        }
    }

    #[test]
    fn evaluated_host_compatibility_covers_sp_order_preserved_sp_and_cytosolic_abstention() {
        use crate::dto::AuditPolicyContext;
        use crate::terminal_arch::SignalPeptideOrderStatus;
        use pvault_core::biophysics::{
            ConstructCompartmentIntent, ExpressionHost, ExpressionLeaderKind,
        };

        let sp = ConstructSpan1::from_raw_1based(1, 20).expect("sp");
        let tag = ConstructSpan1::from_raw_1based(1, 7).expect("tag");
        let mis_sp = ConstructSpan1::from_raw_1based(8, 25).expect("mis_sp");
        let ng1 = ConstructSpan1::from_raw_1based(60, 63).expect("ng1");
        let ng2 = ConstructSpan1::from_raw_1based(90, 93).expect("ng2");
        let nglyc = [
            super::super::motifs::ClassifiedNglycSite::high_occupancy_lumenal(ng1),
            super::super::motifs::ClassifiedNglycSite::high_occupancy_lumenal(ng2),
        ];
        let secreted_ecoli = AuditPolicyContext::new(
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::EColi,
            false,
            false,
        );
        let cytosolic_ecoli = AuditPolicyContext::new(
            ConstructCompartmentIntent::Cytosolic,
            ExpressionHost::EColi,
            false,
            false,
        );

        // 1. Native leading eukaryotic SP + 2 mature N-glyc sites in E. coli -> combined reason.
        let native = EvaluatedHostCompatibility::evaluate_for_slice(HostCompatibilitySliceInput {
            policy: secreted_ecoli,
            signal_peptide_order: SignalPeptideOrderStatus::NativeLeading { span: sp },
            chain_canonical_leader: None,
            preserved_leading_sp: None,
            authoritative_kingdom: TaxonomicKingdom::Metazoa,
            nglyc_sites: &nglyc,
        });
        assert_eq!(
            native.outcome,
            HostCompatibilityOutcome::EukaryoticSecretedBiologicInProkaryoticHost {
                kingdom: TaxonomicKingdom::Metazoa,
                reason: EukaryoticInProkaryoticReason::NativeSignalPeptideAndObligateNGlycosylation,
                mature_nglyc_count: 2,
            }
        );
        assert_eq!(native.spans.sp_span, Some(sp));
        assert_eq!(native.spans.first_nglyc_span, Some(ng1));

        // 2. Misordered behind tag with canonical yeast leader -> CanonicalLeaderHostMismatch.
        let mis = EvaluatedHostCompatibility::evaluate_for_slice(HostCompatibilitySliceInput {
            policy: secreted_ecoli,
            signal_peptide_order: SignalPeptideOrderStatus::MisorderedBehindTag {
                leading_tag_span: tag,
                sp_span: mis_sp,
            },
            chain_canonical_leader: Some(ExpressionLeaderKind::YeastMfAlphaPrepro),
            preserved_leading_sp: None,
            authoritative_kingdom: TaxonomicKingdom::Fungi,
            nglyc_sites: &[],
        });
        assert_eq!(
            mis.outcome,
            HostCompatibilityOutcome::CanonicalLeaderHostMismatch {
                leader_kind: ExpressionLeaderKind::YeastMfAlphaPrepro,
                expected_host: ExpressionHost::Yeast,
                requested_host: ExpressionHost::EColi,
            }
        );
        assert_eq!(mis.spans.sp_span, Some(mis_sp));

        // 3. Absent on cropped slice with PreservedLeadingSp retains native SP incompatibility.
        let preserved =
            EvaluatedHostCompatibility::evaluate_for_slice(HostCompatibilitySliceInput {
                policy: secreted_ecoli,
                signal_peptide_order: SignalPeptideOrderStatus::Absent,
                chain_canonical_leader: None,
                preserved_leading_sp: Some(PreservedLeadingSp {
                    span: sp,
                    canonical_leader: None,
                }),
                authoritative_kingdom: TaxonomicKingdom::Metazoa,
                nglyc_sites: &[],
            });
        assert_eq!(
            preserved.outcome,
            HostCompatibilityOutcome::EukaryoticSecretedBiologicInProkaryoticHost {
                kingdom: TaxonomicKingdom::Metazoa,
                reason: EukaryoticInProkaryoticReason::NativeSignalPeptideOnly,
                mature_nglyc_count: 0,
            }
        );
        assert_eq!(preserved.spans.sp_span, Some(sp));

        // 4. Cytosolic intent always abstains to Compatible.
        let cyto = EvaluatedHostCompatibility::evaluate_for_slice(HostCompatibilitySliceInput {
            policy: cytosolic_ecoli,
            signal_peptide_order: SignalPeptideOrderStatus::NativeLeading { span: sp },
            chain_canonical_leader: Some(ExpressionLeaderKind::YeastMfAlphaPrepro),
            preserved_leading_sp: None,
            authoritative_kingdom: TaxonomicKingdom::Metazoa,
            nglyc_sites: &nglyc,
        });
        assert_eq!(cyto.outcome, HostCompatibilityOutcome::Compatible);
    }
}
