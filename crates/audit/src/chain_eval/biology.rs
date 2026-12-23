//! Single-Authority Biological Classification (`pvault_audit::chain_eval::biology`).
//!
//! Resolves transmembrane topology class (`ChainTopologyClass`), de novo 1D/3D-clamped
//! signal-peptide authority (`ResolvedSignalPeptide`, `INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`),
//! and authoritative immunoglobulin biology (`IgBiologyClass`, `INV-1B-2`, `RW-3`)
//! once upstream in `chain_eval/` so cropping, cleavage, ortholog rescue, and pure `diagnostics/`
//! rendering share one consistent biological ground truth.

use crate::linkers_orthologs::LabeledDomainSpan;
use pvault_core::biophysics::{
    CoreAnchorKind, ProtectedCoreAnchor, SolubleCoreCropDto, TopologySpanKind,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, PolypeptideSlice, Residue};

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
    pub(crate) const GPI_ANCHORED: u32 = 1 << 22;

    /// Canonical extracellular / secreted / periplasmic bitmask SSOT
    /// (`INV-MULTIMER-COMPARTMENT-CONSISTENCY`).
    pub(crate) const EXTRACELLULAR_MASK: u32 = Self::SECRETED | Self::PERIPLASM;
    /// Canonical membrane & secretory-pathway organelle bitmask SSOT, including both full
    /// `"endoplasmic reticulum"` (`ER_GOLGI`), short `"er"` / `"er_golgi"` tokens
    /// (`ER_SHORT_TOKEN`), and `"lumen"` (`LUMEN`) (`INV-MULTIMER-COMPARTMENT-CONSISTENCY`).
    pub(crate) const MEMBRANE_OR_SECRETORY_ORGANELLE_MASK: u32 = Self::PLASMA_MEMBRANE
        | Self::OTHER_MEMBRANE
        | Self::OUTER_MEMBRANE
        | Self::ER_GOLGI
        | Self::ER_SHORT_TOKEN
        | Self::LUMEN
        | Self::LYSOSOME
        | Self::SECRETORY_VESICLE_LUMEN;
    /// Canonical cytoplasmic / cytosolic / explicit intracellular bitmask SSOT.
    pub(crate) const CYTOPLASMIC_MASK: u32 = Self::CYTOPLASM | Self::INTRACELLULAR_EXPLICIT;
    /// Canonical non-secretory intracellular organelle bitmask SSOT.
    pub(crate) const INTRACELLULAR_ORGANELLE_MASK: u32 =
        Self::NUCLEUS | Self::MITOCHONDRIA | Self::CHLOROPLAST | Self::PEROXISOME;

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
            if s.contains("gpi") || s.contains("lipid-anchor") || s.contains("lipid_anchor") {
                bits |= Self::GPI_ANCHORED;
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

    /// Returns `true` iff hints carry extracellular, secreted, periplasmic, outer-membrane, or
    /// GPI/lipid-anchor cues (`INV-W8-10`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_extracellular_or_secretory_anchor_cue(self) -> bool {
        (self.0 & (Self::SECRETED | Self::PERIPLASM | Self::OUTER_MEMBRANE | Self::GPI_ANCHORED))
            != 0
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

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn is_prokaryotic_compartment(self) -> bool {
        (self.0 & (Self::PERIPLASM | Self::OUTER_MEMBRANE | Self::PROKARYOTIC_EXPLICIT)) != 0
    }

    /// Returns `true` iff curated compartment hints indicate strictly cytosolic/nuclear
    /// localization with zero organelle or secretory hints (guarding natural disordered
    /// N-termini on cytosolic/nuclear proteins against false organelle presequence warnings).
    #[cfg(test)]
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

    /// Returns `true` iff curated compartment hints are strictly mitochondrial or chloroplast/plastid
    /// with ZERO cytosolic, nuclear, secretory, ER/Golgi, lysosomal, or membrane compartment hints
    /// (`INV-W14B-MTP-ABSTENTION-AND-COVERAGE-PARITY-5`): cleanly separates pure-mitochondrial
    /// proteins (`SOD2`) from dual-localized (`GPX1`, `GPX4`) and nuclear/ER (`p53`) proteins.
    #[inline]
    #[must_use]
    pub(crate) const fn is_strictly_organelle_only(self) -> bool {
        let non_organelle_disqualifying_mask = Self::CYTOPLASMIC_MASK
            | Self::NUCLEUS
            | Self::NUCLEAR_ADJECTIVE
            | Self::EXTRACELLULAR_MASK
            | Self::MEMBRANE_OR_SECRETORY_ORGANELLE_MASK;
        self.has_explicit_organelle_hint() && (self.0 & non_organelle_disqualifying_mask) == 0
    }

    /// Returns `true` iff curated compartment hints indicate mitochondrial/chloroplast organelle
    /// provenance with zero oxidizing/secretory/ER/Golgi/periplasmic/outer-membrane provenance
    /// (e.g., `GPX4` `["cytoplasm", "mitochondrion"]`), gating the Secreted-intent mTP conflict
    /// guard (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_organelle_non_secretory(self) -> bool {
        self.has_explicit_organelle_hint() && !self.has_oxidizing_or_secretory_hint()
    }

    /// Returns `true` iff curated compartment hints indicate a non-cytosolic bacterial envelope
    /// compartment (`periplasm` or `outer_membrane`), gating the Sec/SPI-only HMM scope caveat
    /// for Sec/SPII lipoprotein (`Lpp`) and Tat (`TorA`) leaders.
    #[inline]
    #[must_use]
    pub(crate) const fn is_bacterial_envelope_non_cytosolic(self) -> bool {
        (self.0 & (Self::PERIPLASM | Self::OUTER_MEMBRANE)) != 0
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
        let disqualifying = Self::EXTRACELLULAR_MASK
            | (Self::MEMBRANE_OR_SECRETORY_ORGANELLE_MASK & !Self::PLASMA_MEMBRANE);
        let intracellular = Self::CYTOPLASMIC_MASK | Self::INTRACELLULAR_ORGANELLE_MASK;
        (self.0 & disqualifying) == 0
            && (self.0 & Self::PLASMA_MEMBRANE) != 0
            && (self.0 & intracellular) != 0
    }

    /// Returns `true` iff curated compartment hints describe a cytosolic/nuclear protein that
    /// transiently associates with the cytosolic face of the ER/Golgi (e.g., `P53_HUMAN`:
    /// `["cytoplasm", "nucleus", "mitochondrion", "endoplasmic_reticulum"]`) rather than an
    /// ER-lumenal chaperone: requires explicit cytosolic/nuclear localization alongside ER/Golgi,
    /// zero secretory/extracellular/lumenal/membrane hints, zero SP/TM topology, and zero
    /// oxidizing 3D disulfides.
    #[inline]
    #[must_use]
    pub(crate) const fn is_cytosolic_face_er_intracellular(
        self,
        has_sp_or_mem_topology: bool,
        oxidizing_3d_disulfides: Option<u16>,
    ) -> bool {
        if has_sp_or_mem_topology {
            return false;
        }
        if let Some(d) = oxidizing_3d_disulfides
            && d > 0
        {
            return false;
        }
        let disqualifying = Self::SECRETED
            | Self::PERIPLASM
            | Self::OUTER_MEMBRANE
            | Self::LUMEN
            | Self::LYSOSOME
            | Self::SECRETORY_VESICLE_LUMEN
            | Self::PLASMA_MEMBRANE
            | Self::OTHER_MEMBRANE;
        let er_hint = Self::ER_GOLGI | Self::ER_SHORT_TOKEN;
        let cyto_nuc = Self::CYTOPLASM | Self::NUCLEUS | Self::INTRACELLULAR_EXPLICIT;
        (self.0 & disqualifying) == 0 && (self.0 & er_hint) != 0 && (self.0 & cyto_nuc) != 0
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
    /// Returns `true` iff this kingdom is explicitly prokaryotic (`Bacteria`, `Archaea`), gating
    /// prokaryotic-only `Sec/SPII` (`LspA`) lipobox suppression (`HA-13`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_prokaryotic(self) -> bool {
        matches!(self, Self::Bacteria | Self::Archaea)
    }

    /// Returns `true` iff this kingdom is explicitly eukaryotic (`Metazoa`, `Fungi`,
    /// `Viridiplantae`, `OtherEukaryota`), guarding prokaryotic-only Sec/SPII lipobox rules
    /// (`INV-W8-10`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_eukaryotic(self) -> bool {
        matches!(
            self,
            Self::Metazoa | Self::Fungi | Self::Viridiplantae | Self::OtherEukaryota
        )
    }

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

/// Closed 1-byte evolutionary provenance classifier guarding against engineered / synthetic
/// construct clusters (e.g., *de novo* Top7 `1QYS` with `TaxId 32630`/`32644`) where MSA
/// diversity reflects artificial constructs rather than natural evolution (`INV-4`, `Gap 2.5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum ClusterEvolutionaryProvenance {
    /// Natural evolutionary clade or unannotated vault cluster (e.g., taxonomy-free Pfam-A,
    /// viral clades under `INV-GEMME-VIRAL-ACTIVATION-10`).
    #[default]
    NaturalOrUnannotated = 1,
    /// Cluster dominated by NCBI synthetic/vector/unidentified constructs (`TaxId 32630`,
    /// `32644`, `28384`, or their `.pvtax` descendants) with negligible natural taxon diversity.
    SyntheticOrEngineered = 2,
}

const _: () = assert!(core::mem::size_of::<ClusterEvolutionaryProvenance>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ClusterEvolutionaryProvenance>>() == 1);

impl ClusterEvolutionaryProvenance {
    /// Classifies a single cluster range over at most `64` evenly strided members using zero-copy
    /// `mmap` metadata lookups and stack-only counters (zero heap allocation, `INV-4`).
    ///
    /// Unannotated clusters (`annotated == 0`) and natural/viral clades (`synthetic_count == 0`)
    /// always return [`Self::NaturalOrUnannotated`].
    #[must_use]
    pub(crate) fn classify_cluster(
        meta: &pvault_storage::metadata::MetadataIndex,
        pvtax: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
        cluster_range: core::ops::Range<u32>,
    ) -> Self {
        const MAX_SAMPLES: usize = 64;

        let total_len = cluster_range.len();
        if total_len == 0 {
            return Self::NaturalOrUnannotated;
        }
        let step = total_len.div_ceil(MAX_SAMPLES).max(1);
        let mut synthetic_count: u32 = 0;
        let mut natural_count: u32 = 0;
        let mut first_natural_tid: Option<u32> = None;
        let mut distinct_natural_taxa: u8 = 0;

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
                && tid.get() > 1
            {
                if pvault_query::colabfold::is_synthetic_or_vector_tax_id(pvtax, tid) {
                    synthetic_count += 1;
                } else {
                    natural_count += 1;
                    match first_natural_tid {
                        None => {
                            first_natural_tid = Some(tid.get());
                            distinct_natural_taxa = 1;
                        }
                        Some(first) if first != tid.get() => {
                            distinct_natural_taxa = 2;
                        }
                        Some(_) => {}
                    }
                }
            }
            offset = offset.saturating_add(step);
        }

        let annotated = synthetic_count + natural_count;
        if annotated > 0
            && synthetic_count > 0
            && (natural_count == 0
                || (u64::from(synthetic_count) * 4 >= u64::from(annotated) * 3
                    && distinct_natural_taxa <= 1))
        {
            Self::SyntheticOrEngineered
        } else {
            Self::NaturalOrUnannotated
        }
    }

    /// Classifies `primary_cid` together with up to top-8 homologous `cluster_hits`
    /// (`pct_id_to_query >= 40`). Returns [`Self::SyntheticOrEngineered`] iff `primary_cid` is
    /// synthetic/engineered AND zero homologous hits (`>= 40%` identity) belong to a natural clade
    /// (`INV-4`, `Gap 2.5`).
    #[must_use]
    pub(crate) fn classify_primary_with_homologous_hits<
        S: pvault_storage::backend::VaultStorage,
    >(
        reader: &pvault_query::reader::VaultReader<S>,
        primary_cid: pvault_core::types::ClusterId,
        cluster_hits: &[pvault_query::reader::search::TransitiveClusterHit],
    ) -> Self {
        const MAX_HOMOLOGOUS_HITS: usize = 8;
        const MIN_HOMOLOGOUS_PCT_ID: u8 = 40;

        let meta = reader.metadata();
        let pvtax = meta.taxonomy().map(std::sync::Arc::as_ref);
        let view = reader.index_view();
        if Self::classify_cluster(meta, pvtax, view.cluster_seq_id_range(primary_cid))
            == Self::NaturalOrUnannotated
        {
            return Self::NaturalOrUnannotated;
        }
        let mut checked = 0usize;
        for hit in cluster_hits {
            if hit.cluster_id == primary_cid || hit.pct_id_to_query < MIN_HOMOLOGOUS_PCT_ID {
                continue;
            }
            checked += 1;
            if Self::classify_cluster(meta, pvtax, view.cluster_seq_id_range(hit.cluster_id))
                == Self::NaturalOrUnannotated
            {
                return Self::NaturalOrUnannotated;
            }
            if checked >= MAX_HOMOLOGOUS_HITS {
                break;
            }
        }
        Self::SyntheticOrEngineered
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
    /// Resolves Stage-1 complexity once from exact mature Shannon entropy, sequence length, and
    /// cysteine count.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped entropy in [0.0, 0.50) * 1000 fits strictly in 0..=499 (u16)"
    )]
    pub(crate) fn classify(
        seq_len: usize,
        cys_count: u16,
        shannon_entropy_bits: Option<f32>,
    ) -> Self {
        let to_milli = |h: f32| -> u16 { (h.clamp(0.0, 0.50) * 1000.0).round() as u16 };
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

/// Detects a canonical bacterial Signal Peptidase II (`LspA`) lipobox (`[LVI][ASTVI][GAS]C`;
/// Juncker et al. 2003, *Protein Sci.* 12:1652–1662; PROSITE `PS51257`) completely within 1-based
/// positions `12..=35` (e.g., `Lpp` `P69776` `LAGC` at `18..=21`), returning the 1-based position
/// of the lipid-anchored `Cys` (`+1` lipobox thiol, `INV-W7-11`).
#[must_use]
pub(crate) fn detect_sp2_lipobox_cys_pos1(residues: &[Residue]) -> Option<ConstructPos1> {
    let hi = residues.len().min(SP2_LIPOBOX_WIN_END0_EXCL);
    let win = residues.get(SP2_LIPOBOX_WIN_START0..hi)?;
    for (rel, w) in win.windows(4).enumerate() {
        if matches!(w[0], Residue::L | Residue::V | Residue::I)
            && matches!(
                w[1],
                Residue::A | Residue::S | Residue::T | Residue::V | Residue::I
            )
            && matches!(w[2], Residue::G | Residue::A | Residue::S)
            && w[3] == Residue::C
        {
            let cys_pos1 = SP2_LIPOBOX_WIN_START0 + rel + 4;
            return ConstructPos1::try_from_usize(cys_pos1);
        }
    }
    None
}

/// Returns `true` iff `residues` contains a canonical bacterial Signal Peptidase II (`LspA`)
/// lipobox (`[LVI][ASTVI][GAS]C`) completely within 1-based positions `12..=35`.
#[inline]
#[must_use]
pub(crate) fn has_sp2_lipobox_in_n_term_window(residues: &[Residue]) -> bool {
    detect_sp2_lipobox_cys_pos1(residues).is_some()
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
}

/// Single-authority Stage-1 classifier identifying whether a construct with an N-terminal
/// Sec/SPI HMM hit belongs to a non-secretory eukaryotic organelle (mitochondrion/chloroplast
/// transit peptide without secretory/ER/Golgi/periplasmic provenance and without a canonical
/// engineered secretory leader; `INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`, shared across `Secreted`
/// `GPX4` and `Cytosolic` `RuBisCO P10795`).
#[inline]
#[must_use]
pub(crate) const fn is_non_secretory_organelle_leader(
    flags: CompartmentHintFlags,
    has_homologous_provenance: bool,
    has_pin_mismatch: bool,
    has_canonical_leader: bool,
) -> bool {
    !has_pin_mismatch
        && !has_canonical_leader
        && has_homologous_provenance
        && flags.is_organelle_non_secretory()
}

/// Single-authority signal-peptide classification resolved strictly via de novo 1D `SignalP-HMM`
/// and `Hessa TM1`, homology/3D-anchored clamping, von Heijne (1986) `SPase` I `(-3, -1)`
/// cleavage-block detection (`INV-W7-8`), and organelle transit-peptide conflict gating
/// (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum ResolvedSignalPeptide {
    #[default]
    Absent,
    /// Localized signal peptide active on the expressed construct.
    Active {
        cleavage_pos: ConstructPos1,
        cleavage_competence: crate::terminal_arch::SpCleavageCompetence,
    },
    /// 1D Sec/SPI HMM predicted an N-terminal cleavage overlapping a non-secretory organelle
    /// transit peptide (`compartment_hints` cites mitochondrion/chloroplast with zero secretory/ER
    /// provenance) under `Secreted` intent; ER Signal Peptidase I cleavage is suppressed and
    /// `raw_span` records the exact expressed-frame cargo presequence span.
    OrganelleTransitConflict { raw_span: ConstructSpan1 },
    /// Canonical recombinant expression leader (`IgK`, `pelB`, `OmpA`, `gp67`, `MFα`, etc.) is
    /// incompatible with the explicit target expression host under `Secreted | Membrane` intent
    /// (`INV-W14B-HOST-LEADER-NO-CLEAVE-4`); endogenous SP cleavage is withheld and the intact
    /// uncleaved preprotein is retained.
    HostIncompatibleLeader {
        leader: pvault_core::biophysics::ExpressionLeaderKind,
        raw_span: ConstructSpan1,
    },
    /// Signal Peptidase I (`SPase` I) cleavage site is sterically/electrostatically blocked at
    /// `-1` (`P1`) or `-3` (`P3`) under von Heijne (1986) (`INV-W7-8`); SP cleavage is withheld
    /// and the intact uncleaved preprotein is retained.
    CleavageBlocked {
        raw_span: ConstructSpan1,
        blocked_pos: ConstructPos1,
        blocked_residue: Residue,
        cleavage_slot: pvault_core::biophysics::SpCleavageBlockSlot,
    },
}

const _: () = assert!(core::mem::size_of::<ResolvedSignalPeptide>() <= 12);

impl ResolvedSignalPeptide {
    /// Builds [`Self`] from a localized cleavage coordinate (`None` -> [`Self::Absent`]).
    #[inline]
    #[must_use]
    pub(crate) const fn from_cleavage_pos(cleavage_pos: Option<ConstructPos1>) -> Self {
        match cleavage_pos {
            Some(pos) => Self::Active {
                cleavage_pos: pos,
                cleavage_competence: crate::terminal_arch::SpCleavageCompetence::Cleavable,
            },
            None => Self::Absent,
        }
    }

    /// Returns `true` iff a cleavage-competent secretory signal peptide is active in the target
    /// expression host (`Active` only; `false` when cleavage is withheld for host-incompatible
    /// canonical leaders, organelle transit conflicts, or `SPase` I cleavage blocks).
    #[inline]
    #[must_use]
    pub(crate) const fn is_active(self) -> bool {
        matches!(self, Self::Active { .. })
    }

    /// Returns the cleavage-active 1-based signal-peptide end coordinate (`Some` strictly for
    /// `Active`, `None` whenever cleavage is withheld or absent).
    #[inline]
    #[must_use]
    pub(crate) const fn cleavage_pos(self) -> Option<ConstructPos1> {
        match self {
            Self::Active { cleavage_pos, .. } => Some(cleavage_pos),
            Self::Absent
            | Self::OrganelleTransitConflict { .. }
            | Self::HostIncompatibleLeader { .. }
            | Self::CleavageBlocked { .. } => None,
        }
    }

    /// Returns `true` iff the expressed sequence intrinsically encodes a secretory signal peptide
    /// (`Active` or `HostIncompatibleLeader`), invariant across expression host and compartment
    /// intent (`INV-W1-PVTOPO-TM-AUTHORITY-3`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_sequence_intrinsic_present(self) -> bool {
        matches!(
            self,
            Self::Active { .. } | Self::HostIncompatibleLeader { .. }
        )
    }

    /// Returns the sequence-intrinsic 1-based signal-peptide end coordinate (`Active` or
    /// `HostIncompatibleLeader`), decoupled from host-dependent SP cleavage withholding.
    #[inline]
    #[must_use]
    pub(crate) const fn sequence_intrinsic_cleavage_pos(self) -> Option<ConstructPos1> {
        match self {
            Self::Active { cleavage_pos, .. } => Some(cleavage_pos),
            Self::HostIncompatibleLeader { raw_span, .. } => Some(raw_span.end()),
            Self::Absent | Self::OrganelleTransitConflict { .. } | Self::CleavageBlocked { .. } => {
                None
            }
        }
    }

    /// Returns the fallback sequence-intrinsic signal-peptide span when no `TopologySpanKind::SignalPeptide`
    /// span is present in `topology_spans`.
    #[inline]
    #[must_use]
    pub(crate) const fn sequence_intrinsic_span(self) -> Option<ConstructSpan1> {
        match self {
            Self::Active { cleavage_pos, .. } => Some(ConstructSpan1::prefix_to(cleavage_pos)),
            Self::HostIncompatibleLeader { raw_span, .. } => Some(raw_span),
            Self::Absent | Self::OrganelleTransitConflict { .. } | Self::CleavageBlocked { .. } => {
                None
            }
        }
    }
}

/// Checks whether `construct` retains `>= 60%` positional identity over WT Sec/SPI signal peptide
/// `1..=wt_sp_end` (`>= 15`) while introducing a von Heijne (1986) forbidden residue at `-1` (`P1`)
/// or `-3` (`P3`) that was NOT present in `wt` (`INV-W7-8`).
#[must_use]
pub(crate) fn detect_wt_anchored_spase_i_cleavage_block(
    wt_residues: &[Residue],
    construct_residues: &[Residue],
    wt_sp_end: u16,
) -> Option<(
    ConstructPos1,
    Residue,
    pvault_core::biophysics::SpCleavageBlockSlot,
)> {
    let end = usize::from(wt_sp_end);
    if end < 15 || wt_residues.len() < end || construct_residues.len() < end {
        return None;
    }
    if pvault_core::biophysics::detect_spase_i_cleavage_block_at(wt_residues, wt_sp_end).is_some() {
        return None;
    }
    let matches = wt_residues[..end]
        .iter()
        .zip(&construct_residues[..end])
        .filter(|(a, b)| a == b)
        .count();
    if matches.saturating_mul(100) < end.saturating_mul(60) {
        return None;
    }
    let (pos1, res, slot) =
        pvault_core::biophysics::detect_spase_i_cleavage_block_at(construct_residues, wt_sp_end)?;
    Some((ConstructPos1::new(pos1)?, res, slot))
}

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
    /// Returns `true` for any authoritative immunoglobulin / Ig-V/C1 chain.
    #[cfg(test)]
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

/// Minimum retained predicted signal-peptide length (aa) after clamping against `.pdom` / 3D
/// disulfide starts (`von Heijne 1986`, `Teufel 2022`, `INV-W1B-SP-CLAMP-1`).
const MIN_CLAMPED_PREDICTED_SP_LEN: u16 = 15;

/// Single-authority outcome of clamping a **predicted** (`SignalPeptideProvenance::Predicted`)
/// N-terminal signal peptide against `.pdom` domain starts and 3D structural disulfide bridges
/// (`von Heijne 1986`, `Teufel 2022`, `INV-W1B-SP-CLAMP-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum PredictedSpClampOutcome {
    Unchanged,
    Clamped {
        raw_cleavage_pos: ConstructPos1,
        new_cleavage_pos: ConstructPos1,
    },
    RetractedBelowMinLength {
        raw_cleavage_pos: ConstructPos1,
    },
}

/// Computes the domain- and 3D-disulfide-safe clamp outcome for a predicted signal-peptide
/// cleavage position starting at 1-based `sp_start1` (`1` for native leading SPs, `tag_end + 1`
/// for `MisorderedBehindTag` SPs; `INV-W1B-SP-CLAMP-1`, `INV-W11-SP-POSTERIOR-SSOT-2`).
///
/// Upstream `.pdom` spans (`dom.span.end_1based() < sp_start1`) and upstream 3D disulfide anchors
/// (`anchor.core_start_pos() < sp_start1`) are ignored so an upstream N-terminal fusion domain
/// never collapses a downstream `MisorderedBehindTag` SP. Both clamped and raw post-tag spans
/// shorter than `MIN_CLAMPED_PREDICTED_SP_LEN` (`15 aa`) are unconditionally retracted.
#[must_use]
pub(crate) fn evaluate_predicted_sp_clamp(
    sp_start1: u16,
    raw_cleavage_pos: ConstructPos1,
    seq_len: u16,
    pdom_spans: &[LabeledDomainSpan],
    anchors: &[ProtectedCoreAnchor],
) -> PredictedSpClampOutcome {
    let sp_start = sp_start1.max(1);
    let raw_end = raw_cleavage_pos.get();
    let mut max_sp_end = u16::MAX;
    for dom in pdom_spans {
        if dom.span.end_1based() < sp_start {
            continue;
        }
        if dom.span.start_1based() <= sp_start && dom.span.end_1based() >= seq_len {
            continue;
        }
        max_sp_end = max_sp_end.min(dom.span.start_1based().saturating_sub(1));
    }
    for anchor in anchors {
        if anchor.kind == CoreAnchorKind::DisulfideBridge && anchor.core_start_pos() >= sp_start {
            max_sp_end = max_sp_end.min(anchor.core_start_pos().saturating_sub(3));
        }
    }
    let effective_end = raw_end.min(max_sp_end);
    let effective_len = effective_end.saturating_sub(sp_start.saturating_sub(1));
    if effective_len < MIN_CLAMPED_PREDICTED_SP_LEN {
        return PredictedSpClampOutcome::RetractedBelowMinLength { raw_cleavage_pos };
    }
    if raw_end <= max_sp_end {
        return PredictedSpClampOutcome::Unchanged;
    }
    match ConstructPos1::new(max_sp_end) {
        Some(new_cleavage_pos) => PredictedSpClampOutcome::Clamped {
            raw_cleavage_pos,
            new_cleavage_pos,
        },
        None => PredictedSpClampOutcome::RetractedBelowMinLength { raw_cleavage_pos },
    }
}

/// Reconciles internal read-only `topology` in-place after clamping a predicted N-terminal or
/// `MisorderedBehindTag` SP (`INV-W1B-SP-CLAMP-1`, `INV-W11-SP-POSTERIOR-SSOT-2`).
pub(crate) fn apply_predicted_sp_clamp_to_topology(
    topology: &mut SolubleCoreCropDto,
    clamp: PredictedSpClampOutcome,
    construct_slice: PolypeptideSlice<'_>,
) {
    let seq_len_u16 = u16::try_from(construct_slice.len()).unwrap_or(u16::MAX);
    if seq_len_u16 == 0 {
        return;
    }
    match clamp {
        PredictedSpClampOutcome::Unchanged => {}
        PredictedSpClampOutcome::Clamped {
            new_cleavage_pos, ..
        } => {
            let new_end = new_cleavage_pos.get();
            topology.signal_peptide_cleavage_pos = Some(new_cleavage_pos);
            topology.topology_spans.retain_mut(|sp| {
                if sp.kind != TopologySpanKind::SignalPeptide {
                    return true;
                }
                let start = sp.span.start_1based();
                if start > new_end {
                    return false;
                }
                if let Some(clamped_sp) = ConstructSpan1::from_raw_1based(start, new_end) {
                    sp.span = clamped_sp;
                    sp.peak_score = f32::from(u16::try_from(clamped_sp.len()).unwrap_or(u16::MAX));
                }
                true
            });
        }
        PredictedSpClampOutcome::RetractedBelowMinLength { .. } => {
            topology.signal_peptide_cleavage_pos = None;
            topology
                .topology_spans
                .retain(|sp| sp.kind != TopologySpanKind::SignalPeptide);
        }
    }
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

        for vesicle in ["Vacuole", "Endosome", "Exosome", "ER", "Lumen"] {
            let f = mk(&["Cytoplasm", "Cell membrane", vesicle]);
            assert!(
                !f.is_peripheral_inner_leaflet_cytosolic(false, Some(0)),
                "{vesicle} must disqualify peripheral inner-leaflet cytosolic"
            );
        }

        // INV-MULTIMER-COMPARTMENT-CONSISTENCY: ER_SHORT_TOKEN ("ER", "er_golgi") and LUMEN
        // ("Lumen") MUST participate in MEMBRANE_OR_SECRETORY_ORGANELLE_MASK so single tokens
        // classify as MembraneOrSecretoryOrganelle and ["Cytoplasm", "ER"/"Lumen"] NEVER
        // misclassifies as PureCytoplasmic.
        for mem_tok in ["ER", "er_golgi", "Lumen", "ER lumen"] {
            assert_eq!(
                CompartmentHintClass::from_flags(mk(&[mem_tok])),
                CompartmentHintClass::MembraneOrSecretoryOrganelle,
                "{mem_tok} alone must classify as MembraneOrSecretoryOrganelle"
            );
            assert_eq!(
                CompartmentHintClass::from_flags(mk(&["Cytoplasm", mem_tok])),
                CompartmentHintClass::MixedOrUnknown,
                "[\"Cytoplasm\", \"{mem_tok}\"] must classify as MixedOrUnknown, never PureCytoplasmic"
            );
        }
        assert_eq!(
            CompartmentHintClass::from_flags(mk(&["Cytoplasm"])),
            CompartmentHintClass::PureCytoplasmic
        );
        assert_eq!(
            CompartmentHintClass::from_flags(mk(&["Secreted"])),
            CompartmentHintClass::PureExtracellular
        );
    }
}
