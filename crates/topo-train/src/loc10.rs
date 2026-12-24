//! `PVTSHD04` 10-Compartment Localization (`LOC10`), `DeepLoc` 2.1 Membrane Association
//! (`MemAssoc4`), & Cytosolic Solenoid Hard-Negative Mining (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`,
//! `INV-TOPO-V5-PARTIAL-SPTM-AND-HARDNEG-1`).
//!
//! Strictly enforces:
//! - `ECO:0000269` experimental-only evidence gating on `CC SUBCELLULAR LOCATION` statements,
//!   stripping `Note=...` free-text blocks, skipping non-canonical `[Isoform N>1]:` and viral/
//!   polyprotein sub-chain blocks, and ignoring `"Host ..."` effector clauses.
//! - Exact prokaryotic mapping (`{Cytoplasm -> Cytoplasm, Cell/Inner/Outer membrane -> CellMembrane,
//!   Secreted -> Extracellular}`), excluding ambiguous `Periplasm`-only chains from `LOC10`.
//! - Exact `6 × 10` `LOC10_TAX_MASK` enforcement per [`LineageTax6`].
//! - Zero-copy `PVDOM23` (`.pdom`) solenoid family matching (`HEAT`/`ARM`/`ANK`/`TPR`/`WD40`)
//!   against `pfam_a.pvault` for hard-negative cytosolic solenoid mining.

use crate::types::{LineageTax6, loc10_bits, mem_assoc4_bits};
use crate::uniprot_tsv::{
    FtEvidenceTier, classify_ft_evidence, is_pure_gold269_soluble_negative,
    normalize_accession_stem,
};
use anyhow::{Context, Result, bail};
use pvault_core::types::{FamilyId, SeqId};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::pdom::DomainSidecarView;
use pvault_storage::reader::VaultReader;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::num::NonZeroU32;
use std::path::Path;

/// Minimum precursor length (`> 1,000 aa`) qualifying a pure cytosolic/nuclear chain as a
/// long-chain hard negative (`INV-TOPO-V5-PARTIAL-SPTM-AND-HARDNEG-1`).
pub const HARD_NEG_LONG_CYTOSOLIC_MIN_LEN: usize = 1_001;

/// Parsed `LOC10` + `MemAssoc4` supervision masks for a single protein.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Loc10Supervision {
    pub loc10_mask: u16,
    pub mem_assoc4_mask: u8,
}

impl Loc10Supervision {
    /// Returns `true` iff at least one `LOC10` compartment or `MemAssoc4` class is supervised.
    #[inline]
    #[must_use]
    pub const fn has_any(self) -> bool {
        self.loc10_mask != 0 || self.mem_assoc4_mask != 0
    }
}

/// One streamed row from `uniprot_loc10_eco269.tsv` (or compatible `UniProtKB` TSV).
#[derive(Clone, Debug)]
pub struct Loc10TsvRow {
    pub accession: String,
    pub entry_name: String,
    pub tax_id: u32,
    pub cc_subloc: String,
    pub transmem_col: String,
    pub lipid_col: String,
    pub signal_col: String,
    pub transit_col: String,
    pub keywords: String,
    pub inline_sequence: Option<String>,
}

impl Loc10TsvRow {
    /// Returns `true` iff this row qualifies as a strictly pure `ECO:0000269` cytosolic/nuclear
    /// globular negative (empty `FT TRANSMEM`/`SIGNAL`/`TRANSIT`/`LIPID` and passing
    /// [`is_pure_gold269_soluble_negative`]).
    #[must_use]
    pub fn is_pure_cytosolic_nuclear(&self) -> bool {
        self.transmem_col.trim().is_empty()
            && self.signal_col.trim().is_empty()
            && self.transit_col.trim().is_empty()
            && self.lipid_col.trim().is_empty()
            && is_pure_gold269_soluble_negative(&self.cc_subloc, &self.keywords)
    }

    /// Evaluates canonical `LOC10` + `MemAssoc4` supervision masks for this row under `lineage`.
    #[must_use]
    pub fn evaluate_supervision(&self, lineage: LineageTax6) -> Loc10Supervision {
        parse_loc10_and_mem_assoc4(
            &self.cc_subloc,
            &self.transmem_col,
            &self.lipid_col,
            &self.keywords,
            lineage,
        )
    }
}

/// Splits a `UniProtKB` `Subcellular location [CC]` field into canonical-isoform-1 location
/// statements with `Note=...` free-text removed.
fn extract_canonical_subloc_sentences(cc_subloc: &str) -> Vec<&str> {
    let mut sentences = Vec::new();
    for raw_block in cc_subloc.split("SUBCELLULAR LOCATION:") {
        let trimmed = raw_block.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Handle isoform or polyprotein sub-chain qualifiers `[Isoform 1]: ...` vs `[Isoform 2]: ...`.
        let body = if let Some(rest) = trimmed.strip_prefix('[') {
            let Some((tag, after)) = rest.split_once("]:") else {
                continue;
            };
            if !tag.trim().eq_ignore_ascii_case("isoform 1") {
                continue;
            }
            after.trim()
        } else {
            trimmed
        };
        // Strip free-text `Note=...` commentary so conditional/negated mentions never pollute labels.
        let body_no_note = body
            .split("Note=")
            .next()
            .unwrap_or(body)
            .trim()
            .trim_end_matches(';');
        // Split sentences on `.` occurring outside `{...}` evidence blocks.
        let mut depth = 0usize;
        let mut start = 0usize;
        for (idx, ch) in body_no_note.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => depth = depth.saturating_sub(1),
                '.' if depth == 0 => {
                    let s = body_no_note[start..idx].trim();
                    if !s.is_empty() {
                        sentences.push(s);
                    }
                    start = idx + 1;
                }
                _ => {}
            }
        }
        let tail = body_no_note[start..].trim();
        if !tail.is_empty() {
            sentences.push(tail);
        }
    }
    sentences
}

/// Strips `{...}` evidence annotations from a location phrase and lowercases it.
fn strip_evidence_braces_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut depth = 0usize;
    for ch in s.chars() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(ch.to_ascii_lowercase()),
            _ => {}
        }
    }
    out.trim().to_owned()
}

/// Maps a single cleaned eukaryotic/unknown location phrase (the semicolon-part-0 location term,
/// NOT topology/orientation qualifiers) to its `LOC10` bitmask.
fn map_eukaryotic_location_phrase(loc_lower: &str) -> u16 {
    if loc_lower.is_empty() || loc_lower.starts_with("host ") || loc_lower.contains("host ") {
        return 0;
    }
    // Check specific organelle terms before generic cytoplasm/membrane substrings.
    if loc_lower.contains("chloroplast")
        || loc_lower.contains("plastid")
        || loc_lower.contains("thylakoid")
        || loc_lower.contains("amyloplast")
        || loc_lower.contains("chromoplast")
        || loc_lower.contains("leucoplast")
        || loc_lower.contains("apicoplast")
        || loc_lower.contains("cyanelle")
    {
        return loc10_bits::PLASTID;
    }
    if loc_lower.contains("mitochondri") {
        return loc10_bits::MITOCHONDRION;
    }
    if loc_lower.contains("er-golgi intermediate") {
        return loc10_bits::ER | loc10_bits::GOLGI;
    }
    if loc_lower.contains("endoplasmic reticulum") || loc_lower.contains("sarcoplasmic reticulum") {
        return loc10_bits::ER;
    }
    if loc_lower.contains("golgi") {
        return loc10_bits::GOLGI;
    }
    if loc_lower.contains("peroxisom")
        || loc_lower.contains("glyoxysom")
        || loc_lower.contains("glycosom")
    {
        return loc10_bits::PEROXISOME;
    }
    if loc_lower.contains("lysosom")
        || loc_lower.contains("vacuol")
        || loc_lower.contains("tonoplast")
        || loc_lower.contains("autophagolysosom")
    {
        return loc10_bits::LYSOSOME_VACUOLE;
    }
    if (loc_lower.contains("nucleus")
        || loc_lower.contains("nucleoplasm")
        || loc_lower.contains("nucleolus")
        || loc_lower.contains("nuclear ")
        || loc_lower.contains("chromosome")
        || loc_lower.contains("chromatin")
        || loc_lower.contains("centromere")
        || loc_lower.contains("kinetochore")
        || loc_lower.contains("telomere")
        || loc_lower.contains("pml body")
        || loc_lower.contains("cajal body"))
        && !loc_lower.contains("perinuclear")
    {
        return loc10_bits::NUCLEUS;
    }
    if loc_lower.contains("cell membrane")
        || loc_lower.contains("plasma membrane")
        || loc_lower.contains("sarcolemma")
        || loc_lower.contains("cell surface")
        || loc_lower.contains("cell inner membrane")
        || loc_lower.contains("cell outer membrane")
        || loc_lower.contains("cell envelope")
    {
        return loc10_bits::CELL_MEMBRANE;
    }
    if loc_lower.contains("secreted") || loc_lower.contains("extracellular") {
        return loc10_bits::EXTRACELLULAR;
    }
    if (loc_lower.contains("cytoplasm")
        || loc_lower.contains("cytosol")
        || loc_lower.contains("cytoskeleton")
        || loc_lower.contains("centrosome")
        || loc_lower.contains("centriole")
        || loc_lower.contains("spindle")
        || loc_lower.contains("microtubule")
        || loc_lower.contains("myofibril")
        || loc_lower.contains("sarcomere")
        || loc_lower.contains("p-body")
        || loc_lower.contains("stress granule")
        || loc_lower.contains("ribosome"))
        && !loc_lower.contains("cytoplasmic vesicle")
        && !loc_lower.contains("cytoplasmic side")
    {
        return loc10_bits::CYTOPLASM;
    }
    0
}

/// Maps a single cleaned prokaryotic location phrase strictly per
/// `INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`:
/// `{Cytoplasm -> Cytoplasm, Cell/Inner/Outer membrane -> CellMembrane, Secreted -> Extracellular}`,
/// excluding ambiguous `Periplasm`-only chains (`0`).
fn map_prokaryotic_location_phrase(loc_lower: &str) -> u16 {
    if loc_lower.is_empty() || loc_lower.starts_with("host ") || loc_lower.contains("host ") {
        return 0;
    }
    // Ambiguous periplasm-only statements map to 0 (excluded from LOC10 supervision).
    if loc_lower.contains("periplasm") && !loc_lower.contains("membrane") {
        return 0;
    }
    if loc_lower.contains("cell membrane")
        || loc_lower.contains("cell inner membrane")
        || loc_lower.contains("cell outer membrane")
        || loc_lower.contains("inner membrane")
        || loc_lower.contains("outer membrane")
        || loc_lower.contains("plasma membrane")
    {
        return loc10_bits::CELL_MEMBRANE;
    }
    if loc_lower.contains("secreted") || loc_lower.contains("extracellular") {
        return loc10_bits::EXTRACELLULAR;
    }
    if (loc_lower.contains("cytoplasm")
        || loc_lower.contains("cytosol")
        || loc_lower.contains("nucleoid"))
        && !loc_lower.contains("cytoplasmic side")
    {
        return loc10_bits::CYTOPLASM;
    }
    0
}

fn location_phrase_is_membrane(loc_lower: &str) -> bool {
    loc_lower.contains("membrane")
        || loc_lower.contains("envelope")
        || loc_lower.contains("tonoplast")
        || loc_lower.contains("sarcolemma")
        || loc_lower.contains("cell surface")
        || loc_lower.contains("cell junction")
        || loc_lower.contains("lipid droplet")
}

fn has_gold_or_curated_membrane_lipid_ft(lipid_col: &str) -> bool {
    if lipid_col.trim().is_empty() {
        return false;
    }
    for chunk in lipid_col.split("LIPID ") {
        let trimmed = chunk.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tier = classify_ft_evidence(trimmed);
        if !matches!(tier, FtEvidenceTier::Gold269 | FtEvidenceTier::Curated305) {
            continue;
        }
        let low = trimmed.to_ascii_lowercase();
        if low.contains("gpi-anchor")
            || low.contains("palmitate")
            || low.contains("palmitoyl")
            || low.contains("myristate")
            || low.contains("myristoyl")
            || low.contains("farnesyl")
            || low.contains("geranylgeranyl")
            || low.contains("diacylglycerol cysteine")
            || low.contains("prenyl")
        {
            return true;
        }
    }
    false
}

fn has_any_membrane_lipid_ft(lipid_col: &str) -> bool {
    let low = lipid_col.to_ascii_lowercase();
    low.contains("gpi-anchor")
        || low.contains("palmitate")
        || low.contains("palmitoyl")
        || low.contains("myristate")
        || low.contains("myristoyl")
        || low.contains("farnesyl")
        || low.contains("geranylgeranyl")
        || low.contains("diacylglycerol cysteine")
        || low.contains("prenyl")
}

fn has_gold_or_curated_transmem_ft(transmem_col: &str) -> bool {
    if transmem_col.trim().is_empty() {
        return false;
    }
    for chunk in transmem_col.split("TRANSMEM ") {
        let trimmed = chunk.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(
            classify_ft_evidence(trimmed),
            FtEvidenceTier::Gold269 | FtEvidenceTier::Curated305
        ) {
            return true;
        }
    }
    false
}

/// Parses `ECO:0000269`-backed `LOC10` + `DeepLoc` 2.1 `MemAssoc4` supervision masks from a
/// `UniProtKB` row, enforcing the exact prokaryotic mapping and `6 × 10` `LOC10_TAX_MASK`
/// (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`).
#[must_use]
pub fn parse_loc10_and_mem_assoc4(
    cc_subloc: &str,
    transmem_col: &str,
    lipid_col: &str,
    keywords: &str,
    lineage: LineageTax6,
) -> Loc10Supervision {
    let is_prok = lineage.coarse_taxonomy().is_prokaryote();
    let mut loc10_mask = 0u16;
    let mut mem_assoc4_mask = 0u8;
    let mut saw_soluble_sentence = false;
    let mut saw_membrane_sentence = false;

    for sentence in extract_canonical_subloc_sentences(cc_subloc) {
        let mut parts = sentence.split(';');
        let Some(loc_part) = parts.next() else {
            continue;
        };
        // Strict ECO:0000269 evidence gate on the location statement itself.
        if !loc_part.contains("ECO:0000269") {
            continue;
        }
        let loc_lower = strip_evidence_braces_lower(loc_part);
        let mapped_loc = if is_prok {
            map_prokaryotic_location_phrase(&loc_lower)
        } else {
            map_eukaryotic_location_phrase(&loc_lower)
        };
        loc10_mask |= mapped_loc;

        let is_mem_loc = location_phrase_is_membrane(&loc_lower);
        if is_mem_loc {
            saw_membrane_sentence = true;
        }
        let mut sentence_mem_assoc = 0u8;
        for qual in parts {
            let qual_lower = strip_evidence_braces_lower(qual);
            if qual_lower.contains("single-pass")
                || qual_lower.contains("multi-pass")
                || qual_lower.contains("transmembrane")
            {
                sentence_mem_assoc |= mem_assoc4_bits::TRANSMEMBRANE;
            }
            if qual_lower.contains("peripheral membrane") {
                sentence_mem_assoc |= mem_assoc4_bits::PERIPHERAL;
            }
            if qual_lower.contains("lipid-anchor") || qual_lower.contains("gpi-anchor") {
                sentence_mem_assoc |= mem_assoc4_bits::LIPID_ANCHORED;
            }
        }
        mem_assoc4_mask |= sentence_mem_assoc;
        if mapped_loc != 0 && !is_mem_loc && sentence_mem_assoc == 0 {
            saw_soluble_sentence = true;
        }
    }

    // Apply exact 6×10 LOC10_TAX_MASK fail-closed.
    loc10_mask &= loc10_bits::tax_mask(lineage);

    // Augment MemAssoc4 with curated/experimental FT TRANSMEM & FT LIPID anchors.
    let has_any_tm_ft = !transmem_col.trim().is_empty();
    let has_any_lipid = has_any_membrane_lipid_ft(lipid_col);
    if has_gold_or_curated_transmem_ft(transmem_col) || (saw_membrane_sentence && has_any_tm_ft) {
        mem_assoc4_mask |= mem_assoc4_bits::TRANSMEMBRANE;
    }
    if has_gold_or_curated_membrane_lipid_ft(lipid_col) {
        mem_assoc4_mask |= mem_assoc4_bits::LIPID_ANCHORED;
    }

    let kw_lower = keywords.to_ascii_lowercase();
    let kw_has_tm_or_lipid = kw_lower.contains("transmembrane")
        || kw_lower.contains("gpi-anchor")
        || kw_lower.contains("lipoprotein");

    // Emit `Soluble` when an explicit non-membrane ECO:0000269 compartment statement exists and
    // the protein is NOT transmembrane-anchored (allowing DeepLoc 2.1 multi-label Soluble + Peripheral).
    if saw_soluble_sentence
        && (mem_assoc4_mask & mem_assoc4_bits::TRANSMEMBRANE) == 0
        && !has_any_tm_ft
        && !has_any_lipid
        && !kw_has_tm_or_lipid
    {
        mem_assoc4_mask |= mem_assoc4_bits::SOLUBLE;
    }

    Loc10Supervision {
        loc10_mask: loc10_mask & loc10_bits::VALID_MASK,
        mem_assoc4_mask: mem_assoc4_mask & mem_assoc4_bits::VALID_MASK,
    }
}

fn header_column_map(header_line: &str) -> HashMap<String, usize> {
    header_line
        .split('\t')
        .enumerate()
        .map(|(idx, col)| (col.trim().to_ascii_lowercase(), idx))
        .collect()
}

fn col_str<'a>(cols: &[&'a str], map: &HashMap<String, usize>, name: &str) -> &'a str {
    map.get(name)
        .and_then(|&idx| cols.get(idx))
        .copied()
        .unwrap_or("")
        .trim()
}

/// Streams a `UniProtKB` `LOC10` + `MemAssoc4` TSV (`uniprot_loc10_eco269.tsv`) into structured
/// [`Loc10TsvRow`] records.
pub fn parse_uniprot_loc10_tsv(path: &Path) -> Result<Vec<Loc10TsvRow>> {
    let file =
        File::open(path).with_context(|| format!("Failed to open LOC10 TSV {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut header = String::new();
    if reader.read_line(&mut header)? == 0 {
        bail!("LOC10 TSV {} is empty", path.display());
    }
    let col_map = header_column_map(&header);
    if !col_map.contains_key("entry") || !col_map.contains_key("subcellular location [cc]") {
        bail!(
            "LOC10 TSV {} missing required 'Entry' or 'Subcellular location [CC]' column",
            path.display()
        );
    }

    let mut out = Vec::new();
    let mut line = String::new();
    while reader.read_line(&mut line)? > 0 {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            line.clear();
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        let entry = col_str(&cols, &col_map, "entry");
        if entry.is_empty() {
            line.clear();
            continue;
        }
        let seq_raw = col_str(&cols, &col_map, "sequence");
        out.push(Loc10TsvRow {
            accession: normalize_accession_stem(entry),
            entry_name: col_str(&cols, &col_map, "entry name").to_owned(),
            tax_id: col_str(&cols, &col_map, "organism (id)")
                .parse::<u32>()
                .unwrap_or(0),
            cc_subloc: col_str(&cols, &col_map, "subcellular location [cc]").to_owned(),
            transmem_col: col_str(&cols, &col_map, "transmembrane").to_owned(),
            lipid_col: col_str(&cols, &col_map, "lipidation").to_owned(),
            signal_col: col_str(&cols, &col_map, "signal peptide").to_owned(),
            transit_col: col_str(&cols, &col_map, "transit peptide").to_owned(),
            keywords: col_str(&cols, &col_map, "keywords").to_owned(),
            inline_sequence: (!seq_raw.is_empty()).then(|| seq_raw.to_owned()),
        });
        line.clear();
    }
    Ok(out)
}

/// Canonical Pfam clans encoding α-solenoid (`HEAT`/`ARM`/`TPR`/`PPR`/`Sel1`), ankyrin (`ANK`),
/// and β-propeller (`WD40`) repeat proteins prone to false-positive TM helix calls
/// (`INV-TOPO-V5-PARTIAL-SPTM-AND-HARDNEG-1`).
const SOLENOID_PFAM_CLANS: [&str; 3] = [
    "CL0020", // TPR clan (HEAT, Arm, TPR_*, PPR, Sel1, Importin, Cnd1)
    "CL0465", // Ank clan (Ank, Ank_2..5)
    "CL0186", // Beta_propeller clan (WD40, Kelch, etc.)
];

/// Zero-copy `PVDOM23` solenoid family matcher operating directly over `pfam_a.pvault` +
/// `pfam_a.pdom` (`DomainSidecarView`) and optional `Pfam-A.clans.tsv.gz`.
pub struct SolenoidPfamMatcher {
    pfam_reader: VaultReader<LocalMmapStorage>,
    solenoid_family_ids: HashSet<u32>,
}

impl SolenoidPfamMatcher {
    /// Opens `pfam_a.pvault` (attaching its `PVDOM23` `.pdom` sidecar automatically) and indexes
    /// all `HEAT`/`ARM`/`ANK`/`TPR`/`WD40` solenoid `FamilyId`s.
    pub fn open(pfam_vault: &Path, pfam_clans_tsv_gz: Option<&Path>) -> Result<Self> {
        let storage = LocalMmapStorage::open(pfam_vault)
            .with_context(|| format!("Failed to map Pfam-A vault {}", pfam_vault.display()))?;
        let pfam_reader = VaultReader::open(storage)
            .with_context(|| format!("Failed to open Pfam-A vault {}", pfam_vault.display()))?;
        let clan_pfam_accs = load_solenoid_pfam_accessions(pfam_clans_tsv_gz)?;
        let solenoid_family_ids = collect_solenoid_family_ids(&pfam_reader, &clan_pfam_accs);
        Ok(Self {
            pfam_reader,
            solenoid_family_ids,
        })
    }

    /// Number of indexed solenoid Pfam families (`HEAT`/`ARM`/`ANK`/`TPR`/`WD40`).
    #[must_use]
    pub fn solenoid_family_count(&self) -> usize {
        self.solenoid_family_ids.len()
    }

    /// Returns `true` iff `acc_stem` has at least one solenoid Pfam domain locus in `PVDOM23`.
    #[must_use]
    pub fn has_solenoid_domain(&self, acc_stem: &str) -> bool {
        if self.solenoid_family_ids.is_empty() {
            return false;
        }
        let Some(dv) = self.pfam_reader.domain_sidecar() else {
            return false;
        };
        let meta = self.pfam_reader.metadata();
        if let Some(exact) = meta.lookup_accession(acc_stem)
            && seq_has_solenoid_locus(&dv, exact, &self.solenoid_family_ids)
        {
            return true;
        }
        let limit = NonZeroU32::new(8).unwrap_or(NonZeroU32::MIN);
        for (sid, _) in meta.lookup_accession_stem_fast(acc_stem, limit) {
            if seq_has_solenoid_locus(&dv, sid, &self.solenoid_family_ids) {
                return true;
            }
        }
        false
    }
}

fn seq_has_solenoid_locus(
    dv: &DomainSidecarView<'_>,
    sid: SeqId,
    solenoid_family_ids: &HashSet<u32>,
) -> bool {
    let Some(prot_id) = dv.protein_id_for_seq(sid) else {
        return false;
    };
    dv.protein_loci(prot_id)
        .iter()
        .any(|locus| solenoid_family_ids.contains(&locus.family_id))
}

fn load_solenoid_pfam_accessions(pfam_clans_tsv_gz: Option<&Path>) -> Result<HashSet<String>> {
    let mut accs = HashSet::new();
    let Some(path) = pfam_clans_tsv_gz else {
        return Ok(accs);
    };
    let file = File::open(path)
        .with_context(|| format!("Failed to open Pfam clans file {}", path.display()))?;
    let is_gz = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));
    let reader: Box<dyn BufRead> = if is_gz {
        Box::new(BufReader::new(flate2::read::GzDecoder::new(file)))
    } else {
        Box::new(BufReader::new(file))
    };
    for line in reader.lines() {
        let line = line?;
        let mut parts = line.split('\t');
        let Some(pfam_acc) = parts.next() else {
            continue;
        };
        let clan_acc = parts.next().unwrap_or("");
        let _clan_name = parts.next().unwrap_or("");
        let pfam_id = parts.next().unwrap_or("");
        if SOLENOID_PFAM_CLANS.contains(&clan_acc) || is_solenoid_family_name(pfam_id) {
            accs.insert(pfam_acc.trim().split('.').next().unwrap_or("").to_owned());
        }
    }
    Ok(accs)
}

fn collect_solenoid_family_ids(
    pfam_reader: &VaultReader<LocalMmapStorage>,
    clan_pfam_accs: &HashSet<String>,
) -> HashSet<u32> {
    let mut ids = HashSet::new();
    let Some(dv) = pfam_reader.domain_sidecar() else {
        return ids;
    };
    let num_fams = dv.directory().num_families;
    for raw_fid in 1..=num_fams {
        let Some(fid) = FamilyId::new(raw_fid) else {
            continue;
        };
        let Some(name) = pfam_reader.metadata().family_name(fid) else {
            continue;
        };
        let acc_stem = name.split('.').next().unwrap_or(name);
        if clan_pfam_accs.contains(acc_stem) || is_solenoid_family_name(name) {
            ids.insert(raw_fid);
        }
    }
    ids
}

fn is_solenoid_family_name(name: &str) -> bool {
    let up = name.to_ascii_uppercase();
    up == "HEAT"
        || up.starts_with("HEAT_")
        || up == "ARM"
        || up.starts_with("ARM_")
        || up == "ANK"
        || up.starts_with("ANK_")
        || up == "TPR"
        || up.starts_with("TPR_")
        || up == "WD40"
        || up.starts_with("WD40_")
        || up == "PPR"
        || up.starts_with("PPR_")
        || up == "SEL1"
        || up.starts_with("SEL1_")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prokaryotic_mapping_excludes_periplasm_only_and_clears_organelles() {
        let peri_only = parse_loc10_and_mem_assoc4(
            "SUBCELLULAR LOCATION: Periplasm {ECO:0000269|PubMed:12345}.",
            "",
            "",
            "Periplasm",
            LineageTax6::BacGramNeg,
        );
        assert_eq!(peri_only.loc10_mask, 0);

        let omp = parse_loc10_and_mem_assoc4(
            "SUBCELLULAR LOCATION: Cell outer membrane {ECO:0000269|PubMed:12345}; Multi-pass membrane protein {ECO:0000269|PubMed:12345}.",
            "TRANSMEM 10..20; /note=\"Beta stranded\"; /evidence=\"ECO:0000269\"",
            "",
            "Transmembrane;Transmembrane beta strand",
            LineageTax6::BacGramNeg,
        );
        assert_eq!(omp.loc10_mask, loc10_bits::CELL_MEMBRANE);
        assert_eq!(omp.mem_assoc4_mask, mem_assoc4_bits::TRANSMEMBRANE);

        let cyto = parse_loc10_and_mem_assoc4(
            "SUBCELLULAR LOCATION: Cytoplasm {ECO:0000269|PubMed:12345}.",
            "",
            "",
            "Cytoplasm",
            LineageTax6::BacGramPos,
        );
        assert_eq!(cyto.loc10_mask, loc10_bits::CYTOPLASM);
        assert_eq!(cyto.mem_assoc4_mask, mem_assoc4_bits::SOLUBLE);
    }

    #[test]
    fn eukaryotic_orientation_side_and_notes_do_not_leak_false_compartments() {
        let periph = parse_loc10_and_mem_assoc4(
            "SUBCELLULAR LOCATION: Cell membrane {ECO:0000269|PubMed:1}; Peripheral membrane protein {ECO:0000269|PubMed:1}; Cytoplasmic side {ECO:0000269|PubMed:1}. Note=Does not localize to the nucleus {ECO:0000269|PubMed:1}.",
            "",
            "",
            "Cell membrane;Membrane",
            LineageTax6::EukNonPlastid,
        );
        assert_eq!(periph.loc10_mask, loc10_bits::CELL_MEMBRANE);
        assert_eq!(periph.mem_assoc4_mask, mem_assoc4_bits::PERIPHERAL);

        // Dual soluble + peripheral localization (DeepLoc 2.1 multi-label).
        let dual = parse_loc10_and_mem_assoc4(
            "SUBCELLULAR LOCATION: Cytoplasm, cytosol {ECO:0000269|PubMed:1}. Cell membrane {ECO:0000269|PubMed:1}; Peripheral membrane protein {ECO:0000269|PubMed:1}.",
            "",
            "",
            "Cytoplasm;Membrane",
            LineageTax6::EukNonPlastid,
        );
        assert_eq!(
            dual.loc10_mask,
            loc10_bits::CYTOPLASM | loc10_bits::CELL_MEMBRANE
        );
        assert_eq!(
            dual.mem_assoc4_mask,
            mem_assoc4_bits::SOLUBLE | mem_assoc4_bits::PERIPHERAL
        );
    }

    #[test]
    fn non_plastid_eukaryote_masks_out_plastid_and_skips_isoform2_and_host() {
        let masked = parse_loc10_and_mem_assoc4(
            "SUBCELLULAR LOCATION: [Isoform 1]: Plastid {ECO:0000269|PubMed:1}. Mitochondrion {ECO:0000269|PubMed:1}.; SUBCELLULAR LOCATION: [Isoform 2]: Nucleus {ECO:0000269|PubMed:1}.",
            "",
            "",
            "Mitochondrion",
            LineageTax6::EukNonPlastid,
        );
        assert_eq!(masked.loc10_mask, loc10_bits::MITOCHONDRION);

        let effector = parse_loc10_and_mem_assoc4(
            "SUBCELLULAR LOCATION: Secreted {ECO:0000269|PubMed:1}. Host cytoplasm {ECO:0000269|PubMed:1}.",
            "",
            "",
            "Secreted",
            LineageTax6::BacGramNeg,
        );
        assert_eq!(effector.loc10_mask, loc10_bits::EXTRACELLULAR);
    }
}
