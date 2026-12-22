//! Streaming `UniProtKB` / Swiss-Prot TSV & Feature-Table (`FT`) parser with canonical isoform-1
//! coordinate safety, strict `ECO` evidence tiering, lipobox/Tat motif verification, and pure
//! `ECO:0000269` `Globular` negative filtering (`pvault_topo_train::uniprot_tsv`).

use crate::types::EvidenceAdmissionPolicy;
use anyhow::{Context, Result, bail};
use pvault_core::types::Residue;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Evidence tier of a single parsed `UniProtKB` `FT` annotation (`INV-TOPO-V4-CLEAN-LABELS-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FtEvidenceTier {
    /// Contains `ECO:0000269` experimental published evidence.
    Gold269 = 0,
    /// Contains `ECO:0000305` curator inference from experimental evidence.
    Curated305 = 1,
    /// Non-rule similarity, legacy unannotated (`NO_ECO`), or combinatorial (`250`/`303`/`312`/`7744`).
    SimilarityOrLegacy = 2,
    /// Exclusively automatic rule evidence (`ECO:0000255`, `ECO:0000256`, or `ECO:0000259`).
    RuleOnly = 3,
}

const _: () = assert!(core::mem::size_of::<FtEvidenceTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<FtEvidenceTier>>() == 1);

impl FtEvidenceTier {
    /// Returns `true` iff this FT evidence tier is directly admitted (without motif/MemProtMD
    /// rescue) under `policy`.
    #[inline]
    #[must_use]
    pub const fn is_admitted_under(self, policy: EvidenceAdmissionPolicy) -> bool {
        match policy {
            EvidenceAdmissionPolicy::StrictV4 => {
                matches!(self, Self::Gold269 | Self::Curated305)
            }
            EvidenceAdmissionPolicy::LegacyV2 => !matches!(self, Self::RuleOnly),
        }
    }

    /// Returns `true` iff this tier is strictly experimental `Gold269` or curator-inferred `Curated305`.
    #[inline]
    #[must_use]
    pub const fn is_strict_v4(self) -> bool {
        matches!(self, Self::Gold269 | Self::Curated305)
    }
}

/// Parsed signal-peptide kind from `FT SIGNAL`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SignalKind {
    SecSpi = 0,
    Tat = 1,
}

/// Parsed transit-peptide organelle class from `FT TRANSIT`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TransitKind {
    Mtp = 0,
    Ctp = 1,
    DualMitoChloro = 2,
    OtherOrganelle = 3,
}

/// Parsed transmembrane secondary-structure kind from `FT TRANSMEM`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TransmemKind {
    AlphaHelical = 0,
    BetaStranded = 1,
}

/// Parsed compartment side from `FT TOPO_DOM`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TopoDomSide {
    Inside = 0,
    Outside = 1,
    Periplasmic = 2,
}

/// Parsed `FT SIGNAL` feature on canonical isoform 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedSignalFt {
    /// 1-based inclusive end residue (`None` when uncertain `1..?`).
    pub end_1based: Option<u16>,
    pub kind: SignalKind,
    pub evidence: FtEvidenceTier,
    pub not_cleaved: bool,
}

/// Parsed `FT TRANSIT` feature on canonical isoform 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedTransitFt {
    /// 1-based inclusive end residue (`None` when uncertain `1..?`).
    pub end_1based: Option<u16>,
    pub kind: TransitKind,
    pub evidence: FtEvidenceTier,
    pub not_cleaved: bool,
}

/// Parsed `FT TRANSMEM` span on canonical isoform 1.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ParsedTransmemFt {
    /// 1-based inclusive start residue.
    pub start_1based: u16,
    /// 1-based inclusive end residue.
    pub end_1based: u16,
    pub kind: TransmemKind,
    pub evidence: FtEvidenceTier,
}

/// Parsed `FT TOPO_DOM` span on canonical isoform 1.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ParsedTopoDomFt {
    /// 1-based inclusive start residue.
    pub start_1based: u16,
    /// 1-based inclusive end residue.
    pub end_1based: u16,
    pub side: TopoDomSide,
    pub evidence: FtEvidenceTier,
}

/// Parsed `FT INTRAMEM` re-entrant span on canonical isoform 1.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ParsedIntramemFt {
    pub start_1based: u16,
    pub end_1based: u16,
    pub evidence: FtEvidenceTier,
}

/// Parsed `FT LIPID` cysteine acylation site on canonical isoform 1.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ParsedLipidCysFt {
    /// 1-based residue index of the lipidated cysteine.
    pub pos_1based: u16,
    pub evidence: FtEvidenceTier,
}

/// Closed 1-byte `UniProtKB` curation status (`Swiss-Prot` reviewed vs. `TrEMBL` unreviewed).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum UniProtEntryStatus {
    Reviewed = 1,
    Unreviewed = 2,
}

const _: () = assert!(core::mem::size_of::<UniProtEntryStatus>() == 1);
const _: () = assert!(core::mem::size_of::<Option<UniProtEntryStatus>>() == 1);

impl UniProtEntryStatus {
    /// Returns `true` iff this entry is manually reviewed in Swiss-Prot.
    #[inline]
    #[must_use]
    pub const fn is_reviewed(self) -> bool {
        matches!(self, Self::Reviewed)
    }
}

/// Normalized `UniProtKB` candidate row parsed from `sprot_sorting_tm.tsv` or supplemental TSVs.
#[derive(Clone, Debug)]
pub struct SortingTmCandidate {
    pub accession: String,
    pub entry_name: String,
    pub tax_id: u32,
    pub tsv_length: Option<u16>,
    /// Swiss-Prot reviewed vs. `TrEMBL` unreviewed curation status.
    pub review_status: UniProtEntryStatus,
    /// Optional inline amino acid sequence from `Sequence` column (fallback when unmapped in vaults
    /// AND `SeqHash64`-checked against vault sequences when both exist).
    pub inline_sequence: Option<String>,
    pub signals: Vec<ParsedSignalFt>,
    pub transits: Vec<ParsedTransitFt>,
    pub transmems: Vec<ParsedTransmemFt>,
    pub topo_doms: Vec<ParsedTopoDomFt>,
    pub intramems: Vec<ParsedIntramemFt>,
    pub lipid_cys: Vec<ParsedLipidCysFt>,
    pub has_lipoprotein_kw: bool,
    /// True iff `Keywords` contains `"Transmembrane beta strand"` (`KW-1134`).
    pub has_beta_omp_kw: bool,
    /// True iff `Subcellular location [CC]` mentions `"outer membrane"` or `Keywords` mentions
    /// `"Porin"` (`KW-0626`) / `"Transmembrane beta strand"` (`KW-1134`).
    pub has_outer_membrane_cc: bool,
}

/// Normalized pure `Globular` (`Gold269`) soluble negative candidate parsed from `sprot_soluble_pe1.tsv`.
#[derive(Clone, Debug)]
pub struct SolubleCandidate {
    pub accession: String,
    pub entry_name: String,
    pub tax_id: u32,
    pub tsv_length: Option<u16>,
    pub review_status: UniProtEntryStatus,
    pub inline_sequence: Option<String>,
    /// True iff tagged as a hydrophobic-domain (`Walker-A`/`Rossmann`/`Kinase`/`ZnF`/`HTH`) hard negative.
    pub is_hard_negative_domain: bool,
}

/// Summary counters produced while streaming Swiss-Prot candidate TSVs.
#[derive(Clone, Debug, Default)]
pub struct CandidateParseStats {
    pub sorting_rows_read: usize,
    pub soluble_rows_read: usize,
    pub skipped_impure_soluble_negative: usize,
    pub isoform_scoped_features_ignored: usize,
}

/// Normalizes any UniProt/UniRef/FASTA identifier to its uppercase canonical accession stem:
/// strips `sp|...|`, `tr|...|`, `UniRef100_`/`UniRef90_`/`UniRef50_`, pipe suffixes (`|...`),
/// whitespace, domain range `/s-e`, version `.v`, and isoform suffix `-N`.
#[must_use]
pub fn normalize_accession_stem(raw: &str) -> String {
    let trimmed = raw.trim().trim_start_matches('>');
    let token = trimmed.split_whitespace().next().unwrap_or("");
    let core = if let Some(rest) = token
        .strip_prefix("sp|")
        .or_else(|| token.strip_prefix("tr|"))
    {
        rest.split('|').next().unwrap_or(rest)
    } else {
        token.split('|').next().unwrap_or(token)
    };
    let no_uniref = core
        .strip_prefix("UniRef100_")
        .or_else(|| core.strip_prefix("UniRef90_"))
        .or_else(|| core.strip_prefix("UniRef50_"))
        .unwrap_or(core);
    let no_range = no_uniref.split('/').next().unwrap_or(no_uniref);
    let no_ver = no_range.split('.').next().unwrap_or(no_range);
    let no_iso = strip_isoform_suffix(no_ver);
    no_iso.to_ascii_uppercase()
}

/// Strips a trailing `UniProt` isoform (`-<digits>`) or AFDB tile (`-F<digits>`) suffix.
#[inline]
#[must_use]
fn strip_isoform_suffix(acc: &str) -> &str {
    if let Some((stem, tail)) = acc.rsplit_once('-') {
        let is_iso = !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit());
        let is_tile = tail
            .strip_prefix('F')
            .or_else(|| tail.strip_prefix('f'))
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
        if (is_iso || is_tile) && !stem.is_empty() {
            return stem;
        }
    }
    acc
}

/// Classifies the evidence tier across all `ECO:xxxxxxx` codes inside a single feature body.
#[must_use]
pub fn classify_ft_evidence(body: &str) -> FtEvidenceTier {
    let mut saw_any = false;
    let mut saw_gold = false;
    let mut saw_305 = false;
    let mut saw_non_rule = false;
    let bytes = body.as_bytes();
    let mut i = 0usize;
    while i + 11 <= bytes.len() {
        if &bytes[i..i + 4] == b"ECO:" && bytes[i + 4..i + 11].iter().all(u8::is_ascii_digit) {
            saw_any = true;
            let code = &bytes[i + 4..i + 11];
            if code == b"0000269" {
                saw_gold = true;
            } else if code == b"0000305" {
                saw_305 = true;
            } else if code != b"0000255" && code != b"0000256" && code != b"0000259" {
                saw_non_rule = true;
            }
            i += 11;
            continue;
        }
        i += 1;
    }
    if saw_gold {
        FtEvidenceTier::Gold269
    } else if saw_305 {
        FtEvidenceTier::Curated305
    } else if saw_non_rule || !saw_any {
        // Similarity (`ECO:0000250`), combinatorial (`7744`), or legacy unannotated (`NO_ECO`).
        FtEvidenceTier::SimilarityOrLegacy
    } else {
        FtEvidenceTier::RuleOnly
    }
}

/// Returns `true` iff a prokaryotic signal peptide satisfies exact `+1 Cys` lipobox verification:
/// `cleavage_pos_1based` is in `10..seq.len()`, `seq[cleavage_pos_1based] == C` (0-based `+1 Cys`),
/// and the `[-3, -2, -1]` lipobox positions match `[LVI][ASTVI][GAS]` (or `[LVIFM][ASTVIG][GAS]`
/// is strictly NOT relaxed beyond canonical `[LVI][ASTVI][GAS]|C`).
#[must_use]
pub fn matches_canonical_lipobox(seq: &[Residue], cleavage_pos_1based: u16) -> bool {
    let c_idx = usize::from(cleavage_pos_1based);
    if c_idx < 10 || c_idx >= seq.len() {
        return false;
    }
    if seq[c_idx] != Residue::C {
        return false;
    }
    let m3 = seq[c_idx - 3];
    let m2 = seq[c_idx - 2];
    let m1 = seq[c_idx - 1];
    matches!(m3, Residue::L | Residue::V | Residue::I)
        && matches!(
            m2,
            Residue::A | Residue::S | Residue::T | Residue::V | Residue::I
        )
        && matches!(m1, Residue::G | Residue::A | Residue::S)
}

/// Returns `true` iff the N-terminal signal region contains a conserved twin-arginine (`RR`) motif
/// (`0..min(cleavage_end, 45)`).
#[must_use]
pub fn has_twin_arginine_motif(seq: &[Residue], cleavage_end_1based: Option<u16>) -> bool {
    let end = cleavage_end_1based
        .map_or(45, usize::from)
        .min(seq.len())
        .min(60);
    if end < 2 {
        return false;
    }
    seq[..end]
        .windows(2)
        .any(|w| w[0] == Residue::R && w[1] == Residue::R)
}

/// Splits a semicolon-delimited `UniProt` FT column into individual feature chunks beginning with
/// `ft_key` (e.g., `"SIGNAL "`, `"TRANSMEM "`).
fn split_ft_entries<'a>(field: &'a str, ft_key: &str) -> Vec<&'a str> {
    let trimmed = field.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut starts = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = trimmed[pos..].find(ft_key) {
        let abs = pos + rel;
        let valid_boundary = abs == 0
            || trimmed[..abs]
                .bytes()
                .rev()
                .find(|b| !b.is_ascii_whitespace())
                == Some(b';');
        if valid_boundary {
            starts.push(abs);
        }
        pos = abs + ft_key.len();
    }
    let mut entries = Vec::with_capacity(starts.len());
    for (idx, &start) in starts.iter().enumerate() {
        let end = starts.get(idx + 1).copied().unwrap_or(trimmed.len());
        let chunk = trimmed[start..end].trim().trim_end_matches(';').trim();
        if !chunk.is_empty() {
            entries.push(chunk);
        }
    }
    entries
}

/// Extracts the coordinate token immediately following `ft_key` (`"1..24"`, `"1..?"`, `"16"`, or
/// isoform-scoped `"P15309-2:405..418"`). Returns `None` if isoform-scoped (`<ACC>-<N>:`).
fn parse_ft_coord_token(
    entry: &str,
    ft_key: &str,
    isoform_ignored: &mut usize,
) -> Option<(Option<u16>, Option<u16>)> {
    let rest = entry.strip_prefix(ft_key)?.trim_start();
    let coord = rest.split([';', ' ']).next().unwrap_or("").trim();
    if coord.is_empty() {
        return None;
    }
    // Canonical Isoform-1 Feature Guard: ignore `<ACC>-<N>:` non-canonical isoform coordinates.
    if coord.contains(':') {
        *isoform_ignored += 1;
        return None;
    }
    if let Some((s_raw, e_raw)) = coord.split_once("..") {
        let s_clean = s_raw.trim_start_matches(['<', '>']);
        let e_clean = e_raw.trim_start_matches(['<', '>']);
        let s = s_clean.parse::<u16>().ok().filter(|&v| v > 0);
        let e = e_clean.parse::<u16>().ok().filter(|&v| v > 0);
        Some((s, e))
    } else {
        let clean = coord.trim_start_matches(['<', '>']);
        let p = clean.parse::<u16>().ok().filter(|&v| v > 0)?;
        Some((Some(p), Some(p)))
    }
}

/// Extracts the first `/note="..."` string from an FT entry body.
fn extract_ft_note(entry: &str) -> Option<&str> {
    let idx = entry.find("/note=\"")?;
    let after = &entry[idx + 7..];
    let end = after.find('"')?;
    Some(&after[..end])
}

fn parse_signals(field: &str, isoform_ignored: &mut usize) -> Vec<ParsedSignalFt> {
    let mut out = Vec::new();
    for entry in split_ft_entries(field, "SIGNAL ") {
        let Some((start, end)) = parse_ft_coord_token(entry, "SIGNAL ", isoform_ignored) else {
            continue;
        };
        // Signal peptides must be anchored near the N-terminus (start == 1 or unknown).
        if start.is_some_and(|s| s > 2) {
            continue;
        }
        let note = extract_ft_note(entry).unwrap_or("");
        let note_lower = note.to_ascii_lowercase();
        let not_cleaved = note_lower.contains("not cleaved");
        let kind = if note_lower.contains("tat-type") {
            SignalKind::Tat
        } else {
            SignalKind::SecSpi
        };
        out.push(ParsedSignalFt {
            end_1based: end,
            kind,
            evidence: classify_ft_evidence(entry),
            not_cleaved,
        });
    }
    out
}

fn parse_transits(field: &str, isoform_ignored: &mut usize) -> Vec<ParsedTransitFt> {
    let mut out = Vec::new();
    for entry in split_ft_entries(field, "TRANSIT ") {
        let Some((start, end)) = parse_ft_coord_token(entry, "TRANSIT ", isoform_ignored) else {
            continue;
        };
        if start.is_some_and(|s| s > 2) {
            continue;
        }
        let note = extract_ft_note(entry).unwrap_or("");
        let lower = note.to_ascii_lowercase();
        let not_cleaved = lower.contains("not cleaved");
        let has_mito = lower.contains("mitochondri");
        let has_chloro = lower.contains("chloroplast");
        let kind = if has_mito && has_chloro {
            TransitKind::DualMitoChloro
        } else if has_mito {
            TransitKind::Mtp
        } else if has_chloro {
            TransitKind::Ctp
        } else {
            TransitKind::OtherOrganelle
        };
        out.push(ParsedTransitFt {
            end_1based: end,
            kind,
            evidence: classify_ft_evidence(entry),
            not_cleaved,
        });
    }
    out
}

fn parse_transmems(field: &str, isoform_ignored: &mut usize) -> Vec<ParsedTransmemFt> {
    let mut out = Vec::new();
    for entry in split_ft_entries(field, "TRANSMEM ") {
        let Some((Some(s), Some(e))) = parse_ft_coord_token(entry, "TRANSMEM ", isoform_ignored)
        else {
            continue;
        };
        if e < s {
            continue;
        }
        let note = extract_ft_note(entry).unwrap_or("");
        let lower = note.to_ascii_lowercase();
        let kind = if lower.contains("beta stranded") || lower.contains("beta-strand") {
            TransmemKind::BetaStranded
        } else {
            TransmemKind::AlphaHelical
        };
        out.push(ParsedTransmemFt {
            start_1based: s,
            end_1based: e,
            kind,
            evidence: classify_ft_evidence(entry),
        });
    }
    out.sort_by_key(|t| (t.start_1based, t.end_1based));
    out
}

fn classify_topo_dom_side(note: &str) -> Option<TopoDomSide> {
    let lower = note.to_ascii_lowercase();
    if lower.starts_with("periplasm") {
        return Some(TopoDomSide::Periplasmic);
    }
    if lower.contains("cytoplasm")
        || lower.contains("mitochondrial matrix")
        || lower.contains("stroma")
        || lower.contains("nuclear")
        || lower.contains("nucleoplasm")
        || lower.contains("intravirion")
        || lower.contains("peroxisomal matrix")
    {
        return Some(TopoDomSide::Inside);
    }
    if lower.contains("extracellular")
        || lower.contains("lumen")
        || lower.contains("intermembrane")
        || lower.contains("vacuolar")
        || lower.contains("vesicular")
        || lower.contains("perinuclear")
        || lower.contains("virion surface")
        || lower.contains("exoplasm")
        || lower.contains("intragranular")
    {
        return Some(TopoDomSide::Outside);
    }
    None
}

fn parse_topo_doms(field: &str, isoform_ignored: &mut usize) -> Vec<ParsedTopoDomFt> {
    let mut out = Vec::new();
    for entry in split_ft_entries(field, "TOPO_DOM ") {
        let Some((Some(s), Some(e))) = parse_ft_coord_token(entry, "TOPO_DOM ", isoform_ignored)
        else {
            continue;
        };
        if e < s {
            continue;
        }
        let note = extract_ft_note(entry).unwrap_or("");
        let Some(side) = classify_topo_dom_side(note) else {
            continue;
        };
        out.push(ParsedTopoDomFt {
            start_1based: s,
            end_1based: e,
            side,
            evidence: classify_ft_evidence(entry),
        });
    }
    out.sort_by_key(|d| (d.start_1based, d.end_1based));
    out
}

fn parse_intramems(field: &str, isoform_ignored: &mut usize) -> Vec<ParsedIntramemFt> {
    let mut out = Vec::new();
    for entry in split_ft_entries(field, "INTRAMEM ") {
        let Some((Some(s), Some(e))) = parse_ft_coord_token(entry, "INTRAMEM ", isoform_ignored)
        else {
            continue;
        };
        if e < s {
            continue;
        }
        out.push(ParsedIntramemFt {
            start_1based: s,
            end_1based: e,
            evidence: classify_ft_evidence(entry),
        });
    }
    out.sort_by_key(|m| (m.start_1based, m.end_1based));
    out
}

fn parse_lipid_cys(field: &str, isoform_ignored: &mut usize) -> Vec<ParsedLipidCysFt> {
    let mut out = Vec::new();
    for entry in split_ft_entries(field, "LIPID ") {
        let Some((Some(p), _)) = parse_ft_coord_token(entry, "LIPID ", isoform_ignored) else {
            continue;
        };
        let note = extract_ft_note(entry).unwrap_or("");
        let lower = note.to_ascii_lowercase();
        if lower.contains("diacylglycerol cysteine")
            || lower.contains("n-palmitoyl cysteine")
            || lower.contains("s-palmitoyl cysteine")
        {
            out.push(ParsedLipidCysFt {
                pos_1based: p,
                evidence: classify_ft_evidence(entry),
            });
        }
    }
    out
}

/// Forbidden keywords / subcellular-location substrings disqualifying a `Globular` (`Gold269`)
/// negative candidate (`INV-TOPO-CRF-SATISFIABLE-1` — strict soluble negative purity).
const SOLUBLE_DISQUALIFYING_TERMS: [&str; 23] = [
    "transmembrane",
    "membrane",
    "cell membrane",
    "secreted",
    "signal",
    "transit peptide",
    "mitochondri",
    "chloroplast",
    "plastid",
    "endoplasmic reticulum",
    "golgi",
    "lipoprotein",
    "gpi-anchor",
    "cell outer membrane",
    "periplasm",
    "extracellular",
    "endosom",
    "lysosom",
    "vacuol",
    "peroxisom",
    "vesicl",
    "synaps",
    "virion",
];

/// Returns `true` iff `cc_subloc` contains an explicit `ECO:0000269`-backed cytoplasmic, cytosolic,
/// or nuclear statement AND neither `cc_subloc` nor `keywords` contains any membrane/secreted/
/// non-cytonuc-organellar disqualifying term.
#[must_use]
pub fn is_pure_gold269_soluble_negative(cc_subloc: &str, keywords: &str) -> bool {
    let cc_lower = cc_subloc.to_ascii_lowercase();
    let kw_lower = keywords.to_ascii_lowercase();
    for term in SOLUBLE_DISQUALIFYING_TERMS {
        if cc_lower.contains(term) || kw_lower.contains(term) {
            return false;
        }
    }
    // Verify at least one cytoplasm/cytosol/nucleus clause carries `ECO:0000269`.
    for clause in cc_subloc.split(['.', ';']) {
        let lower = clause.to_ascii_lowercase();
        let is_cytonuc =
            lower.contains("cytoplasm") || lower.contains("cytosol") || lower.contains("nucleus");
        if is_cytonuc && clause.contains("ECO:0000269") {
            return true;
        }
    }
    false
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

fn parse_review_status_col(cols: &[&str], map: &HashMap<String, usize>) -> UniProtEntryStatus {
    let raw = col_str(cols, map, "reviewed");
    if raw.is_empty() {
        // Legacy Swiss-Prot-only TSVs omit the `Reviewed` column; when present, gate strictly.
        return if map.contains_key("reviewed") {
            UniProtEntryStatus::Unreviewed
        } else {
            UniProtEntryStatus::Reviewed
        };
    }
    if raw.eq_ignore_ascii_case("reviewed") || raw.eq_ignore_ascii_case("true") || raw == "1" {
        UniProtEntryStatus::Reviewed
    } else {
        UniProtEntryStatus::Unreviewed
    }
}

fn parse_inline_sequence_col(cols: &[&str], map: &HashMap<String, usize>) -> Option<String> {
    let raw = col_str(cols, map, "sequence");
    (!raw.is_empty()).then(|| raw.to_owned())
}

/// Streams `sprot_sorting_tm.tsv` into structured [`SortingTmCandidate`] records.
pub fn parse_sorting_tm_tsv(
    path: &Path,
    stats: &mut CandidateParseStats,
) -> Result<Vec<SortingTmCandidate>> {
    let file = File::open(path)
        .with_context(|| format!("Failed to open sorting/TM TSV {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut header = String::new();
    if reader.read_line(&mut header)? == 0 {
        bail!("Sorting/TM TSV {} is empty", path.display());
    }
    let col_map = header_column_map(&header);
    if !col_map.contains_key("entry") {
        bail!(
            "Sorting/TM TSV {} is missing required 'Entry' header column",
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
        stats.sorting_rows_read += 1;
        let accession = normalize_accession_stem(entry);
        let entry_name = col_str(&cols, &col_map, "entry name").to_owned();
        let tax_id = col_str(&cols, &col_map, "organism (id)")
            .parse::<u32>()
            .unwrap_or(0);
        let tsv_length = col_str(&cols, &col_map, "length").parse::<u16>().ok();
        let review_status = parse_review_status_col(&cols, &col_map);
        let inline_sequence = parse_inline_sequence_col(&cols, &col_map);
        let kw_lower = col_str(&cols, &col_map, "keywords").to_ascii_lowercase();
        let cc_lower = col_str(&cols, &col_map, "subcellular location [cc]").to_ascii_lowercase();
        let has_lipoprotein_kw = kw_lower.contains("lipoprotein");
        let has_beta_omp_kw = kw_lower.contains("transmembrane beta strand");
        let has_outer_membrane_cc = has_beta_omp_kw
            || kw_lower.contains("porin")
            || cc_lower.contains("outer membrane")
            || cc_lower.contains("outer envelope")
            || cc_lower.contains("porin");

        let signals = parse_signals(
            col_str(&cols, &col_map, "signal peptide"),
            &mut stats.isoform_scoped_features_ignored,
        );
        let transits = parse_transits(
            col_str(&cols, &col_map, "transit peptide"),
            &mut stats.isoform_scoped_features_ignored,
        );
        let transmems = parse_transmems(
            col_str(&cols, &col_map, "transmembrane"),
            &mut stats.isoform_scoped_features_ignored,
        );
        let topo_doms = parse_topo_doms(
            col_str(&cols, &col_map, "topological domain"),
            &mut stats.isoform_scoped_features_ignored,
        );
        let intramems = parse_intramems(
            col_str(&cols, &col_map, "intramembrane"),
            &mut stats.isoform_scoped_features_ignored,
        );
        let lipid_cys = parse_lipid_cys(
            col_str(&cols, &col_map, "lipidation"),
            &mut stats.isoform_scoped_features_ignored,
        );

        out.push(SortingTmCandidate {
            accession,
            entry_name,
            tax_id,
            tsv_length,
            review_status,
            inline_sequence,
            signals,
            transits,
            transmems,
            topo_doms,
            intramems,
            lipid_cys,
            has_lipoprotein_kw,
            has_beta_omp_kw,
            has_outer_membrane_cc,
        });
        line.clear();
    }
    Ok(out)
}

/// Streams `sprot_soluble_pe1.tsv` into strictly pure `ECO:0000269` [`SolubleCandidate`] records,
/// excluding any dual-localized membrane/secreted/organellar entries (`INV-TOPO-CRF-SATISFIABLE-1`).
pub fn parse_soluble_pe1_tsv(
    path: &Path,
    stats: &mut CandidateParseStats,
) -> Result<Vec<SolubleCandidate>> {
    let file = File::open(path)
        .with_context(|| format!("Failed to open soluble negatives TSV {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut header = String::new();
    if reader.read_line(&mut header)? == 0 {
        bail!("Soluble negatives TSV {} is empty", path.display());
    }
    let col_map = header_column_map(&header);
    if !col_map.contains_key("entry") {
        bail!(
            "Soluble negatives TSV {} is missing required 'Entry' header column",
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
        stats.soluble_rows_read += 1;
        let cc = col_str(&cols, &col_map, "subcellular location [cc]");
        let kw = col_str(&cols, &col_map, "keywords");
        if !is_pure_gold269_soluble_negative(cc, kw) {
            stats.skipped_impure_soluble_negative += 1;
            line.clear();
            continue;
        }
        let hard_neg_col = col_str(&cols, &col_map, "hard_negative_clan");
        let is_hard_negative_domain = !hard_neg_col.is_empty()
            && !hard_neg_col.eq_ignore_ascii_case("none")
            && !hard_neg_col.eq_ignore_ascii_case("false");
        out.push(SolubleCandidate {
            accession: normalize_accession_stem(entry),
            entry_name: col_str(&cols, &col_map, "entry name").to_owned(),
            tax_id: col_str(&cols, &col_map, "organism (id)")
                .parse::<u32>()
                .unwrap_or(0),
            tsv_length: col_str(&cols, &col_map, "length").parse::<u16>().ok(),
            review_status: parse_review_status_col(&cols, &col_map),
            inline_sequence: parse_inline_sequence_col(&cols, &col_map),
            is_hard_negative_domain,
        });
        line.clear();
    }
    Ok(out)
}
