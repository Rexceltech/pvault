//! Deterministic Multi-Objective Synonymous Codon Optimizer, Synthesis QC Evaluator &
//! Glass-Box Edit Annotator (`pvault_core::dna::optimizer`).
//!
//! Enforces `INV-DNA-CODON-OPT-1`, `INV-DNA-COMPLEXITY-2` (`O(L log L)` / bounded `<= 8` passes,
//! `< 5 ms` for `500 aa`), and `INV-DNA-SCI-FIDELITY-4`.

use super::codon_tables::{DnaCodonHost, compute_cai_from_codons};
use super::orf::reverse_complement_bytes;
use super::primers::{CloningPrimerDto, PrimerOverhangPreset, design_cloning_primers};
use super::transl_tables::{
    DnaTranslTable, codon_gc_count, codon_str, complement_base_code, decode_codon, encode_base,
    encode_codon, synonymous_codons_for_residue,
};
use crate::types::Residue;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// Maximum protein residues supported by the codon optimizer (`16,384 aa` = `49,152 bp` CDS).
pub const MAX_DNA_OPTIMIZE_AA: usize = 16_384;
/// Sliding window width (`50 bp`) for standard gene-synthesis local GC% bounds (`25%..=65%`).
pub const LOCAL_GC_WINDOW_BP: usize = 50;
/// Minimum homopolymer run length flagged as a synthesis hazard (`>= 6 bp`).
pub const HOMOPOLYMER_HAZARD_LEN: usize = 6;
/// Minimum exact direct-repeat length flagged as a local synthesis/slippage hazard (`>= 10 bp`).
pub const DIRECT_REPEAT_MIN_LEN: usize = 10;
/// Maximum start-to-start separation (`160 bp`) for Tier 1 local `>= 10 bp` direct repeats.
pub const DIRECT_REPEAT_LOCAL_WINDOW_BP: usize = 160;
/// Minimum exact direct-repeat length flagged globally as a mispriming/recombination hazard
/// (`>= 18 bp`).
pub const DIRECT_REPEAT_GLOBAL_MIN_LEN: usize = 18;
/// Deduplication stride (`3 bp` = 1 codon) for coalescing 1-bp-shifted repeat hits within each tier.
const DIRECT_REPEAT_DEDUP_STRIDE_BP: usize = 3;
/// Maximum stack-allocated repair candidates for a single direct repeat
/// (sized for full 7-codon 18-bp spans across both copies when `second_pos` lacks non-rare breaks).
const MAX_REPEAT_REPAIR_CANDIDATES: usize = 64;
/// 5' mRNA region length (`36 bp` = 12 codons) evaluated for hairpin relaxation (Kudla 2009).
pub const FIVE_PRIME_REGION_BP: usize = 36;
/// Hard cap on local constraint-repair passes (`INV-DNA-COMPLEXITY-2`).
const MAX_REPAIR_PASSES: usize = 8;

/// Built-in default 9 Golden Gate & classical cloning restriction enzymes (`INV-DNA-CODON-OPT-1`,
/// `INV-W14A-SAPI-PVTOPO3-2`).
pub const DEFAULT_AVOID_ENZYMES: [(&str, &str); 9] = [
    ("BsaI", "GGTCTC"),
    ("BsmBI", "CGTCTC"),
    ("BbsI", "GAAGAC"),
    ("SapI", "GCTCTTC"),
    ("EcoRI", "GAATTC"),
    ("NdeI", "CATATG"),
    ("XhoI", "CTCGAG"),
    ("BamHI", "GGATCC"),
    ("HindIII", "AAGCTT"),
];

/// Supplemental built-in cloning restriction enzymes accepted by name in `--avoid-enzymes`.
pub const EXTRA_KNOWN_ENZYMES: [(&str, &str); 9] = [
    ("NotI", "GCGGCCGC"),
    ("SpeI", "ACTAGT"),
    ("XbaI", "TCTAGA"),
    ("PstI", "CTGCAG"),
    ("SalI", "GTCGAC"),
    ("SacI", "GAGCTC"),
    ("KpnI", "GGTACC"),
    ("NcoI", "CCATGG"),
    ("AgeI", "ACCGGT"),
];

/// Validated restriction-enzyme recognition site (both forward and reverse-complement strands).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestrictionSiteSpec {
    pub name: String,
    pub forward: Vec<u8>,
    pub revcomp: Vec<u8>,
}

impl RestrictionSiteSpec {
    /// Creates a restriction-site spec from an enzyme name and uppercase ACGT motif.
    #[must_use]
    fn from_named_motif(name: &str, motif: &str) -> Self {
        let forward = motif.as_bytes().to_vec();
        let revcomp = reverse_complement_bytes(&forward);
        Self {
            name: name.to_owned(),
            forward,
            revcomp,
        }
    }

    /// Returns `true` iff `self` occurs at `pos` on either strand of `dna`.
    #[inline]
    #[must_use]
    fn matches_at(&self, dna: &[u8], pos: usize) -> bool {
        let len = self.forward.len();
        if pos + len > dna.len() {
            return false;
        }
        let window = &dna[pos..pos + len];
        window == self.forward.as_slice()
            || (self.revcomp != self.forward && window == self.revcomp.as_slice())
    }
}

/// Returns the default 9 cloning/Golden Gate restriction-enzyme avoidance list (including `SapI`).
#[must_use]
pub fn default_restriction_sites() -> Vec<RestrictionSiteSpec> {
    DEFAULT_AVOID_ENZYMES
        .iter()
        .map(|&(name, motif)| RestrictionSiteSpec::from_named_motif(name, motif))
        .collect()
}

/// Resolves an optional list of restriction enzyme names (e.g. `["BsaI", "EcoRI"]`) or raw
/// `4..=12 bp` ACGT motifs into validated [`RestrictionSiteSpec`] records.
///
/// Passing `None` returns [`default_restriction_sites`]. Passing `Some(&[])` disables enzyme
/// avoidance explicitly.
///
/// # Errors
/// Fails closed if any token is neither a known enzyme name nor a valid `4..=12 bp` ACGT motif.
pub fn resolve_avoid_enzymes(names: Option<&[String]>) -> Result<Vec<RestrictionSiteSpec>, String> {
    let Some(raw_list) = names else {
        return Ok(default_restriction_sites());
    };
    let mut out = Vec::with_capacity(raw_list.len());
    for raw in raw_list {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some(&(name, motif)) = DEFAULT_AVOID_ENZYMES
            .iter()
            .chain(EXTRA_KNOWN_ENZYMES.iter())
            .find(|&&(n, _)| n.eq_ignore_ascii_case(tok))
        {
            if !out.iter().any(|s: &RestrictionSiteSpec| s.name == name) {
                out.push(RestrictionSiteSpec::from_named_motif(name, motif));
            }
            continue;
        }
        let up = tok.to_ascii_uppercase();
        if (4..=12).contains(&up.len())
            && up.bytes().all(|b| matches!(b, b'A' | b'C' | b'G' | b'T'))
        {
            if !out
                .iter()
                .any(|s: &RestrictionSiteSpec| s.forward == up.as_bytes())
            {
                out.push(RestrictionSiteSpec::from_named_motif(&up, &up));
            }
            continue;
        }
        return Err(format!(
            "Unknown restriction enzyme or invalid motif '{tok}'; expected a built-in enzyme (BsaI, BsmBI, BbsI, EcoRI, NdeI, XhoI, BamHI, HindIII, NotI, SpeI, XbaI, PstI, SalI, SacI, KpnI, NcoI, AgeI, SapI) or a 4..=12 bp ACGT motif"
        ));
    }
    Ok(out)
}

/// Closed 1-byte glass-box classification of each codon edit or unresolved synthesis hazard
/// (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DnaEditReason {
    RareCodon = 1,
    RestrictionSite = 2,
    CrypticRbsOrSplice = 3,
    SynthesisHazard = 4,
    RescueMutation = 5,
    CodonUsageUpgrade = 6,
    UnresolvedHazard = 7,
}

const _: () = assert!(core::mem::size_of::<DnaEditReason>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DnaEditReason>>() == 1);

/// Quantitative DNA synthesis & expression quality metrics (`INV-DNA-CODON-OPT-1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DnaQcMetricsDto {
    /// Sharp & Li (1987) Codon Adaptation Index (`0.0..=1.0`, excluding Met/Trp/initiator Met1/stop).
    pub cai: f32,
    /// Overall CDS GC percentage (`0.0..=100.0`).
    pub gc_pct: f32,
    /// Minimum 50-bp sliding-window GC percentage (equals `gc_pct` when `len < 50 bp`).
    pub min_window_gc_pct: f32,
    /// Maximum 50-bp sliding-window GC percentage (equals `gc_pct` when `len < 50 bp`).
    pub max_window_gc_pct: f32,
    /// Count of rare codons (`w_i < 0.20`) in the CDS.
    pub rare_codon_stalls: u16,
    /// Remaining forbidden restriction-site matches across forward & reverse strands.
    pub restriction_hits: u16,
    /// Remaining host-aware cryptic RBS/promoter (prokaryotic) or splice/poly-A (eukaryotic) hits.
    pub cryptic_motif_hits: u16,
    /// Count of homopolymer runs of length `>= 6 bp`.
    pub homopolymer_runs: u16,
    /// Combined count of unresolved two-tier direct repeats: local (`>= 10 bp` within `<= 160 bp`)
    /// plus global mispriming repeats (`>= 18 bp` anywhere in the CDS).
    pub direct_repeat_hits: u16,
    /// Longest self-complementary stem (`bp`, loop `3..=12 bp`) inside the first `36 bp` (5' mRNA).
    pub five_prime_hairpin_stem_bp: u8,
    /// `true` iff all standard gene-synthesis & host regulatory constraints are satisfied cleanly.
    pub synthesis_ready: bool,
    /// Structured blocker codes explaining why `synthesis_ready == false` (oligo QC failures and/or
    /// biological construct conflicts); omitted when empty (`synthesis_ready == true`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub synthesis_ready_blockers: Vec<String>,
    /// Canonical list of restriction enzyme names / ACGT motifs screened for `restriction_hits`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub screened_enzymes: Vec<String>,
}

impl DnaQcMetricsDto {
    /// Single-authority predicate certifying that a coding DNA sequence satisfies all standard
    /// gene-synthesis and host translational-stall constraints (`INV-DNA-QC-HONESTY`).
    #[inline]
    #[must_use]
    pub const fn is_synthesis_ready(&self) -> bool {
        self.restriction_hits == 0
            && self.cryptic_motif_hits == 0
            && self.homopolymer_runs == 0
            && self.direct_repeat_hits == 0
            && self.rare_codon_stalls == 0
            && self.gc_pct >= 25.0
            && self.gc_pct <= 65.0
            && self.min_window_gc_pct >= 25.0
            && self.max_window_gc_pct <= 65.0
    }

    /// Collects deterministic oligo/synthesis QC blocker labels matching [`Self::is_synthesis_ready`].
    #[must_use]
    pub fn collect_oligo_blockers(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.restriction_hits > 0 {
            out.push("restriction_site_present".to_owned());
        }
        if self.cryptic_motif_hits > 0 {
            out.push("cryptic_motif_present".to_owned());
        }
        if self.homopolymer_runs > 0 {
            out.push("homopolymer_run_present".to_owned());
        }
        if self.direct_repeat_hits > 0 {
            out.push("direct_repeat_present".to_owned());
        }
        if self.rare_codon_stalls > 0 {
            out.push("rare_codon_stalls_present".to_owned());
        }
        if self.gc_pct < 25.0 || self.gc_pct > 65.0 {
            out.push("global_gc_out_of_range".to_owned());
        }
        if self.min_window_gc_pct < 25.0 || self.max_window_gc_pct > 65.0 {
            out.push("window_gc_out_of_range".to_owned());
        }
        out
    }

    /// Appends a blocker code cleanly (deduplicated, preserving insertion order).
    pub fn push_blocker(&mut self, code: impl Into<String>) {
        let code = code.into();
        if !self.synthesis_ready_blockers.contains(&code) {
            self.synthesis_ready_blockers.push(code);
        }
    }
}

/// Structured glass-box annotation for a single steered/mutated/hazardous codon position.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DnaEditSpanDto {
    pub codon_pos1: u16,
    pub aa: String,
    pub from_codon: String,
    pub to_codon: String,
    pub reason: DnaEditReason,
    pub detail: String,
}

/// Complete glass-box DNA optimization, QC, edit-span, and PCR primer report (`INV-DNA-CODON-OPT-1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DnaOptimizationResultDto {
    pub host: DnaCodonHost,
    pub transl_table: DnaTranslTable,
    /// Synthesis-ready uppercase DNA sequence (`None` strictly when spilled on compact MCP responses).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimized_dna: Option<String>,
    pub length_bp: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    pub includes_stop_codon: bool,
    /// `true` iff raw `optimized_dna` and verbose `edits[]` were spilled to an artifact / `@a_xxxx/dna`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub dna_spilled: bool,
    /// Pre-optimization QC metrics when `original_cds_dna` was provided (DNA input mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_qc: Option<DnaQcMetricsDto>,
    /// Post-optimization QC metrics.
    pub after_qc: DnaQcMetricsDto,
    /// Exact total number of glass-box codon edits/hazards (preserved even when `edits[]` is spilled).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub edits_total_count: u32,
    /// Compact category summary populated when verbose `edits[]` is cleared inline to retain `optimized_dna` (`INV-5.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edits_summary: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edits: Vec<DnaEditSpanDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forward_primer: Option<CloningPrimerDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reverse_primer: Option<CloningPrimerDto>,
}

/// Cohesive configuration struct for [`optimize_coding_dna`] (zero multi-boolean parameter lists).
#[derive(Clone, Debug)]
pub struct DnaOptimizeConfig {
    pub host: DnaCodonHost,
    pub avoid_enzymes: Vec<RestrictionSiteSpec>,
    pub include_stop_codon: bool,
    pub overhang_preset: PrimerOverhangPreset,
    pub custom_fwd_overhang: Option<String>,
    pub custom_rev_overhang: Option<String>,
}

impl Default for DnaOptimizeConfig {
    fn default() -> Self {
        Self {
            host: DnaCodonHost::EColiK12,
            avoid_enzymes: default_restriction_sites(),
            include_stop_codon: true,
            overhang_preset: PrimerOverhangPreset::None,
            custom_fwd_overhang: None,
            custom_rev_overhang: None,
        }
    }
}

/// Cohesive input bundle for [`optimize_coding_dna`].
#[derive(Clone, Debug)]
pub struct DnaOptimizeInput<'a> {
    pub protein_residues: &'a [Residue],
    /// Optional original coding-strand DNA (`3 * aa_len` bp) for Before -> After QC & diff.
    pub original_cds_dna: Option<&'a str>,
    /// Optional wild-type reference polypeptide (same length as `protein_residues`) to highlight
    /// `RescueMutation` positions (`WT -> variant`).
    pub wt_protein_residues: Option<&'a [Residue]>,
    pub config: DnaOptimizeConfig,
}

use crate::wire::serde_skip::{is_false, is_zero_u32};

#[derive(Clone, Debug)]
struct CodonEditNote {
    reason: DnaEditReason,
    detail: String,
}

#[derive(Copy, Clone, Debug)]
struct CrypticHit {
    start_bp: usize,
    len_bp: usize,
    label: &'static str,
}

/// Scans `dna` for host-aware cryptic regulatory motifs in a single linear pass (`O(L)`).
///
/// Advances by `1 bp` while suppressing strict sub-matches of `AGGAGG` (`GGAGG` preceded by `A`,
/// `AGGAG` followed by `G`) so overlapping distinct motifs (e.g. `GGAGGAGG` or eukaryotic
/// splice-acceptor + splice-donor / poly-A overlaps) are all detected (`INV-DNA-OVERLAPPING-SCAN-3`).
///
/// - Prokaryotic (`EColiK12`): internal Shine-Dalgarno RBS (`AGGAGG`, `GGAGG`, `AGGAG`) and
///   canonical `-10`/`-35` promoter hexamers (`TATAAT`, `TTGACA`).
/// - Eukaryotic: canonical cryptic splice donor (`[AC]AGGT[AG]AGT`), cryptic poly-Y splice
///   acceptor (`[CT]{6}[ACGT][CT]AG`), and premature poly-A (`AATAAA`, `ATTAAA`).
fn for_each_cryptic_motif(dna: &[u8], host: DnaCodonHost, mut emit: impl FnMut(CrypticHit)) {
    let n = dna.len();
    if host.is_prokaryotic() {
        for i in 0..n.saturating_sub(4) {
            let hit = if i + 6 <= n && &dna[i..i + 6] == b"AGGAGG" {
                Some((6, "cryptic Shine-Dalgarno (AGGAGG)"))
            } else if i + 6 <= n && &dna[i..i + 6] == b"TATAAT" {
                Some((6, "cryptic -10 promoter (TATAAT)"))
            } else if i + 6 <= n && &dna[i..i + 6] == b"TTGACA" {
                Some((6, "cryptic -35 promoter (TTGACA)"))
            } else if &dna[i..i + 5] == b"GGAGG" && (i == 0 || dna[i - 1] != b'A') {
                Some((5, "cryptic Shine-Dalgarno (GGAGG)"))
            } else if &dna[i..i + 5] == b"AGGAG" && (i + 5 == n || dna[i + 5] != b'G') {
                Some((5, "cryptic Shine-Dalgarno (AGGAG)"))
            } else {
                None
            };
            if let Some((len_bp, label)) = hit {
                emit(CrypticHit {
                    start_bp: i,
                    len_bp,
                    label,
                });
            }
        }
    } else {
        for i in 0..n.saturating_sub(5) {
            let hit = if &dna[i..i + 6] == b"AATAAA" {
                Some((6, "premature poly-A (AATAAA)"))
            } else if &dna[i..i + 6] == b"ATTAAA" {
                Some((6, "premature poly-A (ATTAAA)"))
            } else if i + 9 <= n && is_splice_donor_9mer(&dna[i..i + 9]) {
                Some((9, "cryptic splice donor ([AC]AGGT[AG]AGT)"))
            } else if i + 10 <= n && is_splice_acceptor_10mer(&dna[i..i + 10]) {
                Some((10, "cryptic splice acceptor (poly-Y+AG)"))
            } else {
                None
            };
            if let Some((len_bp, label)) = hit {
                emit(CrypticHit {
                    start_bp: i,
                    len_bp,
                    label,
                });
            }
        }
    }
}

fn find_cryptic_motifs(dna: &[u8], host: DnaCodonHost) -> Vec<CrypticHit> {
    let mut hits = Vec::new();
    for_each_cryptic_motif(dna, host, |h| hits.push(h));
    hits
}

fn count_cryptic_motifs(dna: &[u8], host: DnaCodonHost) -> u32 {
    let mut count = 0u32;
    for_each_cryptic_motif(dna, host, |_| count = count.saturating_add(1));
    count
}

#[inline]
fn is_splice_donor_9mer(w: &[u8]) -> bool {
    matches!(w[0], b'A' | b'C')
        && w[1] == b'A'
        && w[2] == b'G'
        && w[3] == b'G'
        && w[4] == b'T'
        && matches!(w[5], b'A' | b'G')
        && w[6] == b'A'
        && w[7] == b'G'
        && w[8] == b'T'
}

#[inline]
fn is_splice_acceptor_10mer(w: &[u8]) -> bool {
    w[..6].iter().all(|&b| b == b'C' || b == b'T')
        && matches!(w[6], b'A' | b'C' | b'G' | b'T')
        && matches!(w[7], b'C' | b'T')
        && w[8] == b'A'
        && w[9] == b'G'
}

/// Counts exact restriction-site occurrences (forward or revcomp) across `dna` at 1-bp stride so
/// overlapping sites (e.g. `SapI` `GAAGAGCTCTTC`, `NotI` `GCGGCCGCGGCCGC`) are all detected
/// identically to [`OptimizerState::local_hazard_penalty`] (`INV-DNA-OVERLAPPING-SCAN-3`).
fn find_restriction_hits(dna: &[u8], enzymes: &[RestrictionSiteSpec]) -> Vec<(usize, usize)> {
    let mut hits = Vec::new();
    for (e_idx, spec) in enzymes.iter().enumerate() {
        let mlen = spec.forward.len();
        if mlen == 0 || mlen > dna.len() {
            continue;
        }
        for pos in 0..=(dna.len() - mlen) {
            if spec.matches_at(dna, pos) {
                hits.push((pos, e_idx));
            }
        }
    }
    hits
}

fn for_each_homopolymer_run(dna: &[u8], mut emit: impl FnMut(usize, usize)) {
    let n = dna.len();
    let mut i = 0usize;
    while i < n {
        let base = dna[i];
        let mut j = i + 1;
        while j < n && dna[j] == base {
            j += 1;
        }
        if j - i >= HOMOPOLYMER_HAZARD_LEN {
            emit(i, j - i);
        }
        i = j;
    }
}

/// Finds all homopolymer runs of length `>= HOMOPOLYMER_HAZARD_LEN` (`6 bp`), returning
/// `(start_bp, run_len)`.
fn find_homopolymer_runs(dna: &[u8]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    for_each_homopolymer_run(dna, |pos, len| runs.push((pos, len)));
    runs
}

fn count_homopolymer_runs(dna: &[u8]) -> u32 {
    let mut count = 0u32;
    for_each_homopolymer_run(dna, |_, _| count = count.saturating_add(1));
    count
}

/// Closed 1-byte direct-repeat severity tier (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DirectRepeatTier {
    /// Exact `>= 10 bp` repeat whose two non-overlapping occurrences lie within `<= 160 bp`.
    Local10Bp = 1,
    /// Exact `>= 18 bp` repeat anywhere in the full CDS (mispriming / recombination hazard).
    Global18Bp = 2,
}

const _: () = assert!(core::mem::size_of::<DirectRepeatTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DirectRepeatTier>>() == 1);

impl DirectRepeatTier {
    #[inline]
    const fn repaired_detail(self) -> &'static str {
        match self {
            Self::Local10Bp => "Broke >=10 bp local direct repeat",
            Self::Global18Bp => "Broke >=18 bp global direct repeat",
        }
    }

    #[inline]
    const fn unresolved_detail(self) -> &'static str {
        match self {
            Self::Local10Bp => "Unavoidable >=10 bp local direct repeat",
            Self::Global18Bp => "Unavoidable >=18 bp global direct repeat",
        }
    }
}

/// Exact non-overlapping direct-repeat occurrence pair in either Tier 1 (`>= 10 bp`, `<= 160 bp`)
/// or Tier 2 (`>= 18 bp`, global).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct DirectRepeatHit {
    first_pos: usize,
    second_pos: usize,
    len_bp: usize,
    tier: DirectRepeatTier,
}

/// Closed 1-byte synonym rarity class for repeat-repair candidates (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CodonUsageClass {
    Rare = 0,
    NonRare = 1,
}

/// Closed 1-byte local 50-bp GC-window safety classification (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum LocalGcSafety {
    OutOfBounds = 0,
    Safe = 1,
}

/// Closed 1-byte indicator of whether an 18-bp repeat break also clears all internal 10-bp
/// sub-repeats in one edit (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SubrepeatClearance {
    Partial = 0,
    ClearsAll10Bp = 1,
}

/// Closed 1-byte ordered priority tier folding `(CodonUsageClass, LocalGcSafety, SubrepeatClearance)`
/// into a single byte comparison (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
enum RepeatRepairQuality {
    #[default]
    RareFallback = 0,
    RareClearsSubrepeats = 1,
    RareGcSafe = 2,
    RareGcSafeClearsSubrepeats = 3,
    NonRare = 4,
    NonRareClearsSubrepeats = 5,
    NonRareGcSafe = 6,
    NonRareGcSafeClearsSubrepeats = 7,
}

const _: () = {
    assert!(core::mem::size_of::<Option<CodonUsageClass>>() == 1);
    assert!(core::mem::size_of::<Option<LocalGcSafety>>() == 1);
    assert!(core::mem::size_of::<Option<SubrepeatClearance>>() == 1);
    assert!(core::mem::size_of::<Option<RepeatRepairQuality>>() == 1);
};

impl RepeatRepairQuality {
    #[inline]
    const fn classify(
        usage: CodonUsageClass,
        gc_safety: LocalGcSafety,
        subrepeat_clearance: SubrepeatClearance,
    ) -> Self {
        match (usage, gc_safety, subrepeat_clearance) {
            (CodonUsageClass::NonRare, LocalGcSafety::Safe, SubrepeatClearance::ClearsAll10Bp) => {
                Self::NonRareGcSafeClearsSubrepeats
            }
            (CodonUsageClass::NonRare, LocalGcSafety::Safe, SubrepeatClearance::Partial) => {
                Self::NonRareGcSafe
            }
            (
                CodonUsageClass::NonRare,
                LocalGcSafety::OutOfBounds,
                SubrepeatClearance::ClearsAll10Bp,
            ) => Self::NonRareClearsSubrepeats,
            (CodonUsageClass::NonRare, LocalGcSafety::OutOfBounds, SubrepeatClearance::Partial) => {
                Self::NonRare
            }
            (CodonUsageClass::Rare, LocalGcSafety::Safe, SubrepeatClearance::ClearsAll10Bp) => {
                Self::RareGcSafeClearsSubrepeats
            }
            (CodonUsageClass::Rare, LocalGcSafety::Safe, SubrepeatClearance::Partial) => {
                Self::RareGcSafe
            }
            (
                CodonUsageClass::Rare,
                LocalGcSafety::OutOfBounds,
                SubrepeatClearance::ClearsAll10Bp,
            ) => Self::RareClearsSubrepeats,
            (CodonUsageClass::Rare, LocalGcSafety::OutOfBounds, SubrepeatClearance::Partial) => {
                Self::RareFallback
            }
        }
    }

    #[inline]
    const fn is_non_rare(self) -> bool {
        matches!(
            self,
            Self::NonRare
                | Self::NonRareClearsSubrepeats
                | Self::NonRareGcSafe
                | Self::NonRareGcSafeClearsSubrepeats
        )
    }

    #[inline]
    const fn is_non_rare_gc_safe(self) -> bool {
        matches!(
            self,
            Self::NonRareGcSafe | Self::NonRareGcSafeClearsSubrepeats
        )
    }
}

/// Cohesive stack-allocated repair candidate for breaking a direct repeat via synonymous codon edit.
#[derive(Copy, Clone, Debug, Default)]
struct RepeatRepairCandidate {
    quality: RepeatRepairQuality,
    weight_q10000: u16,
    codon_idx: usize,
    codon: u8,
}

/// Encodes an 8-bp ACGT suffix into a 16-bit packed key, returning `None` on non-ACGT bytes.
#[inline]
fn encode_suffix8_u16(slice: &[u8]) -> Option<u16> {
    let mut packed = 0u16;
    for &b in slice {
        let code = encode_base(b)?;
        packed = (packed << 2) | u16::from(code);
    }
    Some(packed)
}

/// Emits Tier 1 local `>= 10 bp` non-overlapping direct repeats (`10 <= pos2 - pos1 <= 160`)
/// within a single equal-10-mer bucket in strictly $O(m)$ linear time via an advancing predecessor
/// pointer.
fn collect_bucket_local_10bp(bucket: &[(u32, u32)], out: &mut Vec<(usize, usize)>) {
    let mut pred_idx = 0usize;
    for cur_idx in 1..bucket.len() {
        let pos_b = bucket[cur_idx].1 as usize;
        while pred_idx + 1 < cur_idx
            && (bucket[pred_idx + 1].1 as usize) + DIRECT_REPEAT_MIN_LEN <= pos_b
        {
            pred_idx += 1;
        }
        let pos_a = bucket[pred_idx].1 as usize;
        if pos_b >= pos_a + DIRECT_REPEAT_MIN_LEN && pos_b - pos_a <= DIRECT_REPEAT_LOCAL_WINDOW_BP
        {
            out.push((pos_a, pos_b));
        }
    }
}

/// Emits Tier 2 global `>= 18 bp` non-overlapping direct repeats within a colliding 10-mer bucket.
///
/// Uses an $O(1)$ zero-allocation suffix check for the dominant `bucket.len() == 2` case and a
/// single reusable flat `Vec<(u16, u32)>` buffer for larger buckets (`INV-W1A-REPEAT-SINGLE-SORT-2`).
fn collect_bucket_global_18bp(
    dna: &[u8],
    bucket: &[(u32, u32)],
    suffix_buf: &mut Vec<(u16, u32)>,
    out: &mut Vec<(usize, usize)>,
) {
    if dna.len() < DIRECT_REPEAT_GLOBAL_MIN_LEN * 2 {
        return;
    }
    if bucket.len() == 2 {
        let p0 = bucket[0].1 as usize;
        let p1 = bucket[1].1 as usize;
        if p1 >= p0 + DIRECT_REPEAT_GLOBAL_MIN_LEN
            && p1 + DIRECT_REPEAT_GLOBAL_MIN_LEN <= dna.len()
            && let (Some(s0), Some(s1)) = (
                encode_suffix8_u16(
                    &dna[p0 + DIRECT_REPEAT_MIN_LEN..p0 + DIRECT_REPEAT_GLOBAL_MIN_LEN],
                ),
                encode_suffix8_u16(
                    &dna[p1 + DIRECT_REPEAT_MIN_LEN..p1 + DIRECT_REPEAT_GLOBAL_MIN_LEN],
                ),
            )
            && s0 == s1
        {
            out.push((p0, p1));
        }
        return;
    }

    suffix_buf.clear();
    for &(_, pos_u32) in bucket {
        let pos = pos_u32 as usize;
        if pos + DIRECT_REPEAT_GLOBAL_MIN_LEN <= dna.len()
            && let Some(suf) = encode_suffix8_u16(
                &dna[pos + DIRECT_REPEAT_MIN_LEN..pos + DIRECT_REPEAT_GLOBAL_MIN_LEN],
            )
        {
            suffix_buf.push((suf, pos_u32));
        }
    }
    if suffix_buf.len() < 2 {
        return;
    }
    suffix_buf.sort_unstable();
    let mut si = 0usize;
    while si + 1 < suffix_buf.len() {
        let skey = suffix_buf[si].0;
        let mut sj = si + 1;
        while sj < suffix_buf.len() && suffix_buf[sj].0 == skey {
            sj += 1;
        }
        if sj - si >= 2 {
            let run = &suffix_buf[si..sj];
            let mut pred_idx = 0usize;
            for cur_idx in 1..run.len() {
                let pos_b = run[cur_idx].1 as usize;
                while pred_idx + 1 < cur_idx
                    && (run[pred_idx + 1].1 as usize) + DIRECT_REPEAT_GLOBAL_MIN_LEN <= pos_b
                {
                    pred_idx += 1;
                }
                let pos_a = run[pred_idx].1 as usize;
                if pos_b >= pos_a + DIRECT_REPEAT_GLOBAL_MIN_LEN {
                    out.push((pos_a, pos_b));
                }
            }
        }
        si = sj;
    }
}

/// Sorts raw `(first_pos, second_pos)` pairs by `(second_pos, first_pos)` and deduplicates
/// 1-bp-shifted windows separated by `< DIRECT_REPEAT_DEDUP_STRIDE_BP` (`3 bp`).
fn dedup_repeat_pairs(
    raw: &mut [(usize, usize)],
    len_bp: usize,
    tier: DirectRepeatTier,
) -> Vec<DirectRepeatHit> {
    raw.sort_unstable_by_key(|&(first_pos, second_pos)| (second_pos, first_pos));
    let mut hits = Vec::with_capacity(raw.len());
    let mut last_reported_pos2: Option<usize> = None;
    for &(first_pos, second_pos) in raw.iter() {
        if last_reported_pos2.is_none_or(|prev| second_pos >= prev + DIRECT_REPEAT_DEDUP_STRIDE_BP)
        {
            hits.push(DirectRepeatHit {
                first_pos,
                second_pos,
                len_bp,
                tier,
            });
            last_reported_pos2 = Some(second_pos);
        }
    }
    hits
}

/// Merges deduplicated global `>= 18 bp` and local `>= 10 bp` hits in $O(G + L_{\text{hits}})$,
/// suppressing local `10 bp` hits strictly subsumed inside an emitted global `18 bp` hit at the
/// same offset (`<= 3` global candidates per local hit under the 3-bp stride).
fn merge_two_tier_repeats(
    global_hits: Vec<DirectRepeatHit>,
    local_hits: Vec<DirectRepeatHit>,
) -> Vec<DirectRepeatHit> {
    if global_hits.is_empty() {
        return local_hits;
    }
    if local_hits.is_empty() {
        return global_hits;
    }
    let mut merged = Vec::with_capacity(global_hits.len() + local_hits.len());
    merged.extend_from_slice(&global_hits);
    let mut g_start = 0usize;
    for lh in local_hits {
        let local_end2 = lh.second_pos + DIRECT_REPEAT_MIN_LEN;
        while g_start < global_hits.len()
            && global_hits[g_start].second_pos + DIRECT_REPEAT_GLOBAL_MIN_LEN < local_end2
        {
            g_start += 1;
        }
        let mut subsumed = false;
        let mut g_idx = g_start;
        while g_idx < global_hits.len() && global_hits[g_idx].second_pos <= lh.second_pos {
            let gh = global_hits[g_idx];
            if gh.first_pos <= lh.first_pos
                && lh.first_pos + DIRECT_REPEAT_MIN_LEN
                    <= gh.first_pos + DIRECT_REPEAT_GLOBAL_MIN_LEN
                && local_end2 <= gh.second_pos + DIRECT_REPEAT_GLOBAL_MIN_LEN
                && (lh.second_pos - lh.first_pos) == (gh.second_pos - gh.first_pos)
            {
                subsumed = true;
                break;
            }
            g_idx += 1;
        }
        if !subsumed {
            merged.push(lh);
        }
    }
    merged.sort_unstable_by_key(|h| (h.second_pos, h.first_pos, core::cmp::Reverse(h.tier)));
    merged
}

/// Finds standard gene-synthesis two-tier exact non-overlapping direct repeats in $O(L \log L)$ using a
/// single primary 20-bit rolling 10-mer sort (`INV-DNA-COMPLEXITY-2`, `INV-W1A-REPEAT-TWOTIER-1`):
/// - Tier 1 (`Local10Bp`): exact `>= 10 bp` repeats within `<= 160 bp` separation.
/// - Tier 2 (`Global18Bp`): exact `>= 18 bp` repeats anywhere in the full CDS.
fn find_direct_repeats(dna: &[u8]) -> Vec<DirectRepeatHit> {
    if dna.len() < DIRECT_REPEAT_MIN_LEN * 2 {
        return Vec::new();
    }
    let mask20: u32 = (1u32 << 20) - 1;
    let mut entries: Vec<(u32, u32)> = Vec::with_capacity(dna.len() - DIRECT_REPEAT_MIN_LEN + 1);
    let mut rolling = 0u32;
    let mut valid_run = 0usize;
    for (idx, &b) in dna.iter().enumerate() {
        if let Some(code) = encode_base(b) {
            rolling = ((rolling << 2) | u32::from(code)) & mask20;
            valid_run += 1;
            if valid_run >= DIRECT_REPEAT_MIN_LEN {
                let start = idx + 1 - DIRECT_REPEAT_MIN_LEN;
                entries.push((rolling, u32::try_from(start).unwrap_or(u32::MAX)));
            }
        } else {
            rolling = 0;
            valid_run = 0;
        }
    }
    entries.sort_unstable();

    let mut raw_local = Vec::new();
    let mut raw_global = Vec::new();
    let mut suffix_buf = Vec::new();
    let mut i = 0usize;
    while i + 1 < entries.len() {
        let key = entries[i].0;
        let mut j = i + 1;
        while j < entries.len() && entries[j].0 == key {
            j += 1;
        }
        if j - i >= 2 {
            let bucket = &entries[i..j];
            collect_bucket_local_10bp(bucket, &mut raw_local);
            collect_bucket_global_18bp(dna, bucket, &mut suffix_buf, &mut raw_global);
        }
        i = j;
    }

    let global_hits = dedup_repeat_pairs(
        &mut raw_global,
        DIRECT_REPEAT_GLOBAL_MIN_LEN,
        DirectRepeatTier::Global18Bp,
    );
    let local_hits = dedup_repeat_pairs(
        &mut raw_local,
        DIRECT_REPEAT_MIN_LEN,
        DirectRepeatTier::Local10Bp,
    );
    merge_two_tier_repeats(global_hits, local_hits)
}

/// Returns `true` iff no contiguous `>= DIRECT_REPEAT_MIN_LEN` (`10 bp`) matching run remains
/// between `a` and `b` of equal length.
#[inline]
fn breaks_all_10bp_subrepeats(a: &[u8], b: &[u8]) -> bool {
    let mut run = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x == y {
            run += 1;
            if run >= DIRECT_REPEAT_MIN_LEN {
                return false;
            }
        } else {
            run = 0;
        }
    }
    true
}

/// TCAG 2-bit base codes for `T/U` (`0`) and `G` (`3`), used to detect RNA `G:U` wobble pairs.
const TCAG_BASE_T: u8 = 0;
const TCAG_BASE_G: u8 = 3;

const _: () = assert!(
    matches!(encode_base(b'T'), Some(TCAG_BASE_T))
        && matches!(encode_base(b'G'), Some(TCAG_BASE_G))
);

/// Returns `true` iff two valid 2-bit TCAG base codes (`< 4`) form a canonical RNA Watson–Crick
/// (`A:U`, `G:C`) or thermodynamic `G:U` wobble base pair.
#[inline]
const fn is_rna_hairpin_base_pair(left: u8, right: u8) -> bool {
    left < 4
        && right < 4
        && (complement_base_code(left) == right
            || (left == TCAG_BASE_G && right == TCAG_BASE_T)
            || (left == TCAG_BASE_T && right == TCAG_BASE_G))
}

/// Evaluates the longest self-complementary RNA hairpin stem (`bp`, including Watson–Crick
/// `A:U`/`G:C` and `G:U` wobble pairs) inside the first `FIVE_PRIME_REGION_BP` (`36 bp`) with
/// hairpin loop length `3..=12 bp`.
///
/// Note: this is a lightweight stem-length proxy motivating 5'-mRNA secondary-structure relaxation
/// (after Kudla et al. 2009 / Goodman et al. 2013), not a full Turner nearest-neighbor RNA
/// minimum free energy ($\Delta G_{\text{fold}}$) calculation.
#[must_use]
fn five_prime_max_hairpin_stem_bp(dna: &[u8]) -> u8 {
    let prefix_len = dna.len().min(FIVE_PRIME_REGION_BP);
    if prefix_len < 11 {
        return 0;
    }
    let mut codes = [0xFFu8; FIVE_PRIME_REGION_BP];
    for i in 0..prefix_len {
        codes[i] = encode_base(dna[i]).unwrap_or(0xFF);
    }
    let mut best_stem = 0usize;
    for i in 0..prefix_len {
        for j in (i + 7)..prefix_len {
            let mut k = 0usize;
            while i + k < j.saturating_sub(k) {
                let left = codes[i + k];
                let right = codes[j - k];
                if !is_rna_hairpin_base_pair(left, right) {
                    break;
                }
                let loop_len = (j - k).saturating_sub(i + k + 1);
                if loop_len < 3 {
                    break;
                }
                k += 1;
            }
            if k >= 4 {
                let final_loop = (j + 1 - k).saturating_sub(i + k);
                if (3..=12).contains(&final_loop) && k > best_stem {
                    best_stem = k;
                }
            }
        }
    }
    u8::try_from(best_stem).unwrap_or(u8::MAX)
}

/// Computes overall GC% and 50-bp sliding-window `(min_gc_pct, max_gc_pct)`.
fn compute_gc_window_stats(dna: &[u8]) -> (f32, f32, f32) {
    let n = dna.len();
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let total_gc = dna.iter().filter(|&&b| b == b'G' || b == b'C').count();
    let gc_pct = (total_gc as f32) * 100.0 / (n as f32);
    if n < LOCAL_GC_WINDOW_BP {
        return (gc_pct, gc_pct, gc_pct);
    }
    let mut win_gc = dna[..LOCAL_GC_WINDOW_BP]
        .iter()
        .filter(|&&b| b == b'G' || b == b'C')
        .count();
    let mut min_gc = win_gc;
    let mut max_gc = win_gc;
    for i in LOCAL_GC_WINDOW_BP..n {
        if dna[i] == b'G' || dna[i] == b'C' {
            win_gc += 1;
        }
        if dna[i - LOCAL_GC_WINDOW_BP] == b'G' || dna[i - LOCAL_GC_WINDOW_BP] == b'C' {
            win_gc -= 1;
        }
        min_gc = min_gc.min(win_gc);
        max_gc = max_gc.max(win_gc);
    }
    let scale = 100.0 / (LOCAL_GC_WINDOW_BP as f32);
    (gc_pct, (min_gc as f32) * scale, (max_gc as f32) * scale)
}

/// Normalizes nucleotide bytes to uppercase DNA (`U/u -> T`) with a zero-allocation fast path
/// when `dna` is already uppercase without `U` (`INV-DNA-CASE-RNA-NORM-4`).
fn normalize_dna_upper_cow(dna: &[u8]) -> Cow<'_, [u8]> {
    if dna.iter().any(|&b| b.is_ascii_lowercase() || b == b'U') {
        Cow::Owned(
            dna.iter()
                .map(|&b| {
                    let up = b.to_ascii_uppercase();
                    if up == b'U' { b'T' } else { up }
                })
                .collect(),
        )
    } else {
        Cow::Borrowed(dna)
    }
}

/// Evaluates full DNA synthesis & expression quality metrics on a coding DNA/RNA sequence.
#[must_use]
pub fn evaluate_dna_qc(
    dna: &[u8],
    host: DnaCodonHost,
    transl_table: DnaTranslTable,
    enzymes: &[RestrictionSiteSpec],
) -> DnaQcMetricsDto {
    let norm = normalize_dna_upper_cow(dna);
    let dna = norm.as_ref();
    let n_codons = dna.len() / 3;
    let mut codons = Vec::with_capacity(n_codons);
    let mut rare_codon_stalls = 0u16;
    for i in 0..n_codons {
        if let Some(c) = encode_codon(dna[i * 3], dna[i * 3 + 1], dna[i * 3 + 2]) {
            codons.push(c);
            let is_init_met = i == 0 && transl_table.is_start_codon(c);
            if !is_init_met && host.is_rare_codon(c) {
                rare_codon_stalls = rare_codon_stalls.saturating_add(1);
            }
        } else {
            // Preserve 1:1 reading-frame alignment so `codons[0]` strictly tracks codon 0.
            codons.push(0xFFu8);
        }
    }
    let first_is_met = codons
        .first()
        .is_some_and(|&c| c < 64 && transl_table.is_start_codon(c));
    let cai = compute_cai_from_codons(&codons, host, first_is_met);
    let (gc_pct, min_window_gc_pct, max_window_gc_pct) = compute_gc_window_stats(dna);
    let restriction_hits =
        u16::try_from(find_restriction_hits(dna, enzymes).len()).unwrap_or(u16::MAX);
    let cryptic_motif_hits =
        u16::try_from(find_cryptic_motifs(dna, host).len()).unwrap_or(u16::MAX);
    let homopolymer_runs = u16::try_from(find_homopolymer_runs(dna).len()).unwrap_or(u16::MAX);
    let direct_repeat_hits = u16::try_from(find_direct_repeats(dna).len()).unwrap_or(u16::MAX);
    let five_prime_hairpin_stem_bp = five_prime_max_hairpin_stem_bp(dna);

    let screened_enzymes: Vec<String> = enzymes.iter().map(|spec| spec.name.clone()).collect();

    // Round display-precision fields BEFORE evaluating `is_synthesis_ready()` so
    // `dto.synthesis_ready == dto.is_synthesis_ready()` holds unconditionally at 25.0%/65.0%
    // boundaries (`INV-DNA-QC-HONESTY`).
    let mut dto = DnaQcMetricsDto {
        cai: (cai * 1000.0).round() / 1000.0,
        gc_pct: (gc_pct * 10.0).round() / 10.0,
        min_window_gc_pct: (min_window_gc_pct * 10.0).round() / 10.0,
        max_window_gc_pct: (max_window_gc_pct * 10.0).round() / 10.0,
        rare_codon_stalls,
        restriction_hits,
        cryptic_motif_hits,
        homopolymer_runs,
        direct_repeat_hits,
        five_prime_hairpin_stem_bp,
        synthesis_ready: false,
        synthesis_ready_blockers: Vec::new(),
        screened_enzymes,
    };
    dto.synthesis_ready = dto.is_synthesis_ready();
    dto.synthesis_ready_blockers = dto.collect_oligo_blockers();
    dto
}

/// Converts a half-open DNA base-pair interval `[s_bp, e_bp)` into a 1-based inclusive amino-acid
/// codon span strictly clamped to `1..=protein_len` (`INV-W9-DNA-FINALIZER-10`), guaranteeing
/// trailing stop-codon overlap never produces `end_1based > protein_len`.
#[inline]
#[must_use]
fn bp_half_open_to_codon_span1(
    s_bp: usize,
    e_bp: usize,
    protein_len: usize,
) -> Option<crate::types::ConstructSpan1> {
    if protein_len == 0 || s_bp >= e_bp {
        return None;
    }
    let start1 = (s_bp / 3).saturating_add(1).min(protein_len);
    let end1 = (e_bp.saturating_sub(1) / 3)
        .saturating_add(1)
        .min(protein_len);
    let lo = u16::try_from(start1.min(end1)).ok()?;
    let hi = u16::try_from(start1.max(end1)).ok()?;
    crate::types::ConstructSpan1::from_raw_1based(lo, hi)
}

fn push_bp_hazard_span(
    raw: &mut Vec<crate::types::ConstructSpan1>,
    s_bp: usize,
    e_bp: usize,
    protein_len: usize,
) {
    if let Some(sp) = bp_half_open_to_codon_span1(s_bp, e_bp, protein_len) {
        raw.push(sp);
    }
}

fn collect_gc_window_hazard_codon_spans(
    dna: &[u8],
    protein_len: usize,
    raw: &mut Vec<crate::types::ConstructSpan1>,
) {
    let before_len = raw.len();
    if dna.len() >= LOCAL_GC_WINDOW_BP {
        let mut win_gc = dna[..LOCAL_GC_WINDOW_BP]
            .iter()
            .filter(|&&b| b == b'G' || b == b'C')
            .count();
        for start in 0..=(dna.len() - LOCAL_GC_WINDOW_BP) {
            if start > 0 {
                if matches!(dna[start + LOCAL_GC_WINDOW_BP - 1], b'G' | b'C') {
                    win_gc += 1;
                }
                if matches!(dna[start - 1], b'G' | b'C') {
                    win_gc -= 1;
                }
            }
            if !(13..=32).contains(&win_gc) {
                push_bp_hazard_span(
                    raw,
                    start,
                    start.saturating_add(LOCAL_GC_WINDOW_BP),
                    protein_len,
                );
            }
        }
    }
    // Always enforce overall GC bounds `[25.0%, 65.0%]` even when `dna.len() >= 50` and every
    // sliding 50-bp window stayed inside `[26%, 64%]` (e.g., 60-bp CDS with 13/60 = 21.7% GC
    // concentrated in `10..50` so all 50-bp windows hold `13/50 = 26.0%`; `INV-W9-DNA-FINALIZER-10`).
    if raw.len() == before_len {
        let (gc_pct, _, _) = compute_gc_window_stats(dna);
        let rounded_gc = (gc_pct * 10.0).round() / 10.0;
        if !(25.0..=65.0).contains(&rounded_gc) {
            push_bp_hazard_span(raw, 0, dna.len(), protein_len);
        }
    }
}

fn merge_adjacent_codon_spans(
    mut raw: Vec<crate::types::ConstructSpan1>,
) -> Vec<crate::types::ConstructSpan1> {
    if raw.is_empty() {
        return raw;
    }
    raw.sort_unstable();
    let mut merged: Vec<crate::types::ConstructSpan1> = Vec::with_capacity(raw.len());
    for sp in raw {
        if let Some(last) = merged.last_mut()
            && sp.start_1based() <= last.end_1based().saturating_add(1)
        {
            let new_end = last.end_1based().max(sp.end_1based());
            if let Some(combined) =
                crate::types::ConstructSpan1::from_raw_1based(last.start_1based(), new_end)
            {
                *last = combined;
            }
        } else {
            merged.push(sp);
        }
    }
    merged
}

/// Collects merged, sorted, 1-based inclusive amino-acid codon spans covering every unresolved
/// gene-synthesis QC hazard on `dna` (forbidden restriction sites, cryptic motifs, `>= 6 bp`
/// homopolymer runs, `>= 10 bp` direct repeats, failing 50-bp GC windows `< 25%` or `> 65%`,
/// overall GC bounds violation, and rare-codon stalls), strictly clamped to `1..=protein_len`
/// (`INV-W9-DNA-FINALIZER-10`).
#[must_use]
pub fn collect_unresolved_qc_hazard_codon_spans(
    dna: &[u8],
    protein_len: usize,
    host: DnaCodonHost,
    transl_table: DnaTranslTable,
    enzymes: &[RestrictionSiteSpec],
) -> Vec<crate::types::ConstructSpan1> {
    if protein_len == 0 || dna.is_empty() {
        return Vec::new();
    }
    let norm = normalize_dna_upper_cow(dna);
    let dna = norm.as_ref();
    let mut raw: Vec<crate::types::ConstructSpan1> = Vec::new();

    for (pos, e_idx) in find_restriction_hits(dna, enzymes) {
        let len = enzymes.get(e_idx).map_or(1, |s| s.forward.len().max(1));
        push_bp_hazard_span(&mut raw, pos, pos.saturating_add(len), protein_len);
    }
    for hit in find_cryptic_motifs(dna, host) {
        push_bp_hazard_span(
            &mut raw,
            hit.start_bp,
            hit.start_bp.saturating_add(hit.len_bp.max(1)),
            protein_len,
        );
    }
    for (pos, len) in find_homopolymer_runs(dna) {
        push_bp_hazard_span(&mut raw, pos, pos.saturating_add(len), protein_len);
    }
    for hit in find_direct_repeats(dna) {
        push_bp_hazard_span(
            &mut raw,
            hit.first_pos,
            hit.first_pos.saturating_add(hit.len_bp),
            protein_len,
        );
        push_bp_hazard_span(
            &mut raw,
            hit.second_pos,
            hit.second_pos.saturating_add(hit.len_bp),
            protein_len,
        );
    }
    let n_codons = (dna.len() / 3).min(protein_len);
    for i in 0..n_codons {
        if let Some(c) = encode_codon(dna[i * 3], dna[i * 3 + 1], dna[i * 3 + 2]) {
            let is_init_met = i == 0 && transl_table.is_start_codon(c);
            if !is_init_met && host.is_rare_codon(c) {
                push_bp_hazard_span(&mut raw, i * 3, i * 3 + 3, protein_len);
            }
        }
    }
    collect_gc_window_hazard_codon_spans(dna, protein_len, &mut raw);
    merge_adjacent_codon_spans(raw)
}

/// Mutable optimizer workspace keeping codons and flat DNA bytes strictly synchronized.
struct OptimizerState<'a> {
    residues: &'a [Residue],
    codons: Vec<u8>,
    dna: Vec<u8>,
    notes: Vec<Option<CodonEditNote>>,
    host: DnaCodonHost,
    enzymes: &'a [RestrictionSiteSpec],
}

impl<'a> OptimizerState<'a> {
    fn initialize(residues: &'a [Residue], cfg: &'a DnaOptimizeConfig) -> Result<Self, String> {
        let host = cfg.host;
        let stop_extra = if cfg.include_stop_codon { 3 } else { 0 };
        let mut codons = Vec::with_capacity(residues.len());
        let mut dna = Vec::with_capacity(residues.len() * 3 + stop_extra);
        let mut notes = vec![None; residues.len()];
        let (_, ideal_gc, _) = host.target_gc_band();
        let mut total_gc = 0usize;

        for (i, &res) in residues.iter().enumerate() {
            let Some(top_c) = host.top_codon_for_residue(res) else {
                return Err(format!(
                    "Cannot codon-optimize non-canonical residue '{}' at position {}",
                    res.to_char(),
                    i + 1
                ));
            };
            let in_pg_stretch = is_in_pg_stretch(residues, i);
            let chosen =
                choose_initial_codon(res, host, top_c, &dna, total_gc, ideal_gc, in_pg_stretch);
            let bytes = decode_codon(chosen);
            if chosen != top_c {
                let detail = if i == 0 && host.default_transl_table().is_alt_start_codon(top_c) {
                    "Avoided bacterial alternative start codon (GTG/TTG) at position 1".to_owned()
                } else {
                    "Balanced local GC/homopolymer during initialization".to_owned()
                };
                notes[i] = Some(CodonEditNote {
                    reason: DnaEditReason::SynthesisHazard,
                    detail,
                });
            }
            codons.push(chosen);
            dna.extend_from_slice(&bytes);
            total_gc += usize::from(codon_gc_count(chosen));
        }

        // Append immutable terminal stop codon before repair passes and QC (`INV-DNA-STOP-JUNCTION-QC-2`)
        // so stop-junction homopolymers, restriction sites, and repeats are repaired and audited cleanly.
        if cfg.include_stop_codon {
            dna.extend_from_slice(&decode_codon(host.preferred_stop_codon()));
        }

        Ok(Self {
            residues,
            codons,
            dna,
            notes,
            host,
            enzymes: &cfg.avoid_enzymes,
        })
    }

    #[inline]
    fn is_codon_permitted_at(&self, idx: usize, cand: u8) -> bool {
        !(idx == 0 && self.host.default_transl_table().is_alt_start_codon(cand))
    }

    #[inline]
    fn set_codon(&mut self, idx: usize, new_codon: u8, note: Option<CodonEditNote>) {
        self.codons[idx] = new_codon;
        let bytes = decode_codon(new_codon);
        let base = idx * 3;
        self.dna[base] = bytes[0];
        self.dna[base + 1] = bytes[1];
        self.dna[base + 2] = bytes[2];
        if let Some(n) = note {
            self.notes[idx] = Some(n);
        }
    }

    /// Evaluates local hazard count in a tight neighborhood around codon `idx` so local repairs
    /// never introduce new restriction sites, cryptic motifs, or homopolymers.
    fn local_hazard_penalty(&self, idx: usize) -> u32 {
        let base = idx * 3;
        let max_motif: usize = if self.host.is_prokaryotic() { 6 } else { 10 };
        let mut radius = max_motif.saturating_sub(1);
        for spec in self.enzymes {
            radius = radius.max(spec.forward.len().saturating_sub(1));
        }
        let win_start = base.saturating_sub(radius);
        let win_end = (base + 3 + radius).min(self.dna.len());
        let slice = &self.dna[win_start..win_end];
        let mut pen = 0u32;
        for spec in self.enzymes {
            let mlen = spec.forward.len();
            if mlen > 0 && mlen <= slice.len() {
                let fwd0 = spec.forward[0];
                let rev0 = spec.revcomp[0];
                for p in 0..=(slice.len() - mlen) {
                    let b = slice[p];
                    if (b == fwd0 && &slice[p..p + mlen] == spec.forward.as_slice())
                        || (b == rev0 && &slice[p..p + mlen] == spec.revcomp.as_slice())
                    {
                        pen += 100;
                    }
                }
            }
        }
        pen += count_cryptic_motifs(slice, self.host).min(10) * 80;
        pen += count_homopolymer_runs(slice).min(10) * 60;
        pen
    }

    /// Relaxes 5'-mRNA secondary-structure proxy (first `36 bp` = 12 codons; lightweight
    /// Watson–Crick + `G:U` wobble stem-length & 5'-GC proxy motivated by Kudla et al. 2009 /
    /// Goodman et al. 2013, rather than full Turner RNA $\Delta G_{\text{fold}}$) by preferring
    /// lower-GC, non-rare synonyms (`w >= 0.35`) whenever a `>= 5 bp` stem or `> 50%` 5' GC is
    /// detected.
    fn relax_five_prime_hairpin(&mut self) {
        let max_codons = self.codons.len().min(FIVE_PRIME_REGION_BP / 3);
        if max_codons < 4 {
            return;
        }
        for _ in 0..6 {
            let cur_stem = five_prime_max_hairpin_stem_bp(&self.dna);
            let prefix_len = max_codons * 3;
            let gc_cnt = self.dna[..prefix_len]
                .iter()
                .filter(|&&b| b == b'G' || b == b'C')
                .count();
            let gc_high = gc_cnt * 2 > prefix_len; // > 50% GC in 5' 36 bp
            if cur_stem <= 4 && !gc_high {
                break;
            }
            let mut best_move: Option<(i32, usize, u8)> = None;
            for idx in 1..max_codons {
                let orig = self.codons[idx];
                let orig_gc = i32::from(codon_gc_count(orig));
                let orig_pen = self.local_hazard_penalty(idx);
                for &cand in synonymous_codons_for_residue(self.residues[idx]) {
                    if cand == orig
                        || self.host.weight_q10000(cand) < 3_500
                        || self.creates_triple_verbatim_codon_run(idx, cand)
                    {
                        continue;
                    }
                    self.set_codon(idx, cand, None);
                    let new_pen = self.local_hazard_penalty(idx);
                    if new_pen > orig_pen {
                        continue;
                    }
                    let new_stem = five_prime_max_hairpin_stem_bp(&self.dna);
                    let stem_gain = (i32::from(cur_stem) - i32::from(new_stem)) * 40;
                    let gc_gain = (orig_gc - i32::from(codon_gc_count(cand))) * 10;
                    let gain = stem_gain + if gc_high { gc_gain } else { 0 };
                    if gain > 0 && best_move.is_none_or(|(bg, _, _)| gain > bg) {
                        best_move = Some((gain, idx, cand));
                    }
                }
                self.set_codon(idx, orig, None);
            }
            if let Some((_, idx, cand)) = best_move {
                let starts_with_start_codon = self
                    .codons
                    .first()
                    .is_some_and(|&c| self.host.default_transl_table().is_start_codon(c));
                let detail = if starts_with_start_codon {
                    "Relaxed 5' mRNA hairpin / GC around start codon"
                } else {
                    "Relaxed 5' mRNA hairpin / GC at 5' end"
                };
                self.set_codon(
                    idx,
                    cand,
                    Some(CodonEditNote {
                        reason: DnaEditReason::SynthesisHazard,
                        detail: detail.to_owned(),
                    }),
                );
            } else {
                break;
            }
        }
    }

    /// Attempts to repair a single span `[span_start..span_start + span_len]` by selecting the
    /// highest-weight synonymous codon substitution inside the overlapping codon indices that
    /// strictly reduces [`Self::local_hazard_penalty`].
    fn try_repair_span(
        &mut self,
        span_start: usize,
        span_len: usize,
        reason: DnaEditReason,
        detail: String,
    ) -> bool {
        #[derive(Clone, Copy)]
        struct RepairCandidate {
            clears_hazard: bool,
            non_rare: bool,
            reduction: u32,
            weight: u16,
            idx: usize,
            codon: u8,
        }
        impl RepairCandidate {
            const fn rank(self) -> (bool, bool, u32, u16) {
                (
                    self.clears_hazard,
                    self.non_rare,
                    self.reduction,
                    self.weight,
                )
            }
        }

        let last_codon_idx = self.codons.len().saturating_sub(1);
        let c_start = (span_start / 3).min(last_codon_idx);
        let c_end = ((span_start + span_len).saturating_sub(1) / 3).min(last_codon_idx);
        let mut best: Option<RepairCandidate> = None;

        for idx in c_start..=c_end {
            let orig = self.codons[idx];
            let orig_pen = self.local_hazard_penalty(idx);
            for &cand in synonymous_codons_for_residue(self.residues[idx]) {
                if cand == orig || !self.is_codon_permitted_at(idx, cand) {
                    continue;
                }
                let w = self.host.weight_q10000(cand);
                let non_rare = !self.host.is_rare_codon(cand);
                self.set_codon(idx, cand, None);
                let new_pen = self.local_hazard_penalty(idx);
                if new_pen < orig_pen {
                    let candidate = RepairCandidate {
                        clears_hazard: new_pen == 0,
                        non_rare,
                        reduction: orig_pen - new_pen,
                        weight: w,
                        idx,
                        codon: cand,
                    };
                    if best.is_none_or(|b| candidate.rank() > b.rank()) {
                        best = Some(candidate);
                    }
                }
            }
            self.set_codon(idx, orig, None);
        }

        if let Some(chosen) = best {
            self.set_codon(
                chosen.idx,
                chosen.codon,
                Some(CodonEditNote { reason, detail }),
            );
            true
        } else {
            false
        }
    }

    #[inline]
    fn creates_triple_verbatim_codon_run(&self, idx: usize, cand: u8) -> bool {
        (idx >= 2 && self.codons[idx - 1] == cand && self.codons[idx - 2] == cand)
            || (idx + 2 < self.codons.len()
                && self.codons[idx + 1] == cand
                && self.codons[idx + 2] == cand)
            || (idx >= 1
                && idx + 1 < self.codons.len()
                && self.codons[idx - 1] == cand
                && self.codons[idx + 1] == cand)
    }

    /// Smooths any 50-bp sliding window with GC `< 25%` (`< 13/50`) or `> 65%` (`> 32/50`).
    fn repair_extreme_gc_windows(&mut self) -> bool {
        if self.dna.len() < LOCAL_GC_WINDOW_BP {
            return false;
        }
        let mut changed = false;
        let mut win_start = 0usize;
        let mut win_gc = self.dna[..LOCAL_GC_WINDOW_BP]
            .iter()
            .filter(|&&b| b == b'G' || b == b'C')
            .count();
        while win_start + LOCAL_GC_WINDOW_BP <= self.dna.len() {
            let dir: i8 = if win_gc < 13 {
                1 // need more GC
            } else if win_gc > 32 {
                -1 // need less GC
            } else {
                if win_start + LOCAL_GC_WINDOW_BP < self.dna.len() {
                    if matches!(self.dna[win_start + LOCAL_GC_WINDOW_BP], b'G' | b'C') {
                        win_gc += 1;
                    }
                    if matches!(self.dna[win_start], b'G' | b'C') {
                        win_gc -= 1;
                    }
                }
                win_start += 1;
                continue;
            };
            let last_codon_idx = self.codons.len().saturating_sub(1);
            let win_end = win_start + LOCAL_GC_WINDOW_BP;
            let c_start = (win_start / 3).min(last_codon_idx);
            let c_end = ((win_end - 1) / 3).min(last_codon_idx);
            let mut best: Option<(i32, usize, u8)> = None;
            for idx in c_start..=c_end {
                let orig = self.codons[idx];
                let orig_pen = self.local_hazard_penalty(idx);
                for &cand in synonymous_codons_for_residue(self.residues[idx]) {
                    if cand == orig || !self.is_codon_permitted_at(idx, cand) {
                        continue;
                    }
                    // Compute GC delta strictly over bases inside `[win_start, win_end)` so
                    // split boundary codons never mutate an out-of-window wobble base
                    // (`INV-DNA-WINDOW-CLIP-1`).
                    let delta_gc = window_codon_gc_delta(orig, cand, idx * 3, win_start, win_end)
                        * i32::from(dir);
                    if delta_gc <= 0 {
                        continue;
                    }
                    if self.host.is_rare_codon(cand)
                        || self.creates_triple_verbatim_codon_run(idx, cand)
                    {
                        continue;
                    }
                    let w = i32::from(self.host.weight_q10000(cand));
                    self.set_codon(idx, cand, None);
                    if self.local_hazard_penalty(idx) <= orig_pen {
                        let score = delta_gc * 10_000 + w;
                        if best.is_none_or(|(bs, _, _)| score > bs) {
                            best = Some((score, idx, cand));
                        }
                    }
                }
                self.set_codon(idx, orig, None);
            }
            if let Some((_, idx, cand)) = best {
                let label = if dir > 0 {
                    "Raised 50-bp local GC window >= 25%"
                } else {
                    "Lowered 50-bp local GC window <= 65%"
                };
                self.set_codon(
                    idx,
                    cand,
                    Some(CodonEditNote {
                        reason: DnaEditReason::SynthesisHazard,
                        detail: label.to_owned(),
                    }),
                );
                win_gc = self.dna[win_start..win_start + LOCAL_GC_WINDOW_BP]
                    .iter()
                    .filter(|&&b| b == b'G' || b == b'C')
                    .count();
                changed = true;
            } else {
                if win_start + LOCAL_GC_WINDOW_BP < self.dna.len() {
                    if matches!(self.dna[win_start + LOCAL_GC_WINDOW_BP], b'G' | b'C') {
                        win_gc += 1;
                    }
                    if matches!(self.dna[win_start], b'G' | b'C') {
                        win_gc -= 1;
                    }
                }
                win_start += 1;
            }
        }
        changed
    }

    /// Returns `true` iff every 50-bp sliding window overlapping codon `idx` remains within
    /// standard gene-synthesis local GC bounds (`13..=32` GC bases, i.e. `26%..=64%`).
    fn codon_keeps_local_gc_windows_in_bounds(&self, idx: usize) -> bool {
        let n = self.dna.len();
        if n < LOCAL_GC_WINDOW_BP {
            return true;
        }
        let base = idx * 3;
        let first_start = (base + 3).saturating_sub(LOCAL_GC_WINDOW_BP);
        let last_start = base.min(n - LOCAL_GC_WINDOW_BP);
        let mut win_gc = self.dna[first_start..first_start + LOCAL_GC_WINDOW_BP]
            .iter()
            .filter(|&&b| b == b'G' || b == b'C')
            .count();
        if !(13..=32).contains(&win_gc) {
            return false;
        }
        for s in (first_start + 1)..=last_start {
            if matches!(self.dna[s + LOCAL_GC_WINDOW_BP - 1], b'G' | b'C') {
                win_gc += 1;
            }
            if matches!(self.dna[s - 1], b'G' | b'C') {
                win_gc -= 1;
            }
            if !(13..=32).contains(&win_gc) {
                return false;
            }
        }
        true
    }

    /// Collects stack-allocated synonymous repair candidates capable of strictly breaking `hit`
    /// without increasing local hazard penalties (`INV-DNA-WINDOW-CLIP-1`, `INV-W1A-REPEAT-REPAIR-3`).
    fn collect_repeat_repair_candidates(
        &mut self,
        hit: DirectRepeatHit,
    ) -> ([RepeatRepairCandidate; MAX_REPEAT_REPAIR_CANDIDATES], usize) {
        let mut candidates = [RepeatRepairCandidate::default(); MAX_REPEAT_REPAIR_CANDIDATES];
        let mut n_cand = 0usize;
        let last_codon_idx = self.codons.len().saturating_sub(1);
        for copy_start in [hit.second_pos, hit.first_pos] {
            let c_start = (copy_start / 3).min(last_codon_idx);
            let c_end = ((copy_start + hit.len_bp - 1) / 3).min(last_codon_idx);
            for idx in c_start..=c_end {
                let orig = self.codons[idx];
                let orig_pen = self.local_hazard_penalty(idx);
                for &cand in synonymous_codons_for_residue(self.residues[idx]) {
                    if cand == orig || !self.is_codon_permitted_at(idx, cand) {
                        continue;
                    }
                    let w = self.host.weight_q10000(cand);
                    let usage = if self.host.is_rare_codon(cand) {
                        CodonUsageClass::Rare
                    } else {
                        CodonUsageClass::NonRare
                    };
                    self.set_codon(idx, cand, None);
                    // Require the substitution to strictly break the full repeat span so split
                    // boundary codons never admit out-of-window wobble no-ops (`INV-DNA-WINDOW-CLIP-1`).
                    let lhs = &self.dna[hit.first_pos..hit.first_pos + hit.len_bp];
                    let rhs = &self.dna[hit.second_pos..hit.second_pos + hit.len_bp];
                    let breaks_repeat = lhs != rhs;
                    if breaks_repeat
                        && self.local_hazard_penalty(idx) <= orig_pen
                        && n_cand < candidates.len()
                    {
                        let subrepeat_clearance = if hit.tier == DirectRepeatTier::Global18Bp
                            && breaks_all_10bp_subrepeats(lhs, rhs)
                        {
                            SubrepeatClearance::ClearsAll10Bp
                        } else {
                            SubrepeatClearance::Partial
                        };
                        let gc_safety = if self.codon_keeps_local_gc_windows_in_bounds(idx) {
                            LocalGcSafety::Safe
                        } else {
                            LocalGcSafety::OutOfBounds
                        };
                        candidates[n_cand] = RepeatRepairCandidate {
                            quality: RepeatRepairQuality::classify(
                                usage,
                                gc_safety,
                                subrepeat_clearance,
                            ),
                            weight_q10000: w,
                            codon_idx: idx,
                            codon: cand,
                        };
                        n_cand += 1;
                    }
                }
                self.set_codon(idx, orig, None);
            }
            if candidates[..n_cand].iter().any(|c| c.quality.is_non_rare()) {
                break;
            }
        }
        (candidates, n_cand)
    }

    /// Breaks two-tier exact direct repeats (Tier 1 local `>= 10 bp` within `<= 160 bp`; Tier 2
    /// global `>= 18 bp`) by mutating a synonymous codon inside either copy.
    ///
    /// Prioritizes substitutions that keep overlapping 50-bp GC windows within standard gene-synthesis bounds
    /// (`26%..=64%`), prefers central breaks on `18 bp` repeats that also clear all `10 bp` local
    /// sub-repeats in one edit, and uses a deterministic `(second_pos, pass_idx)` diversity offset
    /// across top non-rare synonyms so multi-copy tandem repeats diversify without oscillating
    /// against [`Self::repair_extreme_gc_windows`].
    fn repair_direct_repeats(&mut self, pass_idx: usize) -> bool {
        let repeats = find_direct_repeats(&self.dna);
        if repeats.is_empty() {
            return false;
        }
        let mut changed = false;
        for hit in repeats {
            if self.dna[hit.first_pos..hit.first_pos + hit.len_bp]
                != self.dna[hit.second_pos..hit.second_pos + hit.len_bp]
            {
                continue;
            }
            let (mut candidates, n_cand) = self.collect_repeat_repair_candidates(hit);
            if n_cand > 0 {
                candidates[..n_cand].sort_unstable_by(|a, b| {
                    b.quality
                        .cmp(&a.quality)
                        .then(b.weight_q10000.cmp(&a.weight_q10000))
                        .then(a.codon_idx.cmp(&b.codon_idx))
                });
                let non_rare_gc_cnt = candidates[..n_cand]
                    .iter()
                    .filter(|c| c.quality.is_non_rare_gc_safe())
                    .count();
                let non_rare_cnt = candidates[..n_cand]
                    .iter()
                    .filter(|c| c.quality.is_non_rare())
                    .count();
                // Prefer non-rare synonyms with diversity across all non-rare choices (including
                // all 4 non-rare Pro/Gly codons when available so Pro/Gly-rich linkers break
                // tandem repeats cleanly without rare-codon stalls, `INV-W7-14`); when no non-rare
                // synonym can break the repeat, fall back deterministically to the single
                // highest-weight synonym (`top_k = 1`).
                let pick = if non_rare_gc_cnt > 0 {
                    let top_k = non_rare_gc_cnt.min(8);
                    ((hit.second_pos / 3).wrapping_mul(7).wrapping_add(pass_idx)) % top_k
                } else if non_rare_cnt > 0 {
                    let top_k = non_rare_cnt.min(8);
                    ((hit.second_pos / 3).wrapping_mul(7).wrapping_add(pass_idx)) % top_k
                } else {
                    0
                };
                let chosen = candidates[pick];
                self.set_codon(
                    chosen.codon_idx,
                    chosen.codon,
                    Some(CodonEditNote {
                        reason: DnaEditReason::SynthesisHazard,
                        detail: hit.tier.repaired_detail().to_owned(),
                    }),
                );
                changed = true;
            }
        }
        changed
    }

    fn run_repair_passes(&mut self) {
        self.relax_five_prime_hairpin();
        for pass_idx in 0..MAX_REPAIR_PASSES {
            let mut changed = false;
            let res_hits = find_restriction_hits(&self.dna, self.enzymes);
            for (pos, e_idx) in res_hits {
                let spec = &self.enzymes[e_idx];
                if self.try_repair_span(
                    pos,
                    spec.forward.len(),
                    DnaEditReason::RestrictionSite,
                    format!("Broke {} restriction site", spec.name),
                ) {
                    changed = true;
                }
            }
            let cryptic_hits = find_cryptic_motifs(&self.dna, self.host);
            for hit in cryptic_hits {
                if self.try_repair_span(
                    hit.start_bp,
                    hit.len_bp,
                    DnaEditReason::CrypticRbsOrSplice,
                    format!("Broke {}", hit.label),
                ) {
                    changed = true;
                }
            }
            let homopolymers = find_homopolymer_runs(&self.dna);
            for (pos, len) in homopolymers {
                if self.try_repair_span(
                    pos,
                    len,
                    DnaEditReason::SynthesisHazard,
                    format!("Broke {len}-bp homopolymer run"),
                ) {
                    changed = true;
                }
            }
            if self.repair_extreme_gc_windows() {
                changed = true;
            }
            if self.repair_direct_repeats(pass_idx) {
                changed = true;
            }
            if !changed {
                break;
            }
        }
    }
}

#[inline]
fn is_in_pg_stretch(residues: &[Residue], idx: usize) -> bool {
    if !matches!(residues.get(idx), Some(Residue::P | Residue::G)) {
        return false;
    }
    let mut s = idx;
    while s > 0 && matches!(residues[s - 1], Residue::P | Residue::G) {
        s -= 1;
    }
    let mut e = idx + 1;
    while e < residues.len() && matches!(residues[e], Residue::P | Residue::G) {
        e += 1;
    }
    e - s >= 3
}

fn choose_initial_codon(
    res: Residue,
    host: DnaCodonHost,
    top_c: u8,
    prefix_dna: &[u8],
    total_gc: usize,
    ideal_gc: f32,
    in_pg_stretch: bool,
) -> u8 {
    let syns = synonymous_codons_for_residue(res);
    if syns.len() <= 1 {
        return top_c;
    }
    let cur_len = prefix_dna.len();
    let is_codon0 = cur_len == 0;
    let transl_table = host.default_transl_table();
    let mut best_c: Option<u8> = None;
    let mut best_score = f32::NEG_INFINITY;

    let prev1_pg = if in_pg_stretch && cur_len >= 3 {
        encode_codon(
            prefix_dna[cur_len - 3],
            prefix_dna[cur_len - 2],
            prefix_dna[cur_len - 1],
        )
    } else {
        None
    };
    let prev2_pg = if in_pg_stretch && cur_len >= 6 {
        encode_codon(
            prefix_dna[cur_len - 6],
            prefix_dna[cur_len - 5],
            prefix_dna[cur_len - 4],
        )
    } else {
        None
    };

    for &cand in syns {
        if is_codon0 && transl_table.is_alt_start_codon(cand) {
            continue;
        }
        let w_q = host.weight_q10000(cand);
        // On Pro/Gly stretches (>= 3 consecutive P/G residues, where all 4 codons are `CC*`/`GG*`
        // and homopolymer/tandem-repeat risk is elevated), admit every host-non-rare synonym
        // (`!host.is_rare_codon`) so the initializer rotates across all 4 non-rare codons while
        // preserving optimal HEG codons on isolated `GG`/`PP` dipeptides (`INV-W7-14`).
        let min_init_ok = if in_pg_stretch {
            !host.is_rare_codon(cand)
        } else {
            w_q >= 3_000
        };
        if !min_init_ok {
            continue;
        }
        let b = decode_codon(cand);
        // Check if appending `b` creates a >= 5-bp homopolymer tail or repeats the immediately
        // preceding Pro/Gly codon verbatim.
        let mut homopolymer_pen = 0.0f32;
        if cur_len >= 3 {
            let mut tail = [0u8; 7];
            let tail_take = cur_len.min(4);
            tail[..tail_take].copy_from_slice(&prefix_dna[cur_len - tail_take..]);
            tail[tail_take] = b[0];
            tail[tail_take + 1] = b[1];
            tail[tail_take + 2] = b[2];
            if has_run_ge(&tail[..tail_take + 3], 5) {
                homopolymer_pen = 4.0;
            }
        }
        if prev1_pg == Some(cand) {
            homopolymer_pen += 1.25;
        }
        if prev2_pg == Some(cand) {
            homopolymer_pen += 0.60;
        }
        let new_gc_pct = ((total_gc + usize::from(codon_gc_count(cand))) as f32) * 100.0
            / ((cur_len + 3) as f32);
        let gc_pen = if cur_len >= 24 {
            ((new_gc_pct - ideal_gc).abs() * 0.015).min(0.35)
        } else {
            0.0
        };
        let score = f32::from(w_q) * 1e-4 - homopolymer_pen - gc_pen;
        if score > best_score {
            best_score = score;
            best_c = Some(cand);
        }
    }
    best_c.unwrap_or_else(|| {
        syns.iter()
            .copied()
            .filter(|&c| !(is_codon0 && transl_table.is_alt_start_codon(c)))
            .max_by_key(|&c| host.weight_q10000(c))
            .unwrap_or(top_c)
    })
}

/// Computes the signed GC-base count change (`-3..=+3`) from substituting `orig -> cand` at
/// `codon_base_start`, clipped strictly to the base positions intersecting `[win_start, win_end)`
/// (`INV-DNA-WINDOW-CLIP-1`).
#[inline]
fn window_codon_gc_delta(
    orig: u8,
    cand: u8,
    codon_base_start: usize,
    win_start: usize,
    win_end: usize,
) -> i32 {
    let lo = win_start.saturating_sub(codon_base_start).min(3);
    let hi = win_end
        .min(codon_base_start + 3)
        .saturating_sub(codon_base_start)
        .min(3);
    if lo >= hi {
        return 0;
    }
    let orig_b = decode_codon(orig);
    let cand_b = decode_codon(cand);
    let mut delta = 0i32;
    for k in lo..hi {
        if matches!(cand_b[k], b'G' | b'C') {
            delta += 1;
        }
        if matches!(orig_b[k], b'G' | b'C') {
            delta -= 1;
        }
    }
    delta
}

#[inline]
fn has_run_ge(slice: &[u8], min_len: usize) -> bool {
    let mut run = 1usize;
    for i in 1..slice.len() {
        if slice[i] == slice[i - 1] {
            run += 1;
            if run >= min_len {
                return true;
            }
        } else {
            run = 1;
        }
    }
    false
}

fn collect_glass_box_edits(
    state: &OptimizerState<'_>,
    orig_cds_codons: Option<&[u8]>,
    wt_residues: Option<&[Residue]>,
) -> Vec<DnaEditSpanDto> {
    let mut edits = Vec::new();
    for (idx, &opt_c) in state.codons.iter().enumerate() {
        let pos1 = u16::try_from(idx + 1).unwrap_or(u16::MAX);
        let res = state.residues[idx];
        let aa_str = res.to_char().to_string();
        let is_rescue_mut = wt_residues
            .and_then(|wt| wt.get(idx).copied())
            .is_some_and(|w| w != res);

        if let Some(orig_slice) = orig_cds_codons
            && let Some(&orig_c) = orig_slice.get(idx)
        {
            if orig_c != opt_c || is_rescue_mut {
                let (reason, detail) = if is_rescue_mut {
                    let wt_ch = wt_residues
                        .and_then(|wt| wt.get(idx).copied())
                        .map_or('?', Residue::to_char);
                    (
                        DnaEditReason::RescueMutation,
                        format!("Rescue mutation {wt_ch}{pos1}{aa_str}"),
                    )
                } else if let Some(ref note) = state.notes[idx] {
                    (note.reason, note.detail.clone())
                } else if state.host.is_rare_codon(orig_c) {
                    (
                        DnaEditReason::RareCodon,
                        format!(
                            "Replaced rare codon {} (w={:.2}) with host-optimal {}",
                            codon_str(orig_c),
                            state.host.weight(orig_c),
                            codon_str(opt_c)
                        ),
                    )
                } else {
                    (
                        DnaEditReason::CodonUsageUpgrade,
                        format!(
                            "Upgraded {} -> {} for {}",
                            codon_str(orig_c),
                            codon_str(opt_c),
                            state.host.display_label()
                        ),
                    )
                };
                edits.push(DnaEditSpanDto {
                    codon_pos1: pos1,
                    aa: aa_str,
                    from_codon: codon_str(orig_c).to_owned(),
                    to_codon: codon_str(opt_c).to_owned(),
                    reason,
                    detail,
                });
            }
            continue;
        }

        // Protein-only mode: report rescue mutations and any codon steered away from host #1 codon.
        let top_c = state.host.top_codon_for_residue(res).unwrap_or(opt_c);
        if is_rescue_mut {
            let wt_ch = wt_residues
                .and_then(|wt| wt.get(idx).copied())
                .map_or('?', Residue::to_char);
            edits.push(DnaEditSpanDto {
                codon_pos1: pos1,
                aa: aa_str.clone(),
                from_codon: codon_str(top_c).to_owned(),
                to_codon: codon_str(opt_c).to_owned(),
                reason: DnaEditReason::RescueMutation,
                detail: format!("Rescue mutation {wt_ch}{pos1}{aa_str}"),
            });
        } else if opt_c != top_c {
            let (reason, detail) = state.notes[idx].as_ref().map_or_else(
                || {
                    (
                        DnaEditReason::SynthesisHazard,
                        "Steered synonym for synthesis compliance".to_owned(),
                    )
                },
                |n| (n.reason, n.detail.clone()),
            );
            edits.push(DnaEditSpanDto {
                codon_pos1: pos1,
                aa: aa_str,
                from_codon: codon_str(top_c).to_owned(),
                to_codon: codon_str(opt_c).to_owned(),
                reason,
                detail,
            });
        }
    }

    append_unresolved_hazard_spans(state, &mut edits);
    edits
}

fn append_unresolved_hazard_spans(state: &OptimizerState<'_>, edits: &mut Vec<DnaEditSpanDto>) {
    let mut seen_unresolved = vec![false; state.codons.len()];
    for (pos, e_idx) in find_restriction_hits(&state.dna, state.enzymes) {
        let c_idx = (pos / 3).min(state.codons.len().saturating_sub(1));
        push_unresolved_span(
            state,
            c_idx,
            format!(
                "Unavoidable {} restriction site in synonymous space",
                state.enzymes[e_idx].name
            ),
            &mut seen_unresolved,
            edits,
        );
    }
    for hit in find_cryptic_motifs(&state.dna, state.host) {
        let c_idx = (hit.start_bp / 3).min(state.codons.len().saturating_sub(1));
        push_unresolved_span(
            state,
            c_idx,
            format!("Unavoidable {}", hit.label),
            &mut seen_unresolved,
            edits,
        );
    }
    for (pos, len) in find_homopolymer_runs(&state.dna) {
        let c_idx = (pos / 3).min(state.codons.len().saturating_sub(1));
        push_unresolved_span(
            state,
            c_idx,
            format!("Unavoidable {len}-bp homopolymer run"),
            &mut seen_unresolved,
            edits,
        );
    }
    for hit in find_direct_repeats(&state.dna) {
        let c_idx = (hit.second_pos / 3).min(state.codons.len().saturating_sub(1));
        push_unresolved_span(
            state,
            c_idx,
            hit.tier.unresolved_detail().to_owned(),
            &mut seen_unresolved,
            edits,
        );
    }
    if state.dna.len() >= LOCAL_GC_WINDOW_BP {
        let mut win_gc = state.dna[..LOCAL_GC_WINDOW_BP]
            .iter()
            .filter(|&&b| b == b'G' || b == b'C')
            .count();
        let mut last_gc_flag_bp: Option<usize> = None;
        for start in 0..=(state.dna.len() - LOCAL_GC_WINDOW_BP) {
            if start > 0 {
                if matches!(state.dna[start + LOCAL_GC_WINDOW_BP - 1], b'G' | b'C') {
                    win_gc += 1;
                }
                if matches!(state.dna[start - 1], b'G' | b'C') {
                    win_gc -= 1;
                }
            }
            if !(13..=32).contains(&win_gc)
                && last_gc_flag_bp.is_none_or(|prev| start >= prev + LOCAL_GC_WINDOW_BP)
            {
                let c_idx = (start / 3).min(state.codons.len().saturating_sub(1));
                let detail = if win_gc < 13 {
                    format!("Unavoidable low 50-bp GC window ({}%)", win_gc * 2)
                } else {
                    format!("Unavoidable high 50-bp GC window ({}%)", win_gc * 2)
                };
                push_unresolved_span(state, c_idx, detail, &mut seen_unresolved, edits);
                last_gc_flag_bp = Some(start);
            }
        }
    }
}

fn push_unresolved_span(
    state: &OptimizerState<'_>,
    c_idx: usize,
    detail: String,
    seen_unresolved: &mut [bool],
    edits: &mut Vec<DnaEditSpanDto>,
) {
    let Some(slot) = seen_unresolved.get_mut(c_idx) else {
        return;
    };
    if *slot {
        return;
    }
    *slot = true;
    let pos1 = u16::try_from(c_idx + 1).unwrap_or(u16::MAX);
    let codon_s = codon_str(state.codons[c_idx]).to_owned();
    edits.push(DnaEditSpanDto {
        codon_pos1: pos1,
        aa: state.residues[c_idx].to_char().to_string(),
        from_codon: codon_s.clone(),
        to_codon: codon_s,
        reason: DnaEditReason::UnresolvedHazard,
        detail,
    });
}

/// Runs deterministic multi-objective synonymous codon optimization, gene-synthesis QC,
/// glass-box edit annotation, and `Owczarzy` (2008) / `SantaLucia` (1998) PCR cloning primer
/// design (`INV-DNA-CODON-OPT-1`).
///
/// # Errors
/// Fails closed if `protein_residues` is empty, exceeds `16,384 aa`, contains non-canonical
/// residues (`X/B/Z/J/U/O`), or if `GibsonCustom` overhangs fail validation.
pub fn optimize_coding_dna(
    input: &DnaOptimizeInput<'_>,
) -> Result<DnaOptimizationResultDto, String> {
    if input.protein_residues.is_empty() {
        return Err("Cannot optimize empty protein sequence".to_owned());
    }
    if input.protein_residues.len() > MAX_DNA_OPTIMIZE_AA {
        return Err(format!(
            "Protein length {} aa exceeds maximum {MAX_DNA_OPTIMIZE_AA} aa for codon optimization",
            input.protein_residues.len()
        ));
    }

    let cfg = &input.config;
    let transl_table = cfg.host.default_transl_table();
    let mut state = OptimizerState::initialize(input.protein_residues, cfg)?;
    state.run_repair_passes();

    // Parse optional original CDS DNA strictly when its length matches `3 * protein_residues.len()`.
    let orig_cds_clean: Option<(Vec<u8>, Vec<u8>)> = input.original_cds_dna.and_then(|raw| {
        let bytes: Vec<u8> = raw
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .map(|b| {
                let up = b.to_ascii_uppercase();
                if up == b'U' { b'T' } else { up }
            })
            .collect();
        if bytes.len() != input.protein_residues.len() * 3 {
            return None;
        }
        let mut orig_codons = Vec::with_capacity(input.protein_residues.len());
        for i in 0..input.protein_residues.len() {
            let c = encode_codon(bytes[i * 3], bytes[i * 3 + 1], bytes[i * 3 + 2])?;
            orig_codons.push(c);
        }
        Some((bytes, orig_codons))
    });

    let before_qc = orig_cds_clean.as_ref().map(|(orig_bytes, _)| {
        evaluate_dna_qc(orig_bytes, cfg.host, transl_table, &cfg.avoid_enzymes)
    });
    let after_qc = evaluate_dna_qc(&state.dna, cfg.host, transl_table, &cfg.avoid_enzymes);
    let edits = collect_glass_box_edits(
        &state,
        orig_cds_clean.as_ref().map(|(_, c)| c.as_slice()),
        input.wt_protein_residues,
    );
    let edits_total_count = u32::try_from(edits.len()).unwrap_or(u32::MAX);

    let optimized_dna = String::from_utf8(state.dna)
        .map_err(|e| format!("Internal UTF-8 DNA encoding error: {e}"))?;
    let length_bp = optimized_dna.len();

    let (forward_primer, reverse_primer) = design_cloning_primers(
        &optimized_dna,
        cfg.overhang_preset,
        cfg.custom_fwd_overhang.as_deref(),
        cfg.custom_rev_overhang.as_deref(),
    )?;

    Ok(DnaOptimizationResultDto {
        host: cfg.host,
        transl_table,
        optimized_dna: Some(optimized_dna),
        length_bp,
        includes_stop_codon: cfg.include_stop_codon,
        dna_spilled: false,
        before_qc,
        after_qc,
        edits_total_count,
        edits_summary: None,
        edits,
        forward_primer,
        reverse_primer,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeat_repair_quality_order_matches_priority_hierarchy() {
        let ordered = [
            RepeatRepairQuality::classify(
                CodonUsageClass::Rare,
                LocalGcSafety::OutOfBounds,
                SubrepeatClearance::Partial,
            ),
            RepeatRepairQuality::classify(
                CodonUsageClass::Rare,
                LocalGcSafety::OutOfBounds,
                SubrepeatClearance::ClearsAll10Bp,
            ),
            RepeatRepairQuality::classify(
                CodonUsageClass::Rare,
                LocalGcSafety::Safe,
                SubrepeatClearance::Partial,
            ),
            RepeatRepairQuality::classify(
                CodonUsageClass::Rare,
                LocalGcSafety::Safe,
                SubrepeatClearance::ClearsAll10Bp,
            ),
            RepeatRepairQuality::classify(
                CodonUsageClass::NonRare,
                LocalGcSafety::OutOfBounds,
                SubrepeatClearance::Partial,
            ),
            RepeatRepairQuality::classify(
                CodonUsageClass::NonRare,
                LocalGcSafety::OutOfBounds,
                SubrepeatClearance::ClearsAll10Bp,
            ),
            RepeatRepairQuality::classify(
                CodonUsageClass::NonRare,
                LocalGcSafety::Safe,
                SubrepeatClearance::Partial,
            ),
            RepeatRepairQuality::classify(
                CodonUsageClass::NonRare,
                LocalGcSafety::Safe,
                SubrepeatClearance::ClearsAll10Bp,
            ),
        ];
        for w in ordered.windows(2) {
            assert!(w[0] < w[1]);
        }
        assert!(ordered[..4].iter().all(|q| !q.is_non_rare()));
        assert!(ordered[4..].iter().all(|q| q.is_non_rare()));
        assert!(ordered[..6].iter().all(|q| !q.is_non_rare_gc_safe()));
        assert!(ordered[6..].iter().all(|q| q.is_non_rare_gc_safe()));
    }

    #[test]
    fn overall_gc_failure_on_60bp_cds_with_passing_50bp_windows_emits_hazard_span() {
        // 60 bp (20 codons): 10 bp AT-only + 40 bp with 13 GC + 10 bp AT-only.
        // Every 50-bp window holds 13/50 = 26.0% GC (passes `13..=32`), yet overall GC is
        // 13/60 = 21.7% < 25.0%, so `is_synthesis_ready()` is false and hazard spans must be non-empty.
        let mut dna: Vec<u8> = (0..60)
            .map(|i| if i % 2 == 0 { b'A' } else { b'T' })
            .collect();
        for i in 0..13usize {
            dna[10 + i * 3] = if i % 2 == 0 { b'G' } else { b'C' };
        }
        let (gc_pct, min_w, max_w) = compute_gc_window_stats(&dna);
        assert!(gc_pct < 25.0, "overall gc_pct={gc_pct} must be < 25%");
        assert!(
            min_w >= 25.0 && max_w <= 65.0,
            "all 50-bp windows must stay inside [25, 65]%: [{min_w}, {max_w}]"
        );
        let qc = evaluate_dna_qc(&dna, DnaCodonHost::EColiK12, DnaTranslTable::Standard1, &[]);
        assert!(!qc.is_synthesis_ready());
        let mut gc_only_spans = Vec::new();
        collect_gc_window_hazard_codon_spans(&dna, 20, &mut gc_only_spans);
        assert!(
            !gc_only_spans.is_empty(),
            "overall GC violation on >=50bp CDS must emit bounded GC codon hazard span even when all 50bp windows pass"
        );
        let spans = collect_unresolved_qc_hazard_codon_spans(
            &dna,
            20,
            DnaCodonHost::EColiK12,
            DnaTranslTable::Standard1,
            &[],
        );
        assert!(!spans.is_empty());
    }

    #[test]
    fn five_prime_hairpin_detects_gu_wobble_stem_and_rejects_non_acgt() {
        // Pure G:U (DNA G:T) wobble hairpin: 6-bp GGGGG-T / A-TTTTT-like wobble pair
        // `5'-ATGGGGTGGAAACTTTCCCT-3'`: `GGGTGG` (pos 3..=8) pairs with `TTTTCC`? Let's craft an
        // exact 6-bp stem containing two G:T (RNA G:U) wobble pairs separated by a 4-bp loop:
        // Left stem (3..=8): `GGCGTC` -> reverse-RNA-pair (G-T wobble on G<->T):
        //   pos 3='G' <-> pos 18='T' (G:U wobble)
        //   pos 4='G' <-> pos 17='C' (G:C)
        //   pos 5='C' <-> pos 16='G' (C:G)
        //   pos 6='G' <-> pos 15='T' (G:U wobble)
        //   pos 7='T' <-> pos 14='A' (U:A)
        //   pos 8='C' <-> pos 13='G' (C:G)
        // Loop (9..=12): `AAAA` (4 bp, within 3..=12).
        let gu_hairpin = b"ATGGGCGTCAAAAGATGCTAAAAAAAAAAAAAAAAA";
        let stem = five_prime_max_hairpin_stem_bp(gu_hairpin);
        assert!(
            stem >= 6,
            "G:U wobble stem must be detected with stem >= 6 bp, got {stem}"
        );

        // Non-ACGT byte must immediately terminate stem extension.
        let broken = b"ATGGGCGTCAAAAGNTGCTAAAAAAAAAAAAAAAAA";
        assert!(
            five_prime_max_hairpin_stem_bp(broken) < 6,
            "ambiguous 'N' inside stem must break wobble/WC pairing"
        );
    }

    #[test]
    fn dna_qc_synthesis_ready_blockers_bijection_and_dedup() {
        let dna_fail = "ATG".to_owned() + &"GGGGGG".repeat(10);
        let mut qc_fail = evaluate_dna_qc(
            dna_fail.as_bytes(),
            DnaCodonHost::EColiK12,
            DnaTranslTable::Standard1,
            &[],
        );
        assert!(!qc_fail.synthesis_ready);
        assert!(!qc_fail.synthesis_ready_blockers.is_empty());
        assert!(
            qc_fail
                .synthesis_ready_blockers
                .iter()
                .any(|b| b == "homopolymer_run_present")
        );
        let before_len = qc_fail.synthesis_ready_blockers.len();
        qc_fail.push_blocker("TM_IN_CYTOSOLIC");
        qc_fail.push_blocker("TM_IN_CYTOSOLIC");
        assert_eq!(qc_fail.synthesis_ready_blockers.len(), before_len + 1);

        let clean_dna = b"ATGAAGACCGCGTATATCGCGAAACAGCGTAAAATCTCCTTTGTGAAAAGCCATTTCTCT";
        let clean_qc = evaluate_dna_qc(
            clean_dna,
            DnaCodonHost::EColiK12,
            DnaTranslTable::Bacterial11,
            &[],
        );
        assert_eq!(clean_qc.synthesis_ready, clean_qc.is_synthesis_ready());
        assert_eq!(
            clean_qc.synthesis_ready,
            clean_qc.synthesis_ready_blockers.is_empty()
        );
    }
}
