//! Tolerant Multi-Chain FASTA & Raw-Sequence Parser (`pvault_query::service::audit::fasta_input`).

use super::chain_eval::ShortCircuitReason;
use super::diagnostics::input_and_suite::{
    InputValidationFinding, SequenceOrigin, materialize_input_validation_findings,
};
use super::dto::{
    AuditConflictDto, AuditDetailLevel, AuditObservationDto, ChainViabilityDto,
    ConstructAuditReportDto, EvidenceCoverageDto, MAX_FINDING_SPANS, SkippedCheckDto,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, Residue};
use pvault_query::colabfold::{ParsedFastaChain, sanitize_glued_sv_suffix};

/// Maximum number of polypeptide chains supported in a single Construct Audit request (`16`).
pub const MAX_AUDIT_CHAINS: usize = 16;

/// Maximum total amino-acid residues supported across all chains in a single Construct Audit request (`16,384`).
pub(crate) const MAX_AUDIT_RESIDUES: usize = 16_384;

/// Maximum cleaned nucleotide bases accepted per chain prior to ORF/Frame1 translation
/// (`16,384 aa * 3 + 3 bp stop = 49,155 bp`; `INV-DNA-PRE-RESIDUE-STAGE-3`).
const MAX_DNA_INPUT_BP_PER_CHAIN: usize = MAX_AUDIT_RESIDUES * 3 + 3;

/// Maximum cumulative cleaned nucleotide bases accepted across all chains prior to ORF scanning
/// (`256 KiB`; `INV-DNA-PRE-RESIDUE-STAGE-3`).
const MAX_DNA_INPUT_TOTAL_BP: usize = 256 * 1024;

/// Per-chain DNA translation record produced in the pre-residue stage (`INV-DNA-PRE-RESIDUE-STAGE-3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainDnaTranslationRecord {
    pub chain_id: u32,
    pub metadata: pvault_core::dna::DnaTranslationMetadataDto,
}

/// Closed per-chain Stage-0 ingress outcome (`INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChainIngressClass {
    ValidProtein,
    ShortCircuited(ShortCircuitReason),
}

/// Compact per-chain coordinate bijection between raw submitted non-whitespace sequence character
/// positions (`1..=raw_len`, `u32`, never saturating on `> 65,535`-char gapped pastes) and
/// stripped expressed residue positions (`1..=expressed_len`; `INV-W1-COORD-SSOT-4`).
///
/// Zero heap allocations on clean inputs (`stripped_raw_pos1.is_empty()`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RawToExpressedCoordMap {
    raw_len: u32,
    expressed_len: usize,
    stripped_raw_pos1: Vec<u32>,
}

impl RawToExpressedCoordMap {
    /// Constructs a zero-allocation identity map (`raw_pos1 == expressed_pos1`).
    #[inline]
    #[must_use]
    pub(crate) fn identity(expressed_len: usize) -> Self {
        Self {
            raw_len: u32::try_from(expressed_len).unwrap_or(u32::MAX),
            expressed_len,
            stripped_raw_pos1: Vec::new(),
        }
    }

    /// Records a retained residue and returns its 1-based raw input character position.
    #[inline]
    fn record_kept(&mut self) -> u32 {
        self.raw_len = self.raw_len.saturating_add(1);
        self.expressed_len = self.expressed_len.saturating_add(1);
        self.raw_len
    }

    /// Records a stripped character (`*`, `-`, `.`, FASTA `:`, or non-IUPAC) and returns its
    /// 1-based raw input character position.
    #[inline]
    fn record_stripped(&mut self) -> u32 {
        self.raw_len = self.raw_len.saturating_add(1);
        self.stripped_raw_pos1.push(self.raw_len);
        self.raw_len
    }

    /// Synchronizes `expressed_len` immediately after `residues.truncate(rem)` enforces
    /// `MAX_AUDIT_RESIDUES = 16,384` across chains (`INV-W1-COORD-SSOT-4`).
    #[inline]
    pub(crate) fn truncate_expressed(&mut self, new_expressed_len: usize) {
        self.expressed_len = self.expressed_len.min(new_expressed_len);
    }

    /// Maps a 1-based expressed residue position to its exact 1-based raw input character
    /// position in $O(\log K)$ time (`K = stripped_raw_pos1.len()`).
    #[inline]
    #[must_use]
    pub(crate) fn expressed_to_raw(&self, exp_pos1: ConstructPos1) -> u32 {
        let exp = u32::from(exp_pos1.get());
        if self.stripped_raw_pos1.is_empty() {
            return exp;
        }
        // Binary search the exact count `k` of stripped raw positions occurring at or before
        // `exp + k`: `stripped[i] <= exp + i` is monotonic because `stripped` is strictly increasing.
        let mut lo = 0usize;
        let mut hi = self.stripped_raw_pos1.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let mid_u32 = u32::try_from(mid).unwrap_or(u32::MAX);
            if self.stripped_raw_pos1[mid] <= exp.saturating_add(mid_u32) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        exp.saturating_add(u32::try_from(lo).unwrap_or(u32::MAX))
    }

    /// Maps any 1-based raw input position (including stripped `*` or non-IUPAC characters) to
    /// an in-bounds post-truncation expressed-frame residue anchor (`1..=expressed_len`, `None`
    /// iff `expressed_len == 0`), guaranteeing `AuditIssueDto::span.end_1based() <= chain.seq_len`.
    #[inline]
    #[must_use]
    pub(crate) fn raw_to_expressed_anchor(&self, raw_pos1: u32) -> Option<ConstructPos1> {
        if self.expressed_len == 0 || raw_pos1 == 0 {
            return None;
        }
        let stripped_before = self.stripped_raw_pos1.partition_point(|&s| s < raw_pos1);
        let kept_before = raw_pos1
            .saturating_sub(1)
            .saturating_sub(u32::try_from(stripped_before).unwrap_or(u32::MAX));
        let max_exp = u32::try_from(self.expressed_len.min(usize::from(u16::MAX)))
            .unwrap_or(u32::from(u16::MAX));
        let anchor = kept_before.saturating_add(1).min(max_exp).max(1);
        u16::try_from(anchor).ok().and_then(ConstructPos1::new)
    }
}

/// Parsed multi-chain FASTA / raw amino-acid result alongside compile-time disjoint Stage-0
/// input conflicts/observations, per-chain ingress classifications, coordinate maps, and optional
/// pre-residue DNA translation records.
#[derive(Clone, Debug)]
pub struct TolerantParsedChains {
    pub chains: Vec<ParsedFastaChain>,
    pub conflicts: Vec<AuditConflictDto>,
    pub observations: Vec<AuditObservationDto>,
    pub dna_translations: Vec<ChainDnaTranslationRecord>,
    /// First fail-closed DNA error encountered under `dna_input_mode != Off`
    /// (`INV-W14B-DNA-FAIL-CLOSED-6`). Checked strictly prior to `materialize_query_mutations`,
    /// `seed_or_bail_on_empty_chains`, and MCP multi-vault Syncmer routing.
    pub dna_fail_closed_error: Option<String>,
    pub(crate) chain_ingress: Vec<ChainIngressClass>,
    pub(crate) coord_maps: Vec<RawToExpressedCoordMap>,
}

impl TolerantParsedChains {
    fn from_parts(
        chains: Vec<ParsedFastaChain>,
        coord_maps: Vec<RawToExpressedCoordMap>,
        findings: &[InputValidationFinding],
        dna_translations: Vec<ChainDnaTranslationRecord>,
        dna_fail_closed_error: Option<String>,
    ) -> Self {
        let mut chain_ingress = vec![ChainIngressClass::ValidProtein; chains.len()];
        for finding in findings {
            if let Some((cid_1based, reason)) = finding.short_circuit_trigger()
                && let Some(idx) = usize::try_from(cid_1based.saturating_sub(1)).ok()
                && let Some(slot) = chain_ingress.get_mut(idx)
            {
                let cur_rank = match *slot {
                    ChainIngressClass::ValidProtein => 0,
                    ChainIngressClass::ShortCircuited(r) => r.precedence_rank(),
                };
                if reason.precedence_rank() > cur_rank {
                    *slot = ChainIngressClass::ShortCircuited(reason);
                }
            }
        }
        let (conflicts, observations) = materialize_input_validation_findings(findings);
        Self {
            chains,
            conflicts,
            observations,
            dna_translations,
            dna_fail_closed_error,
            chain_ingress,
            coord_maps,
        }
    }

    /// Replaces empty/invalid parsed state with a single auto-seeded chain (parent/batch/bitmap
    /// seeding), clearing prior Stage-0 findings and keeping `chain_ingress`/`coord_maps` synchronized.
    pub(crate) fn replace_with_seeded_chain(&mut self, chain: ParsedFastaChain) {
        self.replace_with_seeded_chains(vec![chain]);
    }

    /// Replaces empty/invalid parsed state with one or more auto-seeded WT chains from `parent`
    /// (`INV-T1-B8`), clearing prior Stage-0 findings and keeping `chain_ingress`/`coord_maps` synchronized.
    pub(crate) fn replace_with_seeded_chains(&mut self, chains: Vec<ParsedFastaChain>) {
        self.conflicts.clear();
        self.observations.clear();
        self.chain_ingress.resize(
            self.chains.len() + chains.len(),
            ChainIngressClass::ValidProtein,
        );
        self.coord_maps.extend(
            chains
                .iter()
                .map(|c| RawToExpressedCoordMap::identity(c.residues.len())),
        );
        self.chains.extend(chains);
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum AuditInputSyntax {
    Fasta,
    RawColonDelimited,
}

struct RawAuditChainRecord {
    syntax: AuditInputSyntax,
    header: String,
    raw_header: String,
    raw_seq: String,
}

/// Closed 1-byte classifier for fail-closed rejection of pasted database accessions,
/// non-sequence prose, and 3-letter IUPAC amino-acid notation (`INV-PR3-SYN1-COMMENT-AND-ACCESSION-1`,
/// `INV-W1B-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum RawInputRejectionKind {
    PastedAccession = 1,
    NonSequenceProse = 2,
    ThreeLetterAminoAcidCode = 3,
}

const _: () = assert!(core::mem::size_of::<RawInputRejectionKind>() == 1);

/// Closed 1-byte alphabet discriminator governing Stage-0 prose recognition and invalid-input
/// diagnostics (`NEW-05`): prevents wrapped lowercase RNA/DNA (`u`, `n`, whitespace/newlines) under
/// `dna_input_mode != Off` from tripping protein `Residue::U >= 20` prose rejection.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum RawInputAlphabet {
    #[default]
    Protein = 0,
    Nucleotide = 1,
}

const _: () = assert!(core::mem::size_of::<RawInputAlphabet>() == 1);
const _: () = assert!(core::mem::size_of::<Option<RawInputAlphabet>>() == 1);

impl RawInputAlphabet {
    #[inline]
    #[must_use]
    const fn from_dna_mode(mode: pvault_core::dna::DnaInputMode) -> Self {
        match mode {
            pvault_core::dna::DnaInputMode::Off => Self::Protein,
            pvault_core::dna::DnaInputMode::LongestOrf | pvault_core::dna::DnaInputMode::Frame1 => {
                Self::Nucleotide
            }
        }
    }
}
const _: () = assert!(core::mem::size_of::<Option<RawInputRejectionKind>>() == 1);

/// Returns `true` iff a raw non-FASTA input string looks like a database accession token
/// (e.g., `"P42212"`, `"1BZ1_A"`, `"UniRef100_..."`, `"PF00069"`, `"sp|P00918|CAH2_HUMAN"`)
/// rather than a protein/nucleotide sequence (`INV-AUDIT-STAGE-SSOT-1`).
#[must_use]
pub(crate) fn is_accession_like_sequence_token(raw: &str) -> bool {
    let trimmed = pvault_core::epistasis::trim_bom_and_whitespace(raw);
    if trimmed.is_empty() || trimmed.starts_with('>') || trimmed.contains('\n') {
        return false;
    }
    pvault_core::types::is_pasted_accession_input(trimmed)
}

#[inline]
fn parse_positive_decimal_index(tok: &str) -> Option<u32> {
    let bytes = tok.as_bytes();
    if bytes.is_empty() || bytes.len() > 6 || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    tok.parse::<u32>().ok().filter(|&v| v >= 1)
}

#[inline]
fn is_step10_ruler_line(tokens: &[&str]) -> bool {
    if tokens.is_empty() {
        return false;
    }
    let mut prev: Option<u32> = None;
    for &tok in tokens {
        let Some(val) = parse_positive_decimal_index(tok) else {
            return false;
        };
        if let Some(p) = prev {
            if val != p.saturating_add(10) {
                return false;
            }
        } else if val % 10 != 0 {
            return false;
        }
        prev = Some(val);
    }
    true
}

#[inline]
fn token_has_only_iupac_or_gap_letters(tok: &str) -> bool {
    !tok.is_empty()
        && tok
            .bytes()
            .all(|b| matches!(b, b'-' | b'.' | b'*') || Residue::from_ascii(b).is_some())
        && tok.bytes().any(|b| Residue::from_ascii(b).is_some())
}

#[inline]
fn body_tokens_form_uniform_block(body_tokens: &[&str]) -> bool {
    match body_tokens {
        [] => false,
        [single] => single.len() >= 10,
        [first, rest @ ..] => {
            let width = first.len();
            if width < 5 {
                return false;
            }
            let Some((last, middle)) = rest.split_last() else {
                return false;
            };
            middle.iter().all(|t| t.len() == width) && (1..=width).contains(&last.len())
        }
    }
}

#[inline]
fn body_tokens_are_ten_aa_blocks(body_tokens: &[&str]) -> bool {
    if body_tokens.len() < 2 {
        return false;
    }
    let Some((last, leading)) = body_tokens.split_last() else {
        return false;
    };
    leading.iter().all(|t| t.len() == 10) && (1..=10).contains(&last.len())
}

enum ParsedNumberedLine<'a> {
    Ruler {
        token_count: usize,
    },
    Sequence {
        lead_idx: Option<u32>,
        trail_idx: Option<u32>,
        body_tokens: Vec<&'a str>,
        all_tokens: Vec<&'a str>,
        body_aa_count: usize,
        has_interior_digit_tok: bool,
        body_uniform_block: bool,
        internal_ws_chars: usize,
    },
}

fn classify_numbered_line(line: &str) -> Option<ParsedNumberedLine<'_>> {
    let trimmed = line.trim();
    let tokens: Vec<&str> = trimmed.split_ascii_whitespace().collect();
    if tokens.is_empty() {
        return None;
    }
    if is_step10_ruler_line(&tokens) {
        return Some(ParsedNumberedLine::Ruler {
            token_count: tokens.len(),
        });
    }
    let internal_ws_chars = if tokens.len() >= 2 {
        trimmed.bytes().filter(u8::is_ascii_whitespace).count()
    } else {
        0
    };
    let mut start = 0usize;
    let mut end = tokens.len();
    let lead_idx = if end >= 2 {
        parse_positive_decimal_index(tokens[0]).inspect(|_| start = 1)
    } else {
        None
    };
    let trail_idx = if end.saturating_sub(start) >= 2 {
        parse_positive_decimal_index(tokens[end - 1]).inspect(|_| end -= 1)
    } else {
        None
    };
    let body_tokens = tokens[start..end].to_vec();
    let has_interior_digit_tok = body_tokens
        .iter()
        .any(|t| parse_positive_decimal_index(t).is_some());
    let body_aa_count: usize = body_tokens
        .iter()
        .map(|t| {
            t.bytes()
                .filter(|&b| Residue::from_ascii(b).is_some())
                .count()
        })
        .sum();
    let body_uniform_block =
        !has_interior_digit_tok && body_tokens_form_uniform_block(&body_tokens);
    Some(ParsedNumberedLine::Sequence {
        lead_idx,
        trail_idx,
        body_tokens,
        all_tokens: tokens,
        body_aa_count,
        has_interior_digit_tok,
        body_uniform_block,
        internal_ws_chars,
    })
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum NumberedIndexSide {
    Lead = 0,
    Trail = 1,
}

fn validate_line_indices(lines: &[ParsedNumberedLine<'_>], side: NumberedIndexSide) -> bool {
    let mut indexed: Vec<(u32, usize, bool, bool)> = Vec::new();
    for ln in lines {
        if let ParsedNumberedLine::Sequence {
            lead_idx,
            trail_idx,
            body_tokens,
            body_aa_count,
            has_interior_digit_tok,
            body_uniform_block,
            ..
        } = ln
        {
            let idx_opt = match side {
                NumberedIndexSide::Lead => *lead_idx,
                NumberedIndexSide::Trail => *trail_idx,
            };
            if let Some(idx) = idx_opt {
                if *has_interior_digit_tok || *body_aa_count == 0 {
                    return false;
                }
                indexed.push((
                    idx,
                    *body_aa_count,
                    *body_uniform_block,
                    body_tokens_are_ten_aa_blocks(body_tokens),
                ));
            }
        }
    }
    match indexed.as_slice() {
        [] => false,
        [(idx, aa_cnt, _, is_ten_blocks)] => match side {
            NumberedIndexSide::Lead => *is_ten_blocks || (*idx == 1 && *aa_cnt >= 10),
            NumberedIndexSide::Trail => {
                usize::try_from(*idx).ok() == Some(*aa_cnt) && (*is_ten_blocks || *aa_cnt >= 10)
            }
        },
        many => {
            for (pos, &(idx, aa_cnt, uniform, _)) in many.iter().enumerate() {
                let is_last = pos + 1 == many.len();
                if !is_last && !uniform {
                    return false;
                }
                let delta_opt = match side {
                    NumberedIndexSide::Lead => many
                        .get(pos + 1)
                        .map(|&(next_idx, _, _, _)| next_idx.checked_sub(idx)),
                    NumberedIndexSide::Trail => (pos > 0).then(|| idx.checked_sub(many[pos - 1].0)),
                };
                if let Some(delta) = delta_opt
                    && delta.and_then(|d| usize::try_from(d).ok()) != Some(aa_cnt)
                {
                    return false;
                }
            }
            true
        }
    }
}

#[inline]
fn token_has_mixed_case(tok: &str) -> bool {
    let mut has_upper = false;
    let mut has_lower = false;
    for b in tok.bytes() {
        if b.is_ascii_uppercase() {
            has_upper = true;
        } else if b.is_ascii_lowercase() {
            has_lower = true;
        }
        if has_upper && has_lower {
            return true;
        }
    }
    false
}

#[inline]
fn is_canonical_alphabet_byte(b: u8, alphabet: RawInputAlphabet) -> bool {
    match alphabet {
        RawInputAlphabet::Protein => Residue::from_ascii(b).is_some_and(|r| r.as_u8() < 20),
        RawInputAlphabet::Nucleotide => {
            matches!(b.to_ascii_uppercase(), b'A' | b'C' | b'G' | b'T' | b'U')
        }
    }
}

#[inline]
fn is_non_prose_lowercase_byte(b: u8, alphabet: RawInputAlphabet) -> bool {
    match alphabet {
        RawInputAlphabet::Protein => Residue::from_ascii(b).is_some_and(|r| r.as_u8() < 20),
        RawInputAlphabet::Nucleotide => {
            matches!(
                b.to_ascii_uppercase(),
                b'A' | b'C' | b'G' | b'T' | b'U' | b'N'
            )
        }
    }
}

#[inline]
fn token_is_canonical_alphabet_or_gap(tok: &str, alphabet: RawInputAlphabet) -> bool {
    tok.bytes().all(|b| {
        matches!(b, b'-' | b'.' | b'*')
            || (b.is_ascii_alphabetic() && is_non_prose_lowercase_byte(b, alphabet))
    })
}

/// Returns `true` iff `trimmed` is a clean `GenBank` / `UniProt` uniform-block sequence layout
/// (uniform-case, uniform-width pure-IUPAC blocks with optional validated boundary indices and/or
/// step-10 ruler lines), preventing lowercase 5-aa/10-aa blocks from triggering English prose
/// rejection while still rejecting English phrases (Titlecase, unnumbered non-10-aa word pairs,
/// and non-canonical 2-word inputs).
fn is_clean_uniform_sequence_block_layout(trimmed: &str, alphabet: RawInputAlphabet) -> bool {
    let lines: Vec<ParsedNumberedLine<'_>> =
        trimmed.lines().filter_map(classify_numbered_line).collect();
    let seq_lines: Vec<&ParsedNumberedLine<'_>> = lines
        .iter()
        .filter(|l| matches!(l, ParsedNumberedLine::Sequence { .. }))
        .collect();
    if seq_lines.is_empty() {
        return false;
    }
    let has_ruler = lines
        .iter()
        .any(|l| matches!(l, ParsedNumberedLine::Ruler { .. }));
    let has_any_lead = seq_lines.iter().any(|l| {
        matches!(
            l,
            ParsedNumberedLine::Sequence {
                lead_idx: Some(_),
                ..
            }
        )
    });
    let has_any_trail = seq_lines.iter().any(|l| {
        matches!(
            l,
            ParsedNumberedLine::Sequence {
                trail_idx: Some(_),
                ..
            }
        )
    });
    if has_any_lead && !validate_line_indices(&lines, NumberedIndexSide::Lead) {
        return false;
    }
    if has_any_trail && !validate_line_indices(&lines, NumberedIndexSide::Trail) {
        return false;
    }
    let has_numbering = has_any_lead || has_any_trail || has_ruler;
    let mut expected_width: Option<usize> = None;
    let mut total_body_tokens = 0usize;
    let mut all_canonical = true;
    for (idx, ln) in seq_lines.iter().enumerate() {
        let ParsedNumberedLine::Sequence {
            body_tokens,
            has_interior_digit_tok,
            ..
        } = ln
        else {
            continue;
        };
        if *has_interior_digit_tok || body_tokens.is_empty() {
            return false;
        }
        if !body_tokens
            .iter()
            .all(|t| token_has_only_iupac_or_gap_letters(t) && !token_has_mixed_case(t))
        {
            return false;
        }
        total_body_tokens = total_body_tokens.saturating_add(body_tokens.len());
        all_canonical &= body_tokens
            .iter()
            .all(|t| token_is_canonical_alphabet_or_gap(t, alphabet));
        let is_last_line = idx + 1 == seq_lines.len();
        if body_tokens.len() >= 2 {
            let w = body_tokens[0].len();
            if w < 5 || expected_width.is_some_and(|exp| w != exp) {
                return false;
            }
            expected_width = Some(w);
            for (ti, tok) in body_tokens.iter().enumerate() {
                let is_very_last = is_last_line && ti + 1 == body_tokens.len();
                let valid_len = if is_very_last {
                    (1..=w).contains(&tok.len())
                } else {
                    tok.len() == w
                };
                if !valid_len {
                    return false;
                }
            }
        } else if !is_last_line && body_tokens[0].len() < 10 {
            return false;
        }
    }
    if !has_numbering {
        return expected_width == Some(10)
            && (seq_lines.len() >= 2 || total_body_tokens >= 3 || all_canonical);
    }
    if expected_width.is_some_and(|w| w < 10) && seq_lines.len() < 2 && total_body_tokens < 3 {
        return false;
    }
    if seq_lines.len() == 1 && total_body_tokens <= 2 && !all_canonical {
        return false;
    }
    true
}

fn is_non_sequence_prose(
    trimmed: &str,
    syntax: Option<AuditInputSyntax>,
    alphabet: RawInputAlphabet,
) -> bool {
    let mut non_ws = 0usize;
    let mut punct_chars = 0usize;
    let mut non_iupac_non_digit = 0usize;
    let mut canonical_count = 0usize;
    for ch in trimmed.chars() {
        if ch.is_ascii_whitespace() {
            continue;
        }
        non_ws += 1;
        if !ch.is_ascii() {
            non_iupac_non_digit += 1;
            continue;
        }
        let b = ch as u8;
        if matches!(b, b'-' | b'.' | b'*' | b':') || b.is_ascii_digit() {
            continue;
        }
        let is_valid_bio = match alphabet {
            RawInputAlphabet::Protein => Residue::from_ascii(b).is_some(),
            RawInputAlphabet::Nucleotide => {
                pvault_core::dna::is_iupac_nucleotide_byte(b.to_ascii_uppercase())
                    || Residue::from_ascii(b).is_some()
            }
        };
        if is_valid_bio {
            if is_canonical_alphabet_byte(b, alphabet) {
                canonical_count += 1;
            }
        } else {
            non_iupac_non_digit += 1;
            if b.is_ascii_punctuation() {
                punct_chars += 1;
            }
        }
    }
    if non_ws >= 4 && punct_chars.saturating_mul(5) >= non_ws {
        return true;
    }
    if non_ws >= 4 && non_iupac_non_digit > canonical_count {
        return true;
    }
    if canonical_count == 0 && non_iupac_non_digit > 0 {
        return true;
    }
    // Line-aware FASTA wrap guard (`INV-7`): single-token-per-line wrapped FASTA records
    // (including lowercase extended-IUPAC `u`/`o`/`x`/`b`/`z`/`j`, short-wrapped lines, or
    // soft-masked titlecase lines) are valid wrapped sequences rather than multi-word prose.
    if syntax == Some(AuditInputSyntax::Fasta)
        && trimmed
            .lines()
            .all(|line| line.split_ascii_whitespace().count() <= 1)
    {
        return false;
    }
    // Valid uniform >= 5-aa / 10-aa GenBank or UniProt numbered blocks are sequences, not prose.
    if is_clean_uniform_sequence_block_layout(trimmed, alphabet) {
        return false;
    }
    has_multi_word_lowercase_prose_signature(trimmed, alphabet)
}

fn has_multi_word_lowercase_prose_signature(trimmed: &str, alphabet: RawInputAlphabet) -> bool {
    let mut alpha_words = 0usize;
    let mut has_lowercase = false;
    let mut has_titlecase = false;
    let mut has_short_nonfinal_lower = false;
    let mut has_non_canon_lower_word = false;
    let mut prev_short_lower = false;
    for tok in trimmed.split_whitespace() {
        let stripped = tok.trim_matches(|c: char| matches!(c, '-' | '.' | '*' | ','));
        if stripped.is_empty() || stripped.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if !stripped.bytes().any(|b| b.is_ascii_alphabetic()) {
            continue;
        }
        if prev_short_lower {
            has_short_nonfinal_lower = true;
        }
        alpha_words += 1;
        let tok_has_lower = stripped.bytes().any(|b| b.is_ascii_lowercase());
        if tok_has_lower {
            has_lowercase = true;
            let bytes = stripped.as_bytes();
            if bytes.len() >= 2
                && bytes[0].is_ascii_uppercase()
                && bytes[1..].iter().all(u8::is_ascii_lowercase)
            {
                has_titlecase = true;
            }
            if bytes
                .iter()
                .any(|&b| b.is_ascii_alphabetic() && !is_non_prose_lowercase_byte(b, alphabet))
            {
                has_non_canon_lower_word = true;
            }
        }
        prev_short_lower = tok_has_lower && stripped.len() <= 7;
    }
    alpha_words >= 2
        && has_lowercase
        && (has_titlecase || has_short_nonfinal_lower || has_non_canon_lower_word)
}

#[inline]
fn is_canonical_three_letter_aa_token(tok: &str) -> bool {
    Residue::from_three_letter_canonical_bytes(tok.as_bytes()).is_some()
}

#[inline]
fn is_three_letter_terminal_cap_or_stop(tok: &str) -> bool {
    tok == "*"
        || tok.eq_ignore_ascii_case("H")
        || tok.eq_ignore_ascii_case("OH")
        || tok.eq_ignore_ascii_case("AC")
        || tok.eq_ignore_ascii_case("NH2")
        || tok.eq_ignore_ascii_case("TER")
}

fn is_glued_titlecase_three_letter_aa(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    if bytes.len() < 12 || !bytes.len().is_multiple_of(3) {
        return false;
    }
    let mut total = 0usize;
    let mut matched = 0usize;
    for chunk in bytes.as_chunks::<3>().0 {
        if !(chunk[0].is_ascii_uppercase()
            && chunk[1].is_ascii_lowercase()
            && chunk[2].is_ascii_lowercase())
        {
            return false;
        }
        total += 1;
        if let Ok(tok) = core::str::from_utf8(chunk)
            && is_canonical_three_letter_aa_token(tok)
        {
            matched += 1;
        }
    }
    total >= 4 && matched.saturating_mul(5) >= total.saturating_mul(4)
}

/// Deterministic fail-closed recognizer for 3-letter IUPAC amino-acid notation (`SYN-2`,
/// `INV-W1B-2`), e.g. `"Met-Ser-His-His-Trp-Gly"`, `"Ala, Arg, Asn, Asp"`, or glued `TitleCase`
/// `"MetAsnIlePheGluMetLeuArg"`.
///
/// Requires `>= 4` canonical 3-letter amino-acid tokens separated by `-`, `,`, or whitespace (or
/// strict `TitleCase` 3-byte chunks when glued with no delimiters), with at least `80%` of non-cap
/// tokens matching canonical 3-letter codes, preventing false positives on gapped 1-letter
/// alignments (`"ACDEF---GHIKL"`) or wrapped 1-letter FASTA blocks.
fn is_three_letter_amino_acid_input(trimmed: &str) -> bool {
    if is_glued_titlecase_three_letter_aa(trimmed) {
        return true;
    }
    let mut three_letter_count = 0usize;
    let mut non_cap_count = 0usize;
    for raw_tok in trimmed.split(|c: char| c == '-' || c == ',' || c.is_whitespace()) {
        let tok = raw_tok.trim_matches(|c: char| matches!(c, '*' | ';' | '.'));
        if tok.is_empty() {
            continue;
        }
        if tok.len() > 4 {
            return false;
        }
        if is_canonical_three_letter_aa_token(tok) {
            three_letter_count += 1;
            non_cap_count += 1;
        } else if !is_three_letter_terminal_cap_or_stop(tok) {
            non_cap_count += 1;
        }
    }
    three_letter_count >= 4
        && three_letter_count.saturating_mul(5) >= non_cap_count.saturating_mul(4)
}

pub(crate) fn classify_invalid_sequence_input(
    raw_seq: &str,
    syntax: Option<AuditInputSyntax>,
    alphabet: RawInputAlphabet,
) -> Option<RawInputRejectionKind> {
    let trimmed = pvault_core::epistasis::trim_bom_and_whitespace(raw_seq);
    if trimmed.is_empty() {
        return None;
    }
    if pvault_core::types::is_pasted_accession_input(trimmed) {
        return Some(RawInputRejectionKind::PastedAccession);
    }
    if is_three_letter_amino_acid_input(trimmed) {
        return Some(RawInputRejectionKind::ThreeLetterAminoAcidCode);
    }
    if is_non_sequence_prose(trimmed, syntax, alphabet) {
        return Some(RawInputRejectionKind::NonSequenceProse);
    }
    None
}

fn strip_leading_and_inline_comment_lines(normalized: &str) -> String {
    let mut out = String::with_capacity(normalized.len());
    for line in normalized.lines() {
        let trimmed = pvault_core::epistasis::trim_bom_and_whitespace(line);
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(trimmed);
    }
    out
}

/// Tolerantly parses one or more FASTA records (or `:`-separated raw amino-acid chains) up to
/// [`MAX_AUDIT_CHAINS`] and [`MAX_AUDIT_RESIDUES`], stripping `#` comment lines prior to FASTA vs.
/// raw branching and failing closed on pasted database accessions or non-sequence prose
/// (`INV-PR3-SYN1-COMMENT-AND-ACCESSION-1`).
#[must_use]
pub fn parse_audit_chains_tolerant(raw_q: &str) -> TolerantParsedChains {
    parse_audit_chains_tolerant_with_dna(
        raw_q,
        pvault_core::dna::DnaInputMode::Off,
        pvault_core::dna::DnaTranslTable::Standard1,
    )
}

struct AuditRecordIntakeState<'a> {
    residue_budget_truncated: &'a mut bool,
    dna_translations: &'a mut Vec<ChainDnaTranslationRecord>,
    dna_fail_closed_error: &'a mut Option<String>,
    findings: &'a mut Vec<InputValidationFinding>,
}

fn resolve_audit_record_intake(
    dna_outcome: DnaIntakeOutcome,
    idx: usize,
    next_chain_id: u32,
    record: &RawAuditChainRecord,
    dna_mode: pvault_core::dna::DnaInputMode,
    rem: usize,
    state: &mut AuditRecordIntakeState<'_>,
) -> Option<(Vec<Residue>, RawToExpressedCoordMap, PendingChainAnomalies)> {
    match dna_outcome {
        DnaIntakeOutcome::Translated(tr) => {
            let (meta, rec, res, cmap) = decompose_translated_dna_orf(next_chain_id, dna_mode, tr);
            state.dna_translations.push(rec);
            Some((res, cmap, PendingChainAnomalies::TranslatedDna(meta)))
        }
        DnaIntakeOutcome::RejectedFailClosed(err_msg) => {
            if state.dna_fail_closed_error.is_none() {
                *state.dna_fail_closed_error = Some(err_msg);
            }
            None
        }
        DnaIntakeOutcome::ProteinModeOff => parse_single_audit_chain_record(
            idx,
            record,
            rem,
            state.residue_budget_truncated,
            state.findings,
        )
        .map(|(res, cmap, stats)| (res, cmap, PendingChainAnomalies::Protein(stats))),
    }
}

/// Tolerantly parses multi-chain FASTA / raw sequences with an optional pre-residue DNA
/// ORF/Frame1 translation stage executing **prior to** `Residue::from_ascii` mapping and the
/// `MAX_AUDIT_RESIDUES = 16,384 aa` protein cap (`INV-DNA-PRE-RESIDUE-STAGE-3`).
#[must_use]
pub fn parse_audit_chains_tolerant_with_dna(
    raw_q: &str,
    dna_mode: pvault_core::dna::DnaInputMode,
    transl_table: pvault_core::dna::DnaTranslTable,
) -> TolerantParsedChains {
    let normalized = pvault_core::epistasis::unescape_literal_whitespace(raw_q);
    let cleaned = strip_leading_and_inline_comment_lines(&normalized);
    let trimmed = pvault_core::epistasis::trim_bom_and_whitespace(&cleaned);
    if trimmed.is_empty() {
        return TolerantParsedChains::from_parts(
            Vec::new(),
            Vec::new(),
            &[InputValidationFinding::EmptyAuditInput],
            Vec::new(),
            None,
        );
    }

    let alphabet = RawInputAlphabet::from_dna_mode(dna_mode);
    let raw_records = extract_raw_audit_records(trimmed, alphabet);
    let raw_chain_count = raw_records.len();
    let mut chains: Vec<ParsedFastaChain> = Vec::new();
    let mut coord_maps: Vec<RawToExpressedCoordMap> = Vec::new();
    let mut findings: Vec<InputValidationFinding> = Vec::new();
    let mut dna_translations = Vec::new();
    let mut dna_fail_closed_error: Option<String> = None;
    let mut total_residues = 0usize;
    let mut remaining_dna_bp = MAX_DNA_INPUT_TOTAL_BP;
    let mut residue_budget_truncated = false;

    for (idx, record) in raw_records.into_iter().take(MAX_AUDIT_CHAINS).enumerate() {
        let rem = MAX_AUDIT_RESIDUES.saturating_sub(total_residues);
        if rem == 0 {
            if record
                .raw_seq
                .bytes()
                .any(|b| Residue::from_ascii(b).is_some())
            {
                residue_budget_truncated = true;
            }
            break;
        }
        let next_chain_id = u32::try_from(chains.len() + 1).unwrap_or(1);
        let dna_outcome = try_translate_raw_record_as_dna(
            idx,
            &record,
            dna_mode,
            transl_table,
            &mut remaining_dna_bp,
            &mut findings,
        );
        let Some((mut residues, mut coord_map, pending_anomalies)) = resolve_audit_record_intake(
            dna_outcome,
            idx,
            next_chain_id,
            &record,
            dna_mode,
            rem,
            &mut AuditRecordIntakeState {
                residue_budget_truncated: &mut residue_budget_truncated,
                dna_translations: &mut dna_translations,
                dna_fail_closed_error: &mut dna_fail_closed_error,
                findings: &mut findings,
            },
        ) else {
            continue;
        };
        if residues.len() > rem {
            residues.truncate(rem);
            coord_map.truncate_expressed(residues.len());
            residue_budget_truncated = true;
        }
        emit_pending_chain_anomalies(
            next_chain_id,
            record.header.as_str(),
            &residues,
            &coord_map,
            pending_anomalies,
            &mut findings,
        );
        total_residues += residues.len();
        coord_maps.push(coord_map);
        chains.push(ParsedFastaChain {
            chain_id: u16::try_from(chains.len()).unwrap_or(0),
            header: record.header,
            raw_header: record.raw_header,
            residues,
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        });
    }

    append_post_parse_multimer_and_short_peptide_findings(
        &chains,
        &dna_translations,
        &mut findings,
    );
    append_truncation_findings(raw_chain_count, residue_budget_truncated, &mut findings);

    TolerantParsedChains::from_parts(
        chains,
        coord_maps,
        &findings,
        dna_translations,
        dna_fail_closed_error,
    )
}

/// Closed pre-residue DNA intake outcome (`INV-DNA-PRE-RESIDUE-STAGE-3`, `INV-DNA-FAIL-CLOSED-1`).
///
/// Guarantees zero implicit fallback to protein parsing when explicit `dna_input_mode`
/// (`LongestOrf` or `Frame1`) receives unambiguous protein amino-acid letters, low-entropy
/// nucleotide repeats, or non-coding DNA with zero valid ORFs.
struct TranslatedDnaAnomalyMeta {
    dna_mode: pvault_core::dna::DnaInputMode,
    orf_coverage: pvault_core::dna::DnaOrfCoverageSummary,
    internal_stop_positions1: Vec<u16>,
    premature_stop_truncation: Option<pvault_core::dna::PrematureStopTruncation>,
    reverse_strand_note: Option<pvault_core::dna::ReverseStrandOrfNote>,
    skipped_prokaryotic_alt_start: Option<pvault_core::dna::SkippedProkaryoticAltStart>,
    alt_start_codon: Option<[u8; 3]>,
    cds_start_bp1: u32,
    cds_end_bp1: u32,
    frame: pvault_core::dna::DnaReadingFrame,
    transl_table: pvault_core::dna::DnaTranslTable,
}

enum PendingChainAnomalies {
    Protein(ParsedChainAnomalyStats),
    TranslatedDna(TranslatedDnaAnomalyMeta),
}

fn decompose_translated_dna_orf(
    chain_id: u32,
    dna_mode: pvault_core::dna::DnaInputMode,
    tr: pvault_core::dna::TranslatedDnaOrf,
) -> (
    TranslatedDnaAnomalyMeta,
    ChainDnaTranslationRecord,
    Vec<Residue>,
    RawToExpressedCoordMap,
) {
    let orf_coverage = tr.orf_coverage();
    let alt_start_codon = if tr.metadata.alt_start_used {
        let codon = tr
            .metadata
            .original_cds_dna
            .as_deref()
            .and_then(|dna| dna.as_bytes().get(0..3))
            .map_or(*b"???", |s| [s[0], s[1], s[2]]);
        Some(codon)
    } else {
        None
    };
    let meta = TranslatedDnaAnomalyMeta {
        dna_mode,
        orf_coverage,
        internal_stop_positions1: tr.internal_stop_positions1,
        premature_stop_truncation: tr.premature_stop_truncation,
        reverse_strand_note: tr.reverse_strand_note,
        skipped_prokaryotic_alt_start: tr.skipped_prokaryotic_alt_start,
        alt_start_codon,
        cds_start_bp1: tr.metadata.cds_bp_span.start_bp1,
        cds_end_bp1: tr.metadata.cds_bp_span.end_bp1,
        frame: tr.metadata.frame,
        transl_table: tr.metadata.transl_table,
    };
    let rec = ChainDnaTranslationRecord {
        chain_id,
        metadata: tr.metadata,
    };
    let cmap = RawToExpressedCoordMap::identity(tr.residues.len());
    (meta, rec, tr.residues, cmap)
}

fn emit_pending_chain_anomalies(
    chain_id: u32,
    header: &str,
    residues: &[Residue],
    coord_map: &RawToExpressedCoordMap,
    pending: PendingChainAnomalies,
    findings: &mut Vec<InputValidationFinding>,
) {
    match pending {
        PendingChainAnomalies::Protein(stats) => append_parsed_chain_anomaly_findings(
            chain_id, header, residues, coord_map, &stats, findings,
        ),
        PendingChainAnomalies::TranslatedDna(meta) => {
            append_translated_dna_anomaly_findings(chain_id, header, residues, &meta, findings);
        }
    }
}

enum DnaIntakeOutcome {
    /// `dna_input_mode == DnaInputMode::Off`: delegate to standard protein FASTA intake.
    ProteinModeOff,
    /// Valid DNA translated into protein residues and structured translation metadata.
    Translated(pvault_core::dna::TranslatedDnaOrf),
    /// Explicit DNA mode rejected invalid input with a crisp, actionable fail-closed error
    /// message (`INV-W14B-DNA-FAIL-CLOSED-6`); caller MUST abort immediately without falling back.
    RejectedFailClosed(String),
}

/// Minimum cleaned nucleotide length (`15 bp` = 5 codons) above which 1- or 2-base low-entropy
/// nucleotide repeats (`H <= 1.0` bit, e.g. `CGC*60`, `AT*80`, poly-`G`) fail closed in explicit
/// DNA intake modes.
const MIN_DNA_ENTROPY_GATE_BP: usize = 15;

/// Computes 4-state canonical nucleotide (`A, C, G, T`) Shannon entropy in bits (`0.0..=2.0`).
fn dna_shannon_entropy_bits(cleaned: &[u8]) -> f64 {
    let mut counts = [0usize; 4];
    for &b in cleaned {
        match b {
            b'A' => counts[0] += 1,
            b'C' => counts[1] += 1,
            b'G' => counts[2] += 1,
            b'T' => counts[3] += 1,
            _ => {}
        }
    }
    let total: usize = counts.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let inv_total = 1.0 / (total as f64);
    let mut h = 0.0f64;
    for cnt in counts {
        if cnt > 0 {
            let p = (cnt as f64) * inv_total;
            h -= p * p.log2();
        }
    }
    h
}

fn push_dna_fail_closed_finding(
    raw_record_idx: usize,
    hdr: &str,
    dna_mode: pvault_core::dna::DnaInputMode,
    reason: impl Into<String>,
    findings: &mut Vec<InputValidationFinding>,
) -> String {
    let reason = reason.into();
    let full_error = format!(
        "Explicit DNA input mode ('{}') rejected input segment #{} ('{hdr}'): {reason}",
        dna_mode.as_str(),
        raw_record_idx + 1,
    );
    findings.push(InputValidationFinding::ExplicitDnaRejected {
        raw_record_idx,
        header: hdr.to_owned(),
        dna_mode,
        reason,
    });
    full_error
}

fn validate_and_clean_explicit_dna(
    raw_record_idx: usize,
    record: &RawAuditChainRecord,
    dna_mode: pvault_core::dna::DnaInputMode,
    remaining_dna_bp: usize,
    findings: &mut Vec<InputValidationFinding>,
) -> Result<Vec<u8>, String> {
    if let Some(rejection) = classify_invalid_sequence_input(
        &record.raw_seq,
        Some(record.syntax),
        RawInputAlphabet::Nucleotide,
    ) {
        push_invalid_sequence_input_finding(
            raw_record_idx,
            &record.raw_seq,
            rejection,
            RawInputAlphabet::Nucleotide,
            findings,
        );
        let preview: String = pvault_core::epistasis::trim_bom_and_whitespace(&record.raw_seq)
            .chars()
            .take(64)
            .collect();
        let reason = invalid_sequence_input_reason(rejection, RawInputAlphabet::Nucleotide);
        return Err(format!(
            "Explicit DNA input mode ('{}') rejected input segment #{} ('{preview}'): {reason}.",
            dna_mode.as_str(),
            raw_record_idx + 1,
        ));
    }
    if remaining_dna_bp < 3 {
        let err = push_dna_fail_closed_finding(
            raw_record_idx,
            record.header.as_str(),
            dna_mode,
            "construct DNA base-pair intake budget (262,144 bp) was exhausted before this chain.",
            findings,
        );
        return Err(err);
    }

    let bp_cap = MAX_DNA_INPUT_BP_PER_CHAIN.min(remaining_dna_bp);
    let cleaned_input = pvault_core::dna::clean_nucleotide_bases(&record.raw_seq, bp_cap);
    if cleaned_input.had_non_iupac {
        let err = push_dna_fail_closed_finding(
            raw_record_idx,
            record.header.as_str(),
            dna_mode,
            "input contains non-IUPAC nucleotide characters (e.g. protein amino-acid letters E/F/I/L/P/Q); refusing implicit protein fallback.",
            findings,
        );
        return Err(err);
    }
    if cleaned_input.bases.len() < 3 || !cleaned_input.saw_canonical_acgtu {
        let err = push_dna_fail_closed_finding(
            raw_record_idx,
            record.header.as_str(),
            dna_mode,
            "input contains fewer than 3 canonical DNA/RNA bases (A/C/G/T/U).",
            findings,
        );
        return Err(err);
    }
    let cleaned = cleaned_input.bases;
    if cleaned.len() >= MIN_DNA_ENTROPY_GATE_BP {
        let entropy = dna_shannon_entropy_bits(&cleaned);
        if entropy <= 1.0 {
            let err = push_dna_fail_closed_finding(
                raw_record_idx,
                record.header.as_str(),
                dna_mode,
                format!(
                    "low-entropy repetitive nucleotide sequence ({} bp, H = {entropy:.2} <= 1.00 bits) is non-coding and cannot be audited as a protein construct.",
                    cleaned.len()
                ),
                findings,
            );
            return Err(err);
        }
    }
    Ok(cleaned)
}

#[inline]
const fn is_excessively_ambiguous(
    residues_len: usize,
    ambiguous_count: usize,
    canonical_count: usize,
) -> bool {
    ambiguous_count.saturating_mul(2) > residues_len
        || (residues_len >= MIN_CANONICAL_RESIDUES_WHEN_AMBIGUOUS
            && ambiguous_count > 0
            && canonical_count < MIN_CANONICAL_RESIDUES_WHEN_AMBIGUOUS)
}

/// Pre-residue DNA detection and fail-closed strict CDS / Longest-ORF translation stage
/// (`INV-DNA-PRE-RESIDUE-STAGE-3`, `INV-W14B-DNA-FAIL-CLOSED-6`).
fn try_translate_raw_record_as_dna(
    raw_record_idx: usize,
    record: &RawAuditChainRecord,
    dna_mode: pvault_core::dna::DnaInputMode,
    transl_table: pvault_core::dna::DnaTranslTable,
    remaining_dna_bp: &mut usize,
    findings: &mut Vec<InputValidationFinding>,
) -> DnaIntakeOutcome {
    use pvault_core::dna::{
        DnaInputMode, translate_fail_closed_longest_orf, translate_strict_frame1_cds,
    };

    let is_frame1 = match dna_mode {
        DnaInputMode::Off => return DnaIntakeOutcome::ProteinModeOff,
        DnaInputMode::Frame1 => true,
        DnaInputMode::LongestOrf => false,
    };
    let cleaned = match validate_and_clean_explicit_dna(
        raw_record_idx,
        record,
        dna_mode,
        *remaining_dna_bp,
        findings,
    ) {
        Ok(c) => c,
        Err(err) => return DnaIntakeOutcome::RejectedFailClosed(err),
    };

    let translated_res = if is_frame1 {
        translate_strict_frame1_cds(&cleaned, transl_table)
    } else {
        translate_fail_closed_longest_orf(&cleaned, transl_table)
    };
    let translated = match translated_res {
        Ok(orf) => orf,
        Err(strict_err) => {
            let reason = format!("Chain '{}': {}", record.header, strict_err.format_message());
            let err = push_dna_fail_closed_finding(
                raw_record_idx,
                record.header.as_str(),
                dna_mode,
                reason,
                findings,
            );
            return DnaIntakeOutcome::RejectedFailClosed(err);
        }
    };

    *remaining_dna_bp = remaining_dna_bp.saturating_sub(cleaned.len());
    DnaIntakeOutcome::Translated(translated)
}

fn collect_translated_dna_anomaly_stats(
    residues: &[Residue],
    internal_stop_positions1: &[u16],
) -> ParsedChainAnomalyStats {
    let mut stats = ParsedChainAnomalyStats::new();
    let max_len = residues.len();
    for &stop_pos1 in internal_stop_positions1 {
        if usize::from(stop_pos1) <= max_len {
            stats.record_internal_stop_raw_pos(u32::from(stop_pos1));
        }
    }
    for (idx, &res) in residues.iter().enumerate() {
        if res.is_canonical() {
            stats.canonical_20_count += 1;
        }
        if res == Residue::X {
            let pos1 = u16::try_from(idx + 1).unwrap_or(u16::MAX);
            stats.record_ambiguous(b'X', pos1, u32::from(pos1));
        }
    }
    stats
}

fn append_translated_dna_start_and_strand_findings(
    chain_id_1based: u32,
    hdr: &str,
    residues_len: usize,
    meta: &TranslatedDnaAnomalyMeta,
    findings: &mut Vec<InputValidationFinding>,
) {
    if let Some(start_codon) = meta.alt_start_codon {
        findings.push(InputValidationFinding::DnaAltStartCodonUsed {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            residues_len,
            start_codon,
            transl_table: meta.transl_table,
            cds_start_bp1: meta.cds_start_bp1,
            frame: meta.frame,
        });
    }
    if let Some(note) = meta.reverse_strand_note {
        findings.push(InputValidationFinding::DnaReverseStrandOrfSelected {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            residues_len,
            frame: note.selected_frame,
            cds_start_bp1: meta.cds_start_bp1,
            cds_end_bp1: meta.cds_end_bp1,
        });
        if let Some(evidence) = note.missing_forward_atg_cause {
            findings.push(InputValidationFinding::DnaNoForwardStartCodon {
                chain_id: chain_id_1based,
                header: hdr.to_owned(),
                residues_len,
                selected_frame: note.selected_frame,
                selected_aa_len: note.selected_aa_len,
                evidence,
                transl_table: meta.transl_table,
            });
        }
    }
}

fn append_translated_dna_anomaly_findings(
    chain_id_1based: u32,
    hdr: &str,
    residues: &[Residue],
    meta: &TranslatedDnaAnomalyMeta,
    findings: &mut Vec<InputValidationFinding>,
) {
    let stats = collect_translated_dna_anomaly_stats(residues, &meta.internal_stop_positions1);
    let residues_len = residues.len();
    if let Some(trunc) = meta.premature_stop_truncation {
        findings.push(InputValidationFinding::DnaPrematureStopTruncation {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            residues_len,
            trunc,
            cds_start_bp1: meta.cds_start_bp1,
            cds_end_bp1: meta.cds_end_bp1,
            frame: meta.frame,
        });
    } else if stats.internal_stop_count > 0 {
        let spans: Vec<ConstructSpan1> = stats
            .internal_stop_raw_positions
            .iter()
            .filter_map(|&p| {
                u16::try_from(p)
                    .ok()
                    .and_then(|u| ConstructSpan1::from_raw_1based(u, u))
            })
            .collect();
        findings.push(InputValidationFinding::InternalStopCodons {
            origin: SequenceOrigin::TranslatedDna,
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            stop_count: stats.internal_stop_count,
            truncated_pre_stop_len: None,
            spans,
            positions_label: stats.internal_stop_positions_label(),
        });
    } else if meta.dna_mode == pvault_core::dna::DnaInputMode::LongestOrf
        && meta.orf_coverage.is_partial_frameshift_or_flank_risk()
    {
        // A4 / INV-W11-DNA-5P-TRUNC-3: longest_orf discarded significant 5'-upstream sequence
        // (>= 30 bp and >= 10% for input >= 90 bp) or >= 25% of cleaned input DNA (>= 150 bp)
        // without an already reported single-stop `INTERNAL_STOP_CODON` truncation.
        findings.push(InputValidationFinding::DnaPartialOrfCoverage {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            residues_len,
            coverage: meta.orf_coverage,
            cds_start_bp1: meta.cds_start_bp1,
            cds_end_bp1: meta.cds_end_bp1,
            frame: meta.frame,
            skipped_prokaryotic_alt_start: meta.skipped_prokaryotic_alt_start,
        });
    }
    append_translated_dna_start_and_strand_findings(
        chain_id_1based,
        hdr,
        residues_len,
        meta,
        findings,
    );
    if is_excessively_ambiguous(
        residues_len,
        stats.ambiguous_count,
        stats.canonical_20_count,
    ) {
        findings.push(InputValidationFinding::ExcessiveAmbiguity {
            origin: SequenceOrigin::TranslatedDna,
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            residues_len,
            ambiguous_count: stats.ambiguous_count,
            canonical_count: stats.canonical_20_count,
            letters_label: None,
        });
    } else if stats.ambiguous_count > 0 {
        let spans: Vec<ConstructSpan1> = stats
            .ambiguous_exp_positions
            .iter()
            .filter_map(|&p| ConstructSpan1::from_raw_1based(p, p))
            .collect();
        findings.push(InputValidationFinding::PartialAmbiguity {
            origin: SequenceOrigin::TranslatedDna,
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            ambiguous_count: stats.ambiguous_count,
            spans,
            first_raw_pos1: stats.first_ambiguous_raw_pos1,
            letters_label: None,
        });
    } else if (1..MIN_PROTEIN_AUDIT_PEPTIDE_LEN).contains(&residues_len) {
        findings.push(InputValidationFinding::TooShortPeptide {
            origin: SequenceOrigin::TranslatedDna,
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            residues_len,
        });
    }
}

fn append_truncation_findings(
    raw_chain_count: usize,
    residue_budget_truncated: bool,
    findings: &mut Vec<InputValidationFinding>,
) {
    if raw_chain_count > MAX_AUDIT_CHAINS || residue_budget_truncated {
        findings.push(InputValidationFinding::AuditInputTruncated { raw_chain_count });
    }
}

#[inline]
fn default_chain_header(idx0: usize) -> String {
    format!("query_{}", idx0 + 1)
}

fn extract_raw_audit_records(
    trimmed: &str,
    alphabet: RawInputAlphabet,
) -> Vec<RawAuditChainRecord> {
    let mut raw_records: Vec<RawAuditChainRecord> = Vec::new();
    let trimmed = pvault_core::epistasis::trim_bom_and_whitespace(trimmed);
    if trimmed.starts_with('>') {
        let mut cur_hdr: Option<(String, String)> = None;
        let mut cur_seq = String::new();
        for line in trimmed.lines() {
            let line = pvault_core::epistasis::trim_bom_and_whitespace(line);
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            if let Some(hdr) = line.strip_prefix('>') {
                if let Some((prev_short, prev_raw)) = cur_hdr.take() {
                    raw_records.push(RawAuditChainRecord {
                        syntax: AuditInputSyntax::Fasta,
                        header: prev_short,
                        raw_header: prev_raw,
                        raw_seq: std::mem::take(&mut cur_seq),
                    });
                }
                let raw_trimmed =
                    sanitize_glued_sv_suffix(pvault_core::epistasis::trim_bom_and_whitespace(hdr));
                let next_idx0 = raw_records.len();
                let clean = raw_trimmed
                    .split_whitespace()
                    .next()
                    .filter(|s| !s.is_empty())
                    .map_or_else(|| default_chain_header(next_idx0), str::to_owned);
                let full_raw = if raw_trimmed.is_empty() {
                    clean.clone()
                } else {
                    raw_trimmed
                };
                cur_hdr = Some((clean, full_raw));
            } else {
                if !cur_seq.is_empty() {
                    cur_seq.push('\n');
                }
                cur_seq.push_str(line);
            }
        }
        if let Some((last_short, last_raw)) = cur_hdr.take() {
            raw_records.push(RawAuditChainRecord {
                syntax: AuditInputSyntax::Fasta,
                header: last_short,
                raw_header: last_raw,
                raw_seq: cur_seq,
            });
        }
    } else if classify_invalid_sequence_input(trimmed, None, alphabet).is_some()
        || !trimmed.bytes().any(|b| b.is_ascii_alphabetic())
    {
        // SYN-6: Reject whole-input prose/accessions or all-punctuation/non-alphabetic strings
        // prior to `:` splitting so inputs like `"!@#$:^&*()"`, `":::"`, or `{"seq": "MKTAY"}`
        // produce a single canonical validation error rather than N duplicated segment errors.
        let default_hdr = default_chain_header(0);
        raw_records.push(RawAuditChainRecord {
            syntax: AuditInputSyntax::RawColonDelimited,
            header: default_hdr.clone(),
            raw_header: default_hdr,
            raw_seq: trimmed.to_owned(),
        });
    } else {
        for (idx, part) in trimmed.split(':').enumerate() {
            let id = default_chain_header(idx);
            raw_records.push(RawAuditChainRecord {
                syntax: AuditInputSyntax::RawColonDelimited,
                header: id.clone(),
                raw_header: id,
                raw_seq: part.to_owned(),
            });
        }
    }
    raw_records
}

/// Minimum canonical amino-acid count required when a chain of length `>= 15` contains ambiguous
/// `X/B/Z/J` residues (`INV-W1A-X-GUARD-3LAYER-2`, `INV-PR3-SYN2-PYRROLYSINE-DEDUP-2`).
const MIN_CANONICAL_RESIDUES_WHEN_AMBIGUOUS: usize = 15;

struct ParsedChainAnomalyStats {
    invalid_chars: usize,
    invalid_raw_positions: Vec<u32>,
    invalid_char_samples: [u32; 4],
    invalid_char_sample_len: usize,
    formatting_line_number_tokens: usize,
    internal_whitespace_chars: usize,
    fasta_colon_chars: usize,
    gap_chars: usize,
    internal_stop_count: usize,
    internal_stop_raw_positions: Vec<u32>,
    internal_stop_samples: [u32; 4],
    internal_stop_sample_len: usize,
    ambiguous_count: usize,
    ambiguous_exp_positions: Vec<u16>,
    first_ambiguous_raw_pos1: Option<u32>,
    ambiguous_letter_mask: u8,
    canonical_20_count: usize,
}

impl ParsedChainAnomalyStats {
    fn new() -> Self {
        Self {
            invalid_chars: 0,
            invalid_raw_positions: Vec::new(),
            invalid_char_samples: [0; 4],
            invalid_char_sample_len: 0,
            formatting_line_number_tokens: 0,
            internal_whitespace_chars: 0,
            fasta_colon_chars: 0,
            gap_chars: 0,
            internal_stop_count: 0,
            internal_stop_raw_positions: Vec::new(),
            internal_stop_samples: [0; 4],
            internal_stop_sample_len: 0,
            ambiguous_count: 0,
            ambiguous_exp_positions: Vec::new(),
            first_ambiguous_raw_pos1: None,
            ambiguous_letter_mask: 0,
            canonical_20_count: 0,
        }
    }

    fn record_invalid_char(&mut self, raw_pos1: u32) {
        if self.invalid_raw_positions.len() < MAX_FINDING_SPANS {
            self.invalid_raw_positions.push(raw_pos1);
        }
        if self.invalid_char_sample_len < self.invalid_char_samples.len() {
            self.invalid_char_samples[self.invalid_char_sample_len] = raw_pos1;
            self.invalid_char_sample_len += 1;
        }
        self.invalid_chars += 1;
    }

    fn record_internal_stop_raw_pos(&mut self, raw_pos1: u32) {
        if self.internal_stop_raw_positions.len() < MAX_FINDING_SPANS {
            self.internal_stop_raw_positions.push(raw_pos1);
        }
        if self.internal_stop_sample_len < self.internal_stop_samples.len() {
            self.internal_stop_samples[self.internal_stop_sample_len] = raw_pos1;
            self.internal_stop_sample_len += 1;
        }
        self.internal_stop_count += 1;
    }

    fn record_ambiguous(&mut self, upper_ascii: u8, exp_pos1: u16, raw_pos1: u32) {
        let bit = match upper_ascii {
            b'X' => 1u8 << 0,
            b'B' => 1u8 << 1,
            b'Z' => 1u8 << 2,
            b'J' => 1u8 << 3,
            _ => return,
        };
        if self.first_ambiguous_raw_pos1.is_none() {
            self.first_ambiguous_raw_pos1 = Some(raw_pos1);
        }
        if self.ambiguous_exp_positions.len() < MAX_FINDING_SPANS {
            self.ambiguous_exp_positions.push(exp_pos1);
        }
        self.ambiguous_letter_mask |= bit;
        self.ambiguous_count += 1;
    }

    fn ambiguous_letters_label(&self) -> String {
        const LETTERS: [(u8, char); 4] = [
            (1u8 << 0, 'X'),
            (1u8 << 1, 'B'),
            (1u8 << 2, 'Z'),
            (1u8 << 3, 'J'),
        ];
        let mut out = String::new();
        for (bit, ch) in LETTERS {
            if (self.ambiguous_letter_mask & bit) != 0 {
                if !out.is_empty() {
                    out.push('/');
                }
                out.push(ch);
            }
        }
        out
    }

    fn format_pos_samples(samples: &[u32], total_count: usize) -> String {
        let mut out = String::new();
        for &pos in samples {
            if !out.is_empty() {
                out.push_str(", ");
            }
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!("{pos}"));
        }
        if total_count > samples.len() {
            let extra = total_count - samples.len();
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!(" (+{extra} more)"));
        }
        out
    }

    fn internal_stop_positions_label(&self) -> String {
        Self::format_pos_samples(
            &self.internal_stop_samples[..self.internal_stop_sample_len],
            self.internal_stop_count,
        )
    }

    fn invalid_char_positions_label(&self) -> Option<String> {
        (self.invalid_char_sample_len > 0).then(|| {
            Self::format_pos_samples(
                &self.invalid_char_samples[..self.invalid_char_sample_len],
                self.invalid_chars,
            )
        })
    }
}

/// Minimum residue length (`10 aa`) for standalone globular protein folding, topology, hydropathy,
/// and isoelectric buffer auditing (`INV-P2-7-ULTRA-SHORT-PEPTIDE`).
pub(crate) const MIN_PROTEIN_AUDIT_PEPTIDE_LEN: usize = 10;

/// Minimum residue length (`7 aa`) for peptide ligands (e.g., MHC class-I 8–9 mer epitopes)
/// admitted inside multi-chain submissions alongside at least one valid `>= 10 aa` partner protein.
const MIN_MULTIMER_PEPTIDE_LIGAND_LEN: usize = 7;

fn chain_has_short_circuit_reason(
    findings: &[InputValidationFinding],
    chain_id_1based: u32,
    reason: ShortCircuitReason,
) -> bool {
    findings
        .iter()
        .any(|f| f.short_circuit_trigger() == Some((chain_id_1based, reason)))
}

fn append_post_parse_multimer_and_short_peptide_findings(
    chains: &[ParsedFastaChain],
    dna_translations: &[ChainDnaTranslationRecord],
    findings: &mut Vec<InputValidationFinding>,
) {
    let has_valid_globular_partner = chains.len() >= 2
        && chains.iter().enumerate().any(|(idx, ch)| {
            let cid = u32::try_from(idx + 1).unwrap_or(1);
            ch.residues.len() >= MIN_PROTEIN_AUDIT_PEPTIDE_LEN
                && !chain_has_short_circuit_reason(
                    findings,
                    cid,
                    ShortCircuitReason::AmbiguousResidueSequence,
                )
                && !chain_has_short_circuit_reason(
                    findings,
                    cid,
                    ShortCircuitReason::NucleotideLikeSequence,
                )
        });
    for (idx, ch) in chains.iter().enumerate() {
        let cid = u32::try_from(idx + 1).unwrap_or(1);
        let len = ch.residues.len();
        if !(1..MIN_PROTEIN_AUDIT_PEPTIDE_LEN).contains(&len) {
            continue;
        }
        let is_admitted_multimer_ligand =
            has_valid_globular_partner && len >= MIN_MULTIMER_PEPTIDE_LIGAND_LEN;
        if is_admitted_multimer_ligand {
            continue;
        }
        let is_dna_chain = dna_translations.iter().any(|r| r.chain_id == cid);
        if is_dna_chain
            || chain_has_short_circuit_reason(findings, cid, ShortCircuitReason::TooShortPeptide)
            || chain_has_short_circuit_reason(
                findings,
                cid,
                ShortCircuitReason::AmbiguousResidueSequence,
            )
        {
            continue;
        }
        findings.push(InputValidationFinding::TooShortPeptide {
            origin: SequenceOrigin::Protein,
            chain_id: cid,
            header: ch.header.clone(),
            residues_len: len,
        });
    }

    if chains.len() >= 2 {
        for j in 1..chains.len() {
            let hdr_j = chains[j].header.as_str();
            let conflict_first = (0..j)
                .find(|&i| chains[i].header == hdr_j && chains[i].residues != chains[j].residues);
            if let Some(first_idx) = conflict_first {
                let first_cid = u32::try_from(first_idx + 1).unwrap_or(1);
                let dup_cid = u32::try_from(j + 1).unwrap_or(1);
                findings.push(InputValidationFinding::DuplicateChainHeader {
                    chain_id: dup_cid,
                    first_chain_id: first_cid,
                    header: hdr_j.to_owned(),
                    dup_len: chains[j].residues.len(),
                    first_len: chains[first_idx].residues.len(),
                });
            }
        }
    }
}

fn append_parsed_chain_anomaly_findings(
    chain_id_1based: u32,
    hdr: &str,
    residues: &[Residue],
    coord_map: &RawToExpressedCoordMap,
    stats: &ParsedChainAnomalyStats,
    findings: &mut Vec<InputValidationFinding>,
) {
    append_parsed_chain_sequence_anomalies(
        chain_id_1based,
        hdr,
        residues,
        coord_map,
        stats,
        findings,
    );
    append_parsed_chain_formatting_anomalies(chain_id_1based, hdr, coord_map, stats, findings);
}

fn append_parsed_chain_sequence_anomalies(
    chain_id_1based: u32,
    hdr: &str,
    residues: &[Residue],
    _coord_map: &RawToExpressedCoordMap,
    stats: &ParsedChainAnomalyStats,
    findings: &mut Vec<InputValidationFinding>,
) {
    let residues_len = residues.len();
    if stats.internal_stop_count > 0 {
        // Protein inputs with internal `*` are truncated strictly before the first stop codon,
        // so every stop codon position lies past `chain.seq_len`. Emit empty `spans` rather than
        // mis-anchoring to the last expressed residue while preserving exact raw coordinates in
        // prose (`INV-W8-10`).
        findings.push(InputValidationFinding::InternalStopCodons {
            origin: SequenceOrigin::Protein,
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            stop_count: stats.internal_stop_count,
            truncated_pre_stop_len: Some(residues_len),
            spans: Vec::new(),
            positions_label: stats.internal_stop_positions_label(),
        });
        if residues_len == 0 {
            return;
        }
    }
    if is_excessively_ambiguous(
        residues_len,
        stats.ambiguous_count,
        stats.canonical_20_count,
    ) {
        findings.push(InputValidationFinding::ExcessiveAmbiguity {
            origin: SequenceOrigin::Protein,
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            residues_len,
            ambiguous_count: stats.ambiguous_count,
            canonical_count: stats.canonical_20_count,
            letters_label: Some(stats.ambiguous_letters_label()),
        });
    } else if stats.ambiguous_count > 0 {
        let max_u16 = u16::try_from(residues_len).unwrap_or(u16::MAX);
        let spans: Vec<ConstructSpan1> = if max_u16 > 0 {
            stats
                .ambiguous_exp_positions
                .iter()
                .filter_map(|&p| {
                    let clamped = p.min(max_u16);
                    ConstructSpan1::from_raw_1based(clamped, clamped)
                })
                .collect()
        } else {
            Vec::new()
        };
        findings.push(InputValidationFinding::PartialAmbiguity {
            origin: SequenceOrigin::Protein,
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            ambiguous_count: stats.ambiguous_count,
            spans,
            first_raw_pos1: stats.first_ambiguous_raw_pos1,
            letters_label: Some(stats.ambiguous_letters_label()),
        });
    }
    append_nucleotide_like_anomaly(chain_id_1based, hdr, residues, findings);
}

fn append_nucleotide_like_anomaly(
    chain_id_1based: u32,
    hdr: &str,
    residues: &[Residue],
    findings: &mut Vec<InputValidationFinding>,
) {
    let residues_len = residues.len();
    if let Some(evidence) = pvault_core::biophysics::evaluate_nucleotide_like_sequence(residues) {
        findings.push(InputValidationFinding::NucleotideLike {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            residues_len,
            evidence,
        });
    } else if is_pure_cpg_microsatellite_dna_repeat(residues) {
        findings.push(InputValidationFinding::CpGMicrosatelliteRepeat {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            residues_len,
        });
    }
}

/// Detects pure 2-base CpG/GC DNA microsatellite repeats (`CGC*60`, `CG*80`, `len >= 30`,
/// 100% `{C, G}` with both `C >= 25%` and `G >= 25%`, `>= 10` of each) that bypass the
/// `H > 1.0` bit gate in `evaluate_nucleotide_like_sequence` while preserving 1-letter
/// homopolymers (`poly_c`, `poly_g`) and legitimate `Ala-Gly` protein repeats (`AG*50`).
fn is_pure_cpg_microsatellite_dna_repeat(residues: &[Residue]) -> bool {
    let n = residues.len();
    if n < 30 {
        return false;
    }
    let mut c_cnt = 0usize;
    let mut g_cnt = 0usize;
    for &r in residues {
        match r {
            Residue::C => c_cnt += 1,
            Residue::G => g_cnt += 1,
            _ => return false,
        }
    }
    c_cnt >= 10 && g_cnt >= 10 && c_cnt.saturating_mul(4) >= n && g_cnt.saturating_mul(4) >= n
}

/// Groups contiguous 1-based raw stripped character positions into in-bounds expressed-frame spans
/// (`INV-W1-COORD-SSOT-4`, `A9`): a 3-character non-IUPAC run at raw positions `11, 12, 13` maps
/// to `[11..=13]` (clamped to `1..=expressed_len`) instead of collapsing to `[11..=11]`.
fn build_non_iupac_stripped_spans(
    raw_positions: &[u32],
    coord_map: &RawToExpressedCoordMap,
) -> Vec<ConstructSpan1> {
    let max_exp =
        u16::try_from(coord_map.expressed_len.min(usize::from(u16::MAX))).unwrap_or(u16::MAX);
    if max_exp == 0 || raw_positions.is_empty() {
        return Vec::new();
    }
    let mut spans: Vec<ConstructSpan1> = Vec::new();
    let mut idx = 0usize;
    while idx < raw_positions.len() {
        let run_start = raw_positions[idx];
        let mut run_end = run_start;
        idx += 1;
        while idx < raw_positions.len() && raw_positions[idx] <= run_end.saturating_add(1) {
            run_end = raw_positions[idx];
            idx += 1;
        }
        let Some(anchor) = coord_map.raw_to_expressed_anchor(run_start) else {
            continue;
        };
        let extra_u16 = u16::try_from(run_end.saturating_sub(run_start)).unwrap_or(u16::MAX);
        let start1 = anchor.get();
        let end1 = start1.saturating_add(extra_u16).min(max_exp);
        if let Some(span) = ConstructSpan1::from_raw_1based(start1, end1) {
            if let Some(prev) = spans.last_mut()
                && start1 <= prev.end_1based()
            {
                if let Some(merged) = ConstructSpan1::from_raw_1based(
                    prev.start_1based(),
                    prev.end_1based().max(end1),
                ) {
                    *prev = merged;
                }
            } else {
                spans.push(span);
            }
        }
    }
    spans
}

fn append_parsed_chain_formatting_anomalies(
    chain_id_1based: u32,
    hdr: &str,
    coord_map: &RawToExpressedCoordMap,
    stats: &ParsedChainAnomalyStats,
    findings: &mut Vec<InputValidationFinding>,
) {
    if stats.gap_chars > 0 {
        findings.push(InputValidationFinding::AlignmentGapsStripped {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            gap_chars: stats.gap_chars,
        });
    }
    if stats.fasta_colon_chars > 0 {
        findings.push(InputValidationFinding::FastaColonSeparatorIgnored {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            colon_chars: stats.fasta_colon_chars,
        });
    }
    if stats.invalid_chars > 0 {
        let spans = build_non_iupac_stripped_spans(&stats.invalid_raw_positions, coord_map);
        findings.push(InputValidationFinding::NonIupacCharactersStripped {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            invalid_chars: stats.invalid_chars,
            spans,
            positions_label: stats.invalid_char_positions_label(),
        });
    } else if stats.formatting_line_number_tokens > 0 {
        findings.push(InputValidationFinding::FormattingLineNumbersStripped {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            token_count: stats.formatting_line_number_tokens,
        });
    }
    if stats.internal_whitespace_chars > 0 {
        findings.push(InputValidationFinding::InternalWhitespaceStripped {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            whitespace_chars: stats.internal_whitespace_chars,
        });
    }
}

pub(crate) fn invalid_sequence_input_reason(
    rejection: RawInputRejectionKind,
    alphabet: RawInputAlphabet,
) -> &'static str {
    match (rejection, alphabet) {
        (RawInputRejectionKind::PastedAccession, RawInputAlphabet::Protein) => {
            "looks like a database accession identifier rather than an amino acid sequence"
        }
        (RawInputRejectionKind::PastedAccession, RawInputAlphabet::Nucleotide) => {
            "looks like a database accession identifier rather than a DNA/RNA nucleotide sequence"
        }
        (RawInputRejectionKind::NonSequenceProse, RawInputAlphabet::Protein) => {
            "appears to be non-sequence prose or invalid markup rather than an amino acid sequence"
        }
        (RawInputRejectionKind::NonSequenceProse, RawInputAlphabet::Nucleotide) => {
            "appears to be non-sequence prose or invalid markup rather than a DNA/RNA nucleotide sequence"
        }
        (RawInputRejectionKind::ThreeLetterAminoAcidCode, RawInputAlphabet::Protein) => {
            "appears to use 3-letter IUPAC amino acid codes (e.g., Met-Ser-His-Gly) rather than 1-letter amino acid notation"
        }
        (RawInputRejectionKind::ThreeLetterAminoAcidCode, RawInputAlphabet::Nucleotide) => {
            "appears to use 3-letter IUPAC amino acid codes (e.g., Met-Ser-His-Gly) rather than a DNA/RNA nucleotide sequence"
        }
    }
}

fn push_invalid_sequence_input_finding(
    raw_record_idx: usize,
    raw_seq: &str,
    rejection: RawInputRejectionKind,
    alphabet: RawInputAlphabet,
    findings: &mut Vec<InputValidationFinding>,
) {
    let preview: String = pvault_core::epistasis::trim_bom_and_whitespace(raw_seq)
        .chars()
        .take(64)
        .collect();
    findings.push(InputValidationFinding::InvalidRawSegment {
        raw_record_idx,
        preview,
        rejection,
        alphabet,
    });
}

struct ChainParseAccumulator<'a> {
    syntax: AuditInputSyntax,
    max_residues: usize,
    residues: Vec<Residue>,
    coord_map: RawToExpressedCoordMap,
    stats: ParsedChainAnomalyStats,
    pending_stop_raw_pos1: Vec<u32>,
    /// Set once a residue appears after `*`, freezing `residues`, `coord_map`, and prefix anomaly
    /// counters at the ribosome-terminated pre-stop polypeptide (`INV-W7-7`).
    truncated_at_stop: bool,
    /// Running 1-based raw non-whitespace character counter after `truncated_at_stop == true`
    /// so additional internal stop positions remain recorded in `stats` without mutating
    /// `coord_map` or prefix anomaly counters.
    post_stop_raw_pos1: u32,
    budget_truncated: &'a mut bool,
}

impl ChainParseAccumulator<'_> {
    fn parse_token(&mut self, token: &str) {
        for ch in token.chars() {
            if ch.is_ascii_whitespace() {
                continue;
            }
            if self.truncated_at_stop {
                self.post_stop_raw_pos1 = self.post_stop_raw_pos1.saturating_add(1);
                if ch == '*' {
                    self.pending_stop_raw_pos1.push(self.post_stop_raw_pos1);
                } else if ch.is_ascii()
                    && Residue::from_ascii(ch as u8).is_some()
                    && !self.pending_stop_raw_pos1.is_empty()
                {
                    for raw_stop in self.pending_stop_raw_pos1.drain(..) {
                        self.stats.record_internal_stop_raw_pos(raw_stop);
                    }
                }
                continue;
            }
            if !ch.is_ascii() {
                if self.residues.len() < self.max_residues {
                    let raw_pos1 = self.coord_map.record_stripped();
                    self.stats.record_invalid_char(raw_pos1);
                }
                continue;
            }
            let b = ch as u8;
            if b == b'-' || b == b'.' {
                if self.residues.len() < self.max_residues {
                    let _ = self.coord_map.record_stripped();
                    self.stats.gap_chars += 1;
                }
                continue;
            }
            if b == b'*' {
                if self.residues.len() < self.max_residues {
                    let raw_pos1 = self.coord_map.record_stripped();
                    self.pending_stop_raw_pos1.push(raw_pos1);
                }
                continue;
            }
            if self.syntax == AuditInputSyntax::Fasta && b == b':' {
                if self.residues.len() < self.max_residues {
                    let _ = self.coord_map.record_stripped();
                    self.stats.fasta_colon_chars += 1;
                }
                continue;
            }
            let upper = b.to_ascii_uppercase();
            if let Some(res) = Residue::from_ascii(b) {
                if !self.pending_stop_raw_pos1.is_empty() {
                    // Confirmed internal stop codon (`*` followed by downstream residue): freeze
                    // expressed polypeptide, `coord_map`, and prefix anomaly counters here
                    // (`INV-W7-7`).
                    for raw_stop in self.pending_stop_raw_pos1.drain(..) {
                        self.stats.record_internal_stop_raw_pos(raw_stop);
                    }
                    self.truncated_at_stop = true;
                    self.post_stop_raw_pos1 = self.coord_map.raw_len.saturating_add(1);
                    continue;
                }
                if self.residues.len() >= self.max_residues {
                    *self.budget_truncated = true;
                    continue;
                }
                let raw_pos1 = self.coord_map.record_kept();
                if res.as_u8() < 20 {
                    self.stats.canonical_20_count += 1;
                }
                if matches!(upper, b'X' | b'B' | b'Z' | b'J') {
                    let exp_pos1 = u16::try_from(self.residues.len() + 1).unwrap_or(u16::MAX);
                    self.stats.record_ambiguous(upper, exp_pos1, raw_pos1);
                }
                self.residues.push(res);
            } else if self.residues.len() < self.max_residues {
                let raw_pos1 = self.coord_map.record_stripped();
                self.stats.record_invalid_char(raw_pos1);
            }
        }
    }
}

fn parse_single_audit_chain_record(
    raw_record_idx: usize,
    record: &RawAuditChainRecord,
    max_residues: usize,
    budget_truncated: &mut bool,
    findings: &mut Vec<InputValidationFinding>,
) -> Option<(
    Vec<Residue>,
    RawToExpressedCoordMap,
    ParsedChainAnomalyStats,
)> {
    let hdr = record.header.as_str();
    let raw_seq = record.raw_seq.as_str();
    if let Some(rejection) =
        classify_invalid_sequence_input(raw_seq, Some(record.syntax), RawInputAlphabet::Protein)
    {
        push_invalid_sequence_input_finding(
            raw_record_idx,
            raw_seq,
            rejection,
            RawInputAlphabet::Protein,
            findings,
        );
        return None;
    }
    let mut acc = ChainParseAccumulator {
        syntax: record.syntax,
        max_residues,
        residues: Vec::with_capacity(raw_seq.len().min(max_residues)),
        coord_map: RawToExpressedCoordMap::default(),
        stats: ParsedChainAnomalyStats::new(),
        pending_stop_raw_pos1: Vec::new(),
        truncated_at_stop: false,
        post_stop_raw_pos1: 0,
        budget_truncated,
    };
    let parsed_lines: Vec<ParsedNumberedLine<'_>> =
        raw_seq.lines().filter_map(classify_numbered_line).collect();
    let has_seq_lines = parsed_lines
        .iter()
        .any(|l| matches!(l, ParsedNumberedLine::Sequence { .. }));
    let strip_leads = validate_line_indices(&parsed_lines, NumberedIndexSide::Lead);
    let strip_trails = validate_line_indices(&parsed_lines, NumberedIndexSide::Trail);
    for line in &parsed_lines {
        match line {
            ParsedNumberedLine::Ruler { token_count } => {
                if has_seq_lines {
                    acc.stats.formatting_line_number_tokens += *token_count;
                }
            }
            ParsedNumberedLine::Sequence {
                lead_idx,
                trail_idx,
                body_tokens,
                all_tokens,
                internal_ws_chars,
                ..
            } => {
                let use_lead = strip_leads && lead_idx.is_some();
                let use_trail = strip_trails && trail_idx.is_some();
                if use_lead || use_trail {
                    let tokens_slice: &[&str] = if use_lead && use_trail {
                        acc.stats.formatting_line_number_tokens += 2;
                        body_tokens.as_slice()
                    } else if use_lead {
                        acc.stats.formatting_line_number_tokens += 1;
                        &all_tokens[1..]
                    } else {
                        acc.stats.formatting_line_number_tokens += 1;
                        &all_tokens[..all_tokens.len() - 1]
                    };
                    for &tok in tokens_slice {
                        acc.parse_token(tok);
                    }
                } else {
                    if *internal_ws_chars > 0 {
                        acc.stats.internal_whitespace_chars += *internal_ws_chars;
                    }
                    for &tok in all_tokens {
                        acc.parse_token(tok);
                    }
                }
            }
        }
    }
    if acc.residues.is_empty() && acc.stats.internal_stop_count == 0 {
        findings.push(InputValidationFinding::EmptyRecord {
            raw_record_idx,
            header: hdr.to_owned(),
            syntax: record.syntax,
        });
        return None;
    }
    Some((acc.residues, acc.coord_map, acc.stats))
}

pub(super) fn finalize_empty_audit_report(
    policy: crate::dto::AuditPolicyContext,
    conflicts: Vec<AuditConflictDto>,
    observations: Vec<AuditObservationDto>,
) -> ConstructAuditReportDto {
    let mut rep = ConstructAuditReportDto {
        evidence_coverage: EvidenceCoverageDto::default(),
        intent: policy.intent,
        host: policy.host,
        conflicts,
        observations,
        ..Default::default()
    };
    crate::audit_ledger::finalize_epistemic_ledger(
        &mut rep,
        Vec::new(),
        crate::audit_ledger::EpistemicLedgerContext {
            scope: crate::audit_ledger::AuditScope::AbortedAmbiguousInput,
            valid_1d_chain_count: 0,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority:
                crate::audit_ledger::ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    recompute_normalized_report_counts_and_sort(&mut rep);
    rep
}

pub(crate) fn sort_conflicts_slice(conflicts: &mut [AuditConflictDto]) {
    conflicts.sort_by(|a, b| {
        a.chain_id
            .cmp(&b.chain_id)
            .then_with(|| (a.category as u8).cmp(&(b.category as u8)))
            .then_with(|| a.code.cmp(&b.code))
            .then_with(|| a.spans.first().cmp(&b.spans.first()))
            .then_with(|| a.message.cmp(&b.message))
    });
}

pub(crate) fn sort_observations_slice(observations: &mut [AuditObservationDto]) {
    observations.sort_by(|a, b| {
        a.chain_id
            .cmp(&b.chain_id)
            .then_with(|| (a.category as u8).cmp(&(b.category as u8)))
            .then_with(|| a.code.cmp(&b.code))
            .then_with(|| a.spans.first().cmp(&b.spans.first()))
            .then_with(|| a.message.cmp(&b.message))
    });
}

pub(crate) fn sort_and_dedup_skipped_slice(skipped: &mut Vec<SkippedCheckDto>) {
    skipped.sort_by(|a, b| {
        a.chain_id
            .cmp(&b.chain_id)
            .then_with(|| a.chain_ids.cmp(&b.chain_ids))
            .then_with(|| a.code.cmp(&b.code))
            .then_with(|| a.reason.cmp(&b.reason))
    });
    skipped.dedup();
}

/// Idempotently backfills per-chain [`EvidenceCoverageDto`] from live unstripped fields (honoring
/// homomer representatives and already-materialized coverage snapshots) and rolls up
/// `report.evidence_coverage` (`INV-W5B-COVERAGE-SUMMARY-INVARIANT-2`, `A8 #4`).
pub(crate) fn rollup_report_evidence_coverage(report: &mut ConstructAuditReportDto) {
    let coverages: Vec<EvidenceCoverageDto> = report
        .chains
        .iter()
        .map(|ch| {
            let resolved = report.resolve_chain(ch.chain_id).unwrap_or(ch);
            if resolved.evidence_coverage == EvidenceCoverageDto::none() {
                EvidenceCoverageDto::from_chain(resolved)
            } else {
                resolved.evidence_coverage
            }
        })
        .collect();
    for (chain, cov) in report.chains.iter_mut().zip(coverages.iter().copied()) {
        chain.evidence_coverage = cov;
    }
    report.evidence_coverage = EvidenceCoverageDto::rollup_min(coverages);
}

pub(crate) fn recompute_normalized_report_counts_and_sort(report: &mut ConstructAuditReportDto) {
    sort_conflicts_slice(&mut report.conflicts);
    sort_observations_slice(&mut report.observations);
    sort_and_dedup_skipped_slice(&mut report.skipped);

    report.detected_conflicts = report.conflicts.len();
    report.observation_count = report.observations.len();
    report.skipped_count = report.skipped.len();
    report.partial_checks = report.audit_checks.partial_checks();
    report.not_evaluated_checks = report.audit_checks.not_evaluated_checks();

    rollup_report_evidence_coverage(report);
}

fn project_chain_for_detail(
    chain: &mut ChainViabilityDto,
    detail: AuditDetailLevel,
    effective_include_curves: bool,
) {
    if chain.identical_to_chain_id.is_some() {
        *chain = chain.to_homomer_stub();
        return;
    }

    if !effective_include_curves && let Some(ref mut buf) = chain.buffer_audit {
        buf.strip_titration_curves();
    }

    match detail {
        AuditDetailLevel::Full | AuditDetailLevel::Standard => {}
        AuditDetailLevel::Summary => {
            chain.primary_template = chain
                .surface_audit
                .as_ref()
                .and_then(|s| s.template_accession.clone())
                .or_else(|| chain.primary_template.take());
            if let Some(ref mut loc) = chain.subcellular_localization {
                loc.compact_to_summary();
            }
            chain.cleavage_profile = None;
            chain.exact_mass = None;
            chain.buffer_audit = None;
            chain.domains.clear();
            chain.unmodeled_3d_spans.clear();
            chain.nglyc_sequon_spans.clear();
            chain.construct_fitness = None;
            chain.surface_audit = None;
            chain.epistasis_gating_mode = None;
            chain.epistasis_contact_source = None;
            chain.epistasis_contact_template = None;
            chain.epistasis = None;
        }
    }
}

/// Applies fact-normalized finalization, exact count conservation, homomer duplicate stub
/// compression (`INV-AUDIT-HOMOMER-STUB-3`), and `detail`/`include_curves` wire projection
/// (`INV-AUDIT-WIRE-NORM-1`, `INV-W1B-6`).
pub(super) fn finalize_normalized_report(
    report: &mut ConstructAuditReportDto,
    detail: AuditDetailLevel,
    include_curves: bool,
) {
    recompute_normalized_report_counts_and_sort(report);
    let effective_include_curves = detail != AuditDetailLevel::Summary && include_curves;
    for chain in &mut report.chains {
        project_chain_for_detail(chain, detail, effective_include_curves);
    }
    if !effective_include_curves {
        if let Some(ref mut buf) = report.complex_buffer_audit {
            buf.strip_titration_curves();
        }
        for comp in &mut report.covalent_complex_components {
            comp.buffer_audit.strip_titration_curves();
        }
    }
    if detail == AuditDetailLevel::Summary {
        report.complex_buffer_audit = None;
        report.covalent_complex_components.clear();
        if let Some(ref mut dna_report) = report.dna {
            crate::dna::compact_dna_report_for_summary(dna_report);
        }
        if let Some(ref mut ms_report) = report.mass_spec {
            crate::mass_spec::compact_mass_spec_report_for_summary(ms_report);
        }
    }
}
