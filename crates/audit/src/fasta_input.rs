//! Tolerant Multi-Chain FASTA & Raw-Sequence Parser (`pvault_query::service::audit::fasta_input`).

use super::diagnostics::AuditDiagnosticCode;
use super::dto::{
    AuditChecksSummaryDto, AuditDetailLevel, AuditIssueDto, AuditIssueSeverity,
    ChainPassedChecksDto, ChainViabilityDto, ConstructAuditReportDto, ConstructDiagnosticItemDto,
    ConstructNoveltyStatus, SkippedCheckDto,
};
use pvault_core::biophysics::{
    ConstructDiagnosticCategory, ConstructDiagnosticSeverity, ConstructPreFlightStatus,
};
use pvault_core::types::Residue;
use pvault_query::colabfold::{ParsedFastaChain, sanitize_glued_sv_suffix};
use std::collections::BTreeMap;

/// Maximum number of polypeptide chains supported in a single Construct Audit request (`16`).
pub const MAX_AUDIT_CHAINS: usize = 16;

/// Maximum total amino-acid residues supported across all chains in a single Construct Audit request (`16,384`).
pub const MAX_AUDIT_RESIDUES: usize = 16_384;

/// Maximum cleaned nucleotide bases accepted per chain prior to ORF/Frame1 translation
/// (`16,384 aa * 3 + 3 bp stop = 49,155 bp`; `INV-DNA-PRE-RESIDUE-STAGE-3`).
pub const MAX_DNA_INPUT_BP_PER_CHAIN: usize = MAX_AUDIT_RESIDUES * 3 + 3;

/// Maximum cumulative cleaned nucleotide bases accepted across all chains prior to ORF scanning
/// (`256 KiB`; `INV-DNA-PRE-RESIDUE-STAGE-3`).
pub const MAX_DNA_INPUT_TOTAL_BP: usize = 256 * 1024;

/// Per-chain DNA translation record produced in the pre-residue stage (`INV-DNA-PRE-RESIDUE-STAGE-3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainDnaTranslationRecord {
    pub chain_id: u32,
    pub metadata: pvault_core::dna::DnaTranslationMetadataDto,
}

/// Parsed multi-chain FASTA / raw amino-acid result alongside non-fatal input validation issues
/// and optional pre-residue DNA translation records.
#[derive(Clone, Debug)]
pub struct TolerantParsedChains {
    pub chains: Vec<ParsedFastaChain>,
    pub issues: Vec<AuditIssueDto>,
    pub dna_translations: Vec<ChainDnaTranslationRecord>,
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
const _: () = assert!(core::mem::size_of::<Option<RawInputRejectionKind>>() == 1);

#[inline]
fn is_pdb_id_token(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    if bytes.len() < 4 || !bytes[0].is_ascii_digit() {
        return false;
    }
    if !bytes[1..4].iter().all(u8::is_ascii_alphanumeric)
        || !bytes[1..4].iter().any(u8::is_ascii_alphabetic)
    {
        return false;
    }
    if bytes.len() == 4 {
        return true;
    }
    if matches!(bytes[4], b'_' | b'.') {
        let suffix = &bytes[5..];
        return (1..=4).contains(&suffix.len()) && suffix.iter().all(u8::is_ascii_alphanumeric);
    }
    false
}

#[inline]
fn is_pfam_id_token(tok: &str) -> bool {
    let base = tok.split('.').next().unwrap_or(tok);
    let b = base.as_bytes();
    b.len() == 7
        && b[0].eq_ignore_ascii_case(&b'P')
        && b[1].eq_ignore_ascii_case(&b'F')
        && b[2..7].iter().all(u8::is_ascii_digit)
}

#[inline]
fn is_uniparc_id_token(tok: &str) -> bool {
    let b = tok.as_bytes();
    b.len() >= 10
        && b[..4].eq_ignore_ascii_case(b"UPI0")
        && b[4..].iter().all(u8::is_ascii_hexdigit)
}

#[inline]
fn is_afdb_id_token(tok: &str) -> bool {
    let Some(after_af) = tok
        .get(3..)
        .filter(|_| tok.get(..3).is_some_and(|p| p.eq_ignore_ascii_case("AF-")))
    else {
        return false;
    };
    let Some((acc, rest)) = after_af.split_once('-') else {
        return false;
    };
    if !(6..=16).contains(&acc.len())
        || !acc.bytes().all(|b| b.is_ascii_alphanumeric())
        || !acc.bytes().any(|b| b.is_ascii_digit())
    {
        return false;
    }
    let frag = rest.split_once('-').map_or(rest, |(f, _)| f);
    let fb = frag.as_bytes();
    fb.len() >= 2 && fb[0].eq_ignore_ascii_case(&b'F') && fb[1..].iter().all(u8::is_ascii_digit)
}

#[inline]
fn is_uniref_id_token(tok: &str) -> bool {
    tok.get(..6)
        .is_some_and(|p| p.eq_ignore_ascii_case("uniref"))
        && tok.contains('_')
}

#[inline]
fn is_pipe_db_header_token(tok: &str) -> bool {
    let Some((prefix, rest)) = tok.split_once('|') else {
        return false;
    };
    !rest.is_empty()
        && (prefix.eq_ignore_ascii_case("sp")
            || prefix.eq_ignore_ascii_case("tr")
            || prefix.eq_ignore_ascii_case("pdb")
            || prefix.eq_ignore_ascii_case("ref")
            || prefix.eq_ignore_ascii_case("gb")
            || prefix.eq_ignore_ascii_case("emb")
            || prefix.eq_ignore_ascii_case("dbj")
            || rest.contains('|'))
}

#[inline]
fn is_underscore_identifier_token(tok: &str) -> bool {
    if tok.len() > 48 {
        return false;
    }
    let Some((lhs, rhs)) = tok.split_once('_') else {
        return false;
    };
    !lhs.is_empty()
        && !rhs.is_empty()
        && lhs.bytes().all(|b| b.is_ascii_alphanumeric())
        && rhs
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

fn is_pasted_accession_input(trimmed: &str) -> bool {
    let mut words = trimmed.split_whitespace();
    let Some(first) = words.next() else {
        return false;
    };
    let is_single_token = words.next().is_none();
    if is_pipe_db_header_token(first)
        || is_uniref_id_token(first)
        || is_uniparc_id_token(first)
        || is_afdb_id_token(first)
    {
        return true;
    }
    if !is_single_token {
        return false;
    }
    let bare = first.trim_end_matches([',', ';']);
    pvault_storage::pdom::is_canonical_uniprot_accession(bare)
        || is_pdb_id_token(bare)
        || is_pfam_id_token(bare)
        || is_underscore_identifier_token(bare)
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
    },
}

fn classify_numbered_line(line: &str) -> Option<ParsedNumberedLine<'_>> {
    let tokens: Vec<&str> = line.split_ascii_whitespace().collect();
    if tokens.is_empty() {
        return None;
    }
    if is_step10_ruler_line(&tokens) {
        return Some(ParsedNumberedLine::Ruler {
            token_count: tokens.len(),
        });
    }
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
    })
}

fn validate_lead_indices(lines: &[ParsedNumberedLine<'_>]) -> bool {
    let mut indexed: Vec<(u32, usize, bool, bool)> = Vec::new();
    for ln in lines {
        if let ParsedNumberedLine::Sequence {
            lead_idx: Some(idx),
            body_tokens,
            body_aa_count,
            has_interior_digit_tok,
            body_uniform_block,
            ..
        } = ln
        {
            if *has_interior_digit_tok || *body_aa_count == 0 {
                return false;
            }
            indexed.push((
                *idx,
                *body_aa_count,
                *body_uniform_block,
                body_tokens_are_ten_aa_blocks(body_tokens),
            ));
        }
    }
    match indexed.as_slice() {
        [] => false,
        [(idx, aa_cnt, _, is_ten_blocks)] => *is_ten_blocks || (*idx == 1 && *aa_cnt >= 10),
        many => {
            for (pos, &(idx, aa_cnt, uniform, _)) in many.iter().enumerate() {
                let is_last = pos + 1 == many.len();
                if !is_last && !uniform {
                    return false;
                }
                if let Some(&(next_idx, _, _, _)) = many.get(pos + 1) {
                    let Some(delta) = next_idx.checked_sub(idx) else {
                        return false;
                    };
                    if usize::try_from(delta).ok() != Some(aa_cnt) {
                        return false;
                    }
                }
            }
            true
        }
    }
}

fn validate_trail_indices(lines: &[ParsedNumberedLine<'_>]) -> bool {
    let mut indexed: Vec<(u32, usize, bool, bool)> = Vec::new();
    for ln in lines {
        if let ParsedNumberedLine::Sequence {
            trail_idx: Some(idx),
            body_tokens,
            body_aa_count,
            has_interior_digit_tok,
            body_uniform_block,
            ..
        } = ln
        {
            if *has_interior_digit_tok || *body_aa_count == 0 {
                return false;
            }
            indexed.push((
                *idx,
                *body_aa_count,
                *body_uniform_block,
                body_tokens_are_ten_aa_blocks(body_tokens),
            ));
        }
    }
    match indexed.as_slice() {
        [] => false,
        [(idx, aa_cnt, _, is_ten_blocks)] => {
            usize::try_from(*idx).ok() == Some(*aa_cnt) && (*is_ten_blocks || *aa_cnt >= 10)
        }
        many => {
            for (pos, &(idx, aa_cnt, uniform, _)) in many.iter().enumerate() {
                let is_last = pos + 1 == many.len();
                if !is_last && !uniform {
                    return false;
                }
                if pos > 0 {
                    let prev_idx = many[pos - 1].0;
                    let Some(delta) = idx.checked_sub(prev_idx) else {
                        return false;
                    };
                    if usize::try_from(delta).ok() != Some(aa_cnt) {
                        return false;
                    }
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
fn token_is_canonical_20_or_gap(tok: &str) -> bool {
    tok.bytes().all(|b| {
        matches!(b, b'-' | b'.' | b'*')
            || (b.is_ascii_alphabetic() && Residue::from_ascii(b).is_some_and(|r| r.as_u8() < 20))
    })
}

/// Returns `true` iff `trimmed` is a clean `GenBank` / `UniProt` uniform-block sequence layout
/// (uniform-case, uniform-width pure-IUPAC blocks with optional validated boundary indices and/or
/// step-10 ruler lines), preventing lowercase 5-aa/10-aa blocks from triggering English prose
/// rejection while still rejecting English phrases (Titlecase, unnumbered non-10-aa word pairs,
/// and non-canonical 2-word inputs).
fn is_clean_uniform_sequence_block_layout(trimmed: &str) -> bool {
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
    if has_any_lead && !validate_lead_indices(&lines) {
        return false;
    }
    if has_any_trail && !validate_trail_indices(&lines) {
        return false;
    }
    let has_numbering = has_any_lead || has_any_trail || has_ruler;
    let mut expected_width: Option<usize> = None;
    let mut total_body_tokens = 0usize;
    let mut all_canonical_20 = true;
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
        all_canonical_20 &= body_tokens.iter().all(|t| token_is_canonical_20_or_gap(t));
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
            && (seq_lines.len() >= 2 || total_body_tokens >= 3 || all_canonical_20);
    }
    if expected_width.is_some_and(|w| w < 10) && seq_lines.len() < 2 && total_body_tokens < 3 {
        return false;
    }
    if seq_lines.len() == 1 && total_body_tokens <= 2 && !all_canonical_20 {
        return false;
    }
    true
}

fn is_non_sequence_prose(trimmed: &str, syntax: Option<AuditInputSyntax>) -> bool {
    let mut non_ws = 0usize;
    let mut punct_chars = 0usize;
    let mut non_iupac_non_digit = 0usize;
    let mut canonical_20 = 0usize;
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
        if matches!(b, b'-' | b'.' | b'*' | b':') {
            continue;
        }
        if b.is_ascii_digit() {
            continue;
        }
        if let Some(res) = Residue::from_ascii(b) {
            if res.as_u8() < 20 {
                canonical_20 += 1;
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
    if non_ws >= 4 && non_iupac_non_digit > canonical_20 {
        return true;
    }
    if canonical_20 == 0 && non_iupac_non_digit > 0 {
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
    if is_clean_uniform_sequence_block_layout(trimmed) {
        return false;
    }
    // Multi-word lowercase English prose vs. clean fixed-width lowercase GenBank/UniProt sequence blocks.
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
            if bytes.iter().any(|&b| {
                b.is_ascii_alphabetic() && Residue::from_ascii(b).is_none_or(|r| r.as_u8() >= 20)
            }) {
                has_non_canon_lower_word = true;
            }
        }
        prev_short_lower = tok_has_lower && stripped.len() <= 7;
    }
    alpha_words >= 2
        && has_lowercase
        && (has_titlecase || has_short_nonfinal_lower || has_non_canon_lower_word)
}

const THREE_LETTER_AA_CODES: [[u8; 3]; 26] = [
    *b"ALA", *b"ARG", *b"ASN", *b"ASP", *b"ASX", *b"CYS", *b"GLN", *b"GLU", *b"GLX", *b"GLY",
    *b"HIS", *b"ILE", *b"LEU", *b"LYS", *b"MET", *b"PHE", *b"PRO", *b"PYL", *b"SEC", *b"SER",
    *b"THR", *b"TRP", *b"TYR", *b"VAL", *b"XAA", *b"XLE",
];

#[inline]
fn is_canonical_three_letter_aa_token(tok: &str) -> bool {
    let b = tok.as_bytes();
    if b.len() != 3 {
        return false;
    }
    let key = [
        b[0].to_ascii_uppercase(),
        b[1].to_ascii_uppercase(),
        b[2].to_ascii_uppercase(),
    ];
    THREE_LETTER_AA_CODES.binary_search(&key).is_ok()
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

/// Deterministic fail-closed recognizer for 3-letter IUPAC amino-acid notation (`SYN-2`,
/// `INV-W1B-2`), e.g. `"Met-Ser-His-His-Trp-Gly"` or `"Ala, Arg, Asn, Asp"`.
///
/// Requires `>= 4` canonical 3-letter amino-acid tokens separated by `-`, `,`, or whitespace,
/// with every non-empty token having byte length `<= 4` and at least `80%` of non-cap tokens
/// matching canonical 3-letter codes, preventing false positives on gapped 1-letter alignments
/// (`"ACDEF---GHIKL"`) or wrapped 1-letter FASTA blocks.
fn is_three_letter_amino_acid_input(trimmed: &str) -> bool {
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
) -> Option<RawInputRejectionKind> {
    let trimmed = pvault_core::epistasis::trim_bom_and_whitespace(raw_seq);
    if trimmed.is_empty() {
        return None;
    }
    if is_pasted_accession_input(trimmed) {
        return Some(RawInputRejectionKind::PastedAccession);
    }
    if is_three_letter_amino_acid_input(trimmed) {
        return Some(RawInputRejectionKind::ThreeLetterAminoAcidCode);
    }
    if is_non_sequence_prose(trimmed, syntax) {
        return Some(RawInputRejectionKind::NonSequenceProse);
    }
    None
}

fn strip_leading_and_inline_comment_lines(normalized: &str) -> String {
    let mut out = String::with_capacity(normalized.len());
    for line in normalized.lines() {
        let trimmed = pvault_core::epistasis::trim_bom_and_whitespace(line);
        if trimmed.is_empty() || trimmed.starts_with('#') {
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
        return TolerantParsedChains {
            chains: Vec::new(),
            issues: vec![
                AuditIssueDto::for_complex(
                    AuditIssueSeverity::Error,
                    ConstructDiagnosticCategory::InputValidation,
                    AuditDiagnosticCode::EmptySequence,
                    "No amino acid sequence provided for construct audit.".to_owned(),
                )
                .with_remediation(
                    "Paste one or more protein sequences in FASTA or raw amino acid format.",
                ),
            ],
            dna_translations: Vec::new(),
        };
    }

    let raw_records = extract_raw_audit_records(trimmed);
    let raw_chain_count = raw_records.len();
    let mut chains: Vec<ParsedFastaChain> = Vec::new();
    let mut issues = Vec::new();
    let mut dna_translations = Vec::new();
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
            next_chain_id,
            &record,
            dna_mode,
            transl_table,
            &mut remaining_dna_bp,
            &mut issues,
        );
        let Some(mut residues) = (match dna_outcome {
            DnaIntakeOutcome::Translated(tr) => {
                dna_translations.push(ChainDnaTranslationRecord {
                    chain_id: next_chain_id,
                    metadata: tr.metadata,
                });
                Some(tr.residues)
            }
            DnaIntakeOutcome::RejectedFailClosed => None,
            DnaIntakeOutcome::ProteinModeOff => {
                parse_single_audit_chain_record(idx, next_chain_id, &record, &mut issues)
            }
        }) else {
            continue;
        };
        if residues.len() > rem {
            residues.truncate(rem);
            residue_budget_truncated = true;
        }
        total_residues += residues.len();
        chains.push(ParsedFastaChain {
            chain_id: u16::try_from(chains.len()).unwrap_or(0),
            header: record.header,
            raw_header: record.raw_header,
            residues,
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        });
    }

    append_post_parse_multimer_and_short_peptide_diagnostics(
        &chains,
        &dna_translations,
        &mut issues,
    );
    append_truncation_diagnostics(raw_chain_count, residue_budget_truncated, &mut issues);

    TolerantParsedChains {
        chains,
        issues,
        dna_translations,
    }
}

/// Closed pre-residue DNA intake outcome (`INV-DNA-PRE-RESIDUE-STAGE-3`, `INV-DNA-FAIL-CLOSED-1`).
///
/// Guarantees zero implicit fallback to protein parsing when explicit `dna_input_mode`
/// (`LongestOrf` or `Frame1`) receives unambiguous protein amino-acid letters, low-entropy
/// nucleotide repeats, or non-coding DNA with zero valid ORFs.
enum DnaIntakeOutcome {
    /// `dna_input_mode == DnaInputMode::Off`: delegate to standard protein FASTA intake.
    ProteinModeOff,
    /// Valid DNA translated into protein residues and structured translation metadata.
    Translated(pvault_core::dna::TranslatedDnaOrf),
    /// Explicit DNA mode rejected invalid input with a complex-scoped (`chain_id: None`)
    /// `INVALID_SEQUENCE_INPUT` diagnostic; caller MUST skip this record without falling back.
    RejectedFailClosed,
}

/// Minimum cleaned nucleotide length (`15 bp` = 5 codons) above which 1- or 2-base low-entropy
/// nucleotide repeats (`H <= 1.0` bit, e.g. `CGC*60`, `AT*80`, poly-`G`) fail closed in explicit
/// DNA intake modes.
const MIN_DNA_ENTROPY_GATE_BP: usize = 15;

/// Computes 4-state canonical nucleotide (`A, C, G, T`) Shannon entropy in bits (`0.0..=2.0`).
#[expect(
    clippy::cast_precision_loss,
    reason = "Cleaned DNA length is capped at 49,155 bp and converts losslessly to f64"
)]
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

/// Emits a complex-scoped (`chain_id: None`) fail-closed `INVALID_SEQUENCE_INPUT` diagnostic for
/// an explicit DNA-mode rejection so skipped records never produce dangling or colliding chain IDs.
fn push_dna_fail_closed_issue(
    raw_record_idx: usize,
    hdr: &str,
    dna_mode: pvault_core::dna::DnaInputMode,
    reason: &str,
    remediation: &str,
    issues: &mut Vec<AuditIssueDto>,
) {
    let seg_num = raw_record_idx + 1;
    let mode_tok = dna_mode.as_str();
    issues.push(
        AuditIssueDto::for_complex(
            AuditIssueSeverity::Error,
            ConstructDiagnosticCategory::InputValidation,
            AuditDiagnosticCode::InvalidSequenceInput,
            format!(
                "Explicit DNA input mode ('{mode_tok}') rejected input segment #{seg_num} ('{hdr}'): {reason}"
            ),
        )
        .with_remediation(remediation),
    );
}

/// Validates raw explicit-DNA input pre-residue (rejecting prose/accessions, exhausted bp budget,
/// non-IUPAC protein letters, `< 3 bp` / zero canonical bases, and low-entropy repeats `H <= 1.0`
/// bit) and returns cleaned uppercase ACGTN DNA bytes, or `None` after emitting a complex-scoped
/// `INVALID_SEQUENCE_INPUT` diagnostic.
fn validate_and_clean_explicit_dna(
    raw_record_idx: usize,
    record: &RawAuditChainRecord,
    dna_mode: pvault_core::dna::DnaInputMode,
    remaining_dna_bp: usize,
    issues: &mut Vec<AuditIssueDto>,
) -> Option<Vec<u8>> {
    if let Some(rejection) = classify_invalid_sequence_input(&record.raw_seq, Some(record.syntax)) {
        push_invalid_sequence_input_issue(raw_record_idx, &record.raw_seq, rejection, issues);
        return None;
    }
    if remaining_dna_bp < 3 {
        push_dna_fail_closed_issue(
            raw_record_idx,
            record.header.as_str(),
            dna_mode,
            "construct DNA base-pair intake budget (262,144 bp) was exhausted before this chain.",
            "Split multi-chain plasmid/CDS submissions into smaller batches within the 262,144 bp ceiling.",
            issues,
        );
        return None;
    }

    let bp_cap = MAX_DNA_INPUT_BP_PER_CHAIN.min(remaining_dna_bp);
    let (cleaned, had_non_iupac, saw_canonical) =
        pvault_core::dna::clean_nucleotide_bases(&record.raw_seq, bp_cap);
    if had_non_iupac {
        push_dna_fail_closed_issue(
            raw_record_idx,
            record.header.as_str(),
            dna_mode,
            "input contains non-IUPAC nucleotide characters (e.g. protein amino-acid letters E/F/I/L/P/Q); refusing implicit protein fallback.",
            "Use dna_input_mode='off' for protein amino-acid sequences, or supply a valid IUPAC DNA/RNA coding sequence (A/C/G/T/U).",
            issues,
        );
        return None;
    }
    if cleaned.len() < 3 || !saw_canonical {
        push_dna_fail_closed_issue(
            raw_record_idx,
            record.header.as_str(),
            dna_mode,
            "input contains fewer than 3 canonical DNA/RNA bases (A/C/G/T/U).",
            "Supply at least one valid DNA/RNA coding triplet (>= 3 canonical A/C/G/T/U bases) or switch dna_input_mode to 'off'.",
            issues,
        );
        return None;
    }
    if cleaned.len() >= MIN_DNA_ENTROPY_GATE_BP {
        let entropy = dna_shannon_entropy_bits(&cleaned);
        if entropy <= 1.0 {
            push_dna_fail_closed_issue(
                raw_record_idx,
                record.header.as_str(),
                dna_mode,
                &format!(
                    "low-entropy repetitive nucleotide sequence ({} bp, H = {entropy:.2} <= 1.00 bits) is non-coding and cannot be audited as a protein construct.",
                    cleaned.len()
                ),
                "Supply a real coding DNA sequence (CDS) with >= 3 distinct bases (H > 1.00 bits) or switch dna_input_mode to 'off'.",
                issues,
            );
            return None;
        }
    }
    Some(cleaned)
}

/// Pre-residue DNA detection and ORF/Frame1 translation stage (`INV-DNA-PRE-RESIDUE-STAGE-3`).
fn try_translate_raw_record_as_dna(
    raw_record_idx: usize,
    chain_id_1based: u32,
    record: &RawAuditChainRecord,
    dna_mode: pvault_core::dna::DnaInputMode,
    transl_table: pvault_core::dna::DnaTranslTable,
    remaining_dna_bp: &mut usize,
    issues: &mut Vec<AuditIssueDto>,
) -> DnaIntakeOutcome {
    use pvault_core::dna::{DnaInputMode, translate_frame1, translate_longest_orf};

    if dna_mode == DnaInputMode::Off {
        return DnaIntakeOutcome::ProteinModeOff;
    }
    let Some(cleaned) = validate_and_clean_explicit_dna(
        raw_record_idx,
        record,
        dna_mode,
        *remaining_dna_bp,
        issues,
    ) else {
        return DnaIntakeOutcome::RejectedFailClosed;
    };

    let translated = match dna_mode {
        DnaInputMode::Off => return DnaIntakeOutcome::ProteinModeOff,
        DnaInputMode::Frame1 => {
            let Some(orf) = translate_frame1(&cleaned, transl_table) else {
                push_dna_fail_closed_issue(
                    raw_record_idx,
                    record.header.as_str(),
                    dna_mode,
                    "Frame +1 translation produced zero sense amino-acid codons (all stop codons).",
                    "Verify the coding frame or supply a valid protein-coding DNA sequence.",
                    issues,
                );
                return DnaIntakeOutcome::RejectedFailClosed;
            };
            orf
        }
        DnaInputMode::LongestOrf => {
            let Some(orf) = translate_longest_orf(&cleaned, transl_table) else {
                push_dna_fail_closed_issue(
                    raw_record_idx,
                    record.header.as_str(),
                    dna_mode,
                    "no valid start-initiated open reading frame (ORF) was found across all 6 reading frames.",
                    "Supply a DNA sequence containing a valid start codon (ATG, or GTG/TTG under Bacterial11), or use dna_input_mode='frame1' for a headless CDS fragment.",
                    issues,
                );
                return DnaIntakeOutcome::RejectedFailClosed;
            };
            orf
        }
    };

    *remaining_dna_bp = remaining_dna_bp.saturating_sub(cleaned.len());
    append_translated_dna_anomaly_diagnostics(
        chain_id_1based,
        record.header.as_str(),
        &translated,
        issues,
    );
    DnaIntakeOutcome::Translated(translated)
}

fn push_premature_stop_truncation_warning(
    chain_id_1based: u32,
    hdr: &str,
    translated: &pvault_core::dna::TranslatedDnaOrf,
    trunc: pvault_core::dna::PrematureStopTruncation,
    issues: &mut Vec<AuditIssueDto>,
) {
    let residues_len = translated.residues.len();
    let span_pos1 = trunc
        .stop_codon_pos1
        .clamp(1, u16::try_from(residues_len.max(1)).unwrap_or(u16::MAX));
    let pos_span = pvault_core::types::ConstructSpan1::from_raw_1based(span_pos1, span_pos1);
    let detail = if trunc.shifted_to_downstream_orf {
        format!(
            "Detected {} upstream premature internal stop codon ('*') in forward coding DNA chain '{hdr}' (first at bp {}, codon {}); longest_orf shifted downstream to bp {}..={} (frame {:+}) instead of translating from the original start codon.",
            trunc.stop_count,
            trunc.stop_bp1,
            trunc.stop_codon_pos1,
            translated.metadata.cds_bp_span.start_bp1,
            translated.metadata.cds_bp_span.end_bp1,
            translated.metadata.frame,
        )
    } else {
        format!(
            "Detected premature internal stop codon ('*') in forward coding DNA chain '{hdr}' at bp {} (codon {}), truncating the translated ORF ({residues_len} aa) before an uninterrupted downstream coding continuation.",
            trunc.stop_bp1, trunc.stop_codon_pos1,
        )
    };
    issues.push(
        AuditIssueDto::for_chain(
            chain_id_1based,
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::InputValidation,
            pos_span,
            AuditDiagnosticCode::InternalStopCodon,
            detail,
        )
        .with_remediation(
            "Inspect the premature stop codon for nonsense/frameshift mutations, repair the coding sequence, or re-run in dna_input_mode='frame1' to view all in-frame stops.",
        ),
    );
}

fn collect_translated_dna_anomaly_stats(
    translated: &pvault_core::dna::TranslatedDnaOrf,
) -> ParsedChainAnomalyStats {
    let mut stats = ParsedChainAnomalyStats::new();
    for &stop_pos1 in &translated.internal_stop_positions1 {
        stats.record_internal_stops(1, stop_pos1);
    }
    for (idx, &res) in translated.residues.iter().enumerate() {
        if res.is_canonical() {
            stats.canonical_20_count += 1;
        }
        if res == Residue::X {
            let pos1 = u16::try_from(idx + 1).unwrap_or(u16::MAX);
            stats.record_ambiguous(b'X', pos1);
        }
    }
    stats
}

fn append_translated_dna_anomaly_diagnostics(
    chain_id_1based: u32,
    hdr: &str,
    translated: &pvault_core::dna::TranslatedDnaOrf,
    issues: &mut Vec<AuditIssueDto>,
) {
    let stats = collect_translated_dna_anomaly_stats(translated);
    // Check internal stops (both Frame1 stripped stops and LongestOrf premature stop truncation),
    // excessive/partial ambiguity, and ultra-short peptides, without re-running
    // `NUCLEOTIDE_LIKE_SEQUENCE` on the already-translated polypeptide.
    let residues_len = translated.residues.len();
    if let Some(trunc) = translated.premature_stop_truncation {
        push_premature_stop_truncation_warning(chain_id_1based, hdr, translated, trunc, issues);
    } else if stats.internal_stop_count > 0 {
        let pos_span = stats
            .first_internal_stop_pos1
            .and_then(|p| pvault_core::types::ConstructSpan1::from_raw_1based(p, p));
        let positions = stats.internal_stop_positions_label();
        issues.push(
            AuditIssueDto::for_chain(
                chain_id_1based,
                AuditIssueSeverity::Error,
                ConstructDiagnosticCategory::InputValidation,
                pos_span,
                AuditDiagnosticCode::InternalStopCodon,
                format!(
                    "Detected {} internal stop codon ('*') in translated DNA chain '{hdr}' at residue position(s) {positions}; stripped '*' to continue evaluating downstream sequence.",
                    stats.internal_stop_count
                ),
            )
            .with_remediation(
                "Remove internal stop codons (premature translation termination / frameshift) or switch to Longest ORF mode.",
            ),
        );
    }
    let is_excessively_ambiguous = stats.ambiguous_count.saturating_mul(2) > residues_len
        || (residues_len >= MIN_CANONICAL_RESIDUES_WHEN_AMBIGUOUS
            && stats.ambiguous_count > 0
            && stats.canonical_20_count < MIN_CANONICAL_RESIDUES_WHEN_AMBIGUOUS);
    if is_excessively_ambiguous {
        issues.push(
            AuditIssueDto::for_chain(
                chain_id_1based,
                AuditIssueSeverity::Error,
                ConstructDiagnosticCategory::InputValidation,
                pvault_core::types::ConstructSpan1::from_raw_1based(
                    1,
                    u16::try_from(residues_len).unwrap_or(u16::MAX),
                ),
                AuditDiagnosticCode::AmbiguousResidueSequence,
                format!(
                    "Translated DNA chain '{hdr}' contains excessive ambiguous codons ({}/{residues_len} X; {} canonical amino acid(s)) and cannot be reliably audited.",
                    stats.ambiguous_count, stats.canonical_20_count
                ),
            )
            .with_remediation(
                "Resolve ambiguous IUPAC bases (N/R/Y/...) in the coding DNA before auditing.",
            ),
        );
    } else if stats.ambiguous_count > 0 {
        let pos_span = stats
            .first_ambiguous_pos1
            .and_then(|p| pvault_core::types::ConstructSpan1::from_raw_1based(p, p));
        issues.push(
            AuditIssueDto::for_chain(
                chain_id_1based,
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::InputValidation,
                pos_span,
                AuditDiagnosticCode::AmbiguousResidueDetected,
                format!(
                    "Detected {} ambiguous codon(s) translating to X in chain '{hdr}' (first at residue {}); resolve degenerate bases before cloning.",
                    stats.ambiguous_count,
                    stats.first_ambiguous_pos1.unwrap_or(1)
                ),
            )
            .with_remediation("Resolve ambiguous DNA bases (N/R/Y/...) to A/C/G/T."),
        );
    } else if (1..MIN_PROTEIN_AUDIT_PEPTIDE_LEN).contains(&residues_len) {
        issues.push(
            AuditIssueDto::for_chain(
                chain_id_1based,
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::InputValidation,
                pvault_core::types::ConstructSpan1::from_raw_1based(
                    1,
                    u16::try_from(residues_len).unwrap_or(u16::MAX),
                ),
                AuditDiagnosticCode::TooShortPeptide,
                format!(
                    "Translated DNA chain '{hdr}' is an ultra-short peptide ({residues_len} aa < {MIN_PROTEIN_AUDIT_PEPTIDE_LEN} aa minimum); globular folding, topology, hydropathy, isoelectric buffer, and homology audits skipped."
                ),
            )
            .with_remediation(
                "Supply a full-length coding sequence (>= 30 bp / >= 10 aa) to evaluate globular biophysics and homology.",
            ),
        );
    }
}

fn append_truncation_diagnostics(
    raw_chain_count: usize,
    residue_budget_truncated: bool,
    issues: &mut Vec<AuditIssueDto>,
) {
    if raw_chain_count > MAX_AUDIT_CHAINS || residue_budget_truncated {
        issues.push(
            AuditIssueDto::for_complex(
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::InputValidation,
                AuditDiagnosticCode::AuditInputTruncatedWarn,
                format!(
                    "Audit input exceeded ceiling ({raw_chain_count} chain(s) submitted; capped at {MAX_AUDIT_CHAINS} chains and {MAX_AUDIT_RESIDUES} total aa)."
                ),
            )
            .with_remediation(
                "Split giant hetero-oligomeric assemblies into sub-complexes of <= 16 chains and <= 16,384 aa.",
            ),
        );
    }
}

#[inline]
fn default_chain_header(idx0: usize) -> String {
    format!("query_{}", idx0 + 1)
}

fn extract_raw_audit_records(trimmed: &str) -> Vec<RawAuditChainRecord> {
    let mut raw_records: Vec<RawAuditChainRecord> = Vec::new();
    let trimmed = pvault_core::epistasis::trim_bom_and_whitespace(trimmed);
    if trimmed.starts_with('>') {
        let mut cur_hdr: Option<(String, String)> = None;
        let mut cur_seq = String::new();
        for line in trimmed.lines() {
            let line = pvault_core::epistasis::trim_bom_and_whitespace(line);
            if line.is_empty() || line.starts_with('#') {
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
    } else if classify_invalid_sequence_input(trimmed, None).is_some()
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
    formatting_line_number_tokens: usize,
    fasta_colon_chars: usize,
    gap_chars: usize,
    internal_stop_count: usize,
    first_internal_stop_pos1: Option<u16>,
    internal_stop_samples: [u16; 4],
    internal_stop_sample_len: usize,
    ambiguous_count: usize,
    first_ambiguous_pos1: Option<u16>,
    ambiguous_letter_mask: u8,
    canonical_20_count: usize,
}

impl ParsedChainAnomalyStats {
    fn new() -> Self {
        Self {
            invalid_chars: 0,
            formatting_line_number_tokens: 0,
            fasta_colon_chars: 0,
            gap_chars: 0,
            internal_stop_count: 0,
            first_internal_stop_pos1: None,
            internal_stop_samples: [0; 4],
            internal_stop_sample_len: 0,
            ambiguous_count: 0,
            first_ambiguous_pos1: None,
            ambiguous_letter_mask: 0,
            canonical_20_count: 0,
        }
    }

    fn record_internal_stops(&mut self, count: usize, pos_1based: u16) {
        if count == 0 {
            return;
        }
        if self.first_internal_stop_pos1.is_none() {
            self.first_internal_stop_pos1 = Some(pos_1based);
        }
        for _ in 0..count {
            if self.internal_stop_sample_len < self.internal_stop_samples.len() {
                self.internal_stop_samples[self.internal_stop_sample_len] = pos_1based;
                self.internal_stop_sample_len += 1;
            }
        }
        self.internal_stop_count += count;
    }

    fn record_ambiguous(&mut self, upper_ascii: u8, pos_1based: u16) {
        let bit = match upper_ascii {
            b'X' => 1u8 << 0,
            b'B' => 1u8 << 1,
            b'Z' => 1u8 << 2,
            b'J' => 1u8 << 3,
            _ => return,
        };
        if self.first_ambiguous_pos1.is_none() {
            self.first_ambiguous_pos1 = Some(pos_1based);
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

    fn internal_stop_positions_label(&self) -> String {
        let mut out = String::new();
        for &pos in &self.internal_stop_samples[..self.internal_stop_sample_len] {
            if !out.is_empty() {
                out.push_str(", ");
            }
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!("{pos}"));
        }
        if self.internal_stop_count > self.internal_stop_sample_len {
            let extra = self.internal_stop_count - self.internal_stop_sample_len;
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!(" (+{extra} more)"));
        }
        out
    }
}

/// Minimum residue length (`10 aa`) for standalone globular protein folding, topology, hydropathy,
/// and isoelectric buffer auditing (`INV-P2-7-ULTRA-SHORT-PEPTIDE`).
pub(crate) const MIN_PROTEIN_AUDIT_PEPTIDE_LEN: usize = 10;

/// Minimum residue length (`7 aa`) for peptide ligands (e.g., MHC class-I 8–9 mer epitopes)
/// admitted inside multi-chain submissions alongside at least one valid `>= 10 aa` partner protein.
pub(crate) const MIN_MULTIMER_PEPTIDE_LIGAND_LEN: usize = 7;

fn chain_has_issue_code(
    issues: &[AuditIssueDto],
    chain_id_1based: u32,
    code: AuditDiagnosticCode,
) -> bool {
    issues
        .iter()
        .any(|d| d.chain_id == Some(chain_id_1based) && d.code == code)
}

fn append_post_parse_multimer_and_short_peptide_diagnostics(
    chains: &[ParsedFastaChain],
    dna_translations: &[ChainDnaTranslationRecord],
    issues: &mut Vec<AuditIssueDto>,
) {
    // 1. Permutation-invariant multimer peptide admission (7..=9 aa, e.g. pMHC 9-mer `GILGFVFTL`):
    //    requires at least one valid (non-short-circuited) partner protein of length >= 10 aa.
    //    Skips DNA-translated chains (handled in `append_translated_dna_anomaly_diagnostics`) and
    //    chains already carrying `AmbiguousResidueSequence` or `TooShortPeptide`.
    let has_valid_globular_partner = chains.len() >= 2
        && chains.iter().enumerate().any(|(idx, ch)| {
            let cid = u32::try_from(idx + 1).unwrap_or(1);
            ch.residues.len() >= MIN_PROTEIN_AUDIT_PEPTIDE_LEN
                && !chain_has_issue_code(issues, cid, AuditDiagnosticCode::AmbiguousResidueSequence)
                && !chain_has_issue_code(issues, cid, AuditDiagnosticCode::NucleotideLikeSequence)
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
            || chain_has_issue_code(issues, cid, AuditDiagnosticCode::TooShortPeptide)
            || chain_has_issue_code(issues, cid, AuditDiagnosticCode::AmbiguousResidueSequence)
        {
            continue;
        }
        let hdr = ch.header.as_str();
        issues.push(
            AuditIssueDto::for_chain(
                cid,
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::InputValidation,
                pvault_core::types::ConstructSpan1::from_raw_1based(
                    1,
                    u16::try_from(len).unwrap_or(u16::MAX),
                ),
                AuditDiagnosticCode::TooShortPeptide,
                format!(
                    "Chain '{hdr}' is an ultra-short peptide ({len} aa < {MIN_PROTEIN_AUDIT_PEPTIDE_LEN} aa minimum); globular folding, topology, hydropathy, isoelectric buffer, and homology audits skipped."
                ),
            )
            .with_remediation(
                "Supply the full-length protein or a construct of at least 10 residues to evaluate globular biophysics, expression topology, and homology.",
            ),
        );
    }

    // 2. Duplicate non-identical FASTA chain header warning (`DUPLICATE_CHAIN_HEADER`):
    //    homomer copies with identical sequences are allowed silently; distinct sequences sharing
    //    an identical header label emit a Warning on each conflicting duplicate chain.
    if chains.len() >= 2 {
        for j in 1..chains.len() {
            let hdr_j = chains[j].header.as_str();
            let conflict_first = (0..j)
                .find(|&i| chains[i].header == hdr_j && chains[i].residues != chains[j].residues);
            if let Some(first_idx) = conflict_first {
                let first_cid = u32::try_from(first_idx + 1).unwrap_or(1);
                let dup_cid = u32::try_from(j + 1).unwrap_or(1);
                issues.push(
                    AuditIssueDto::for_chain(
                        dup_cid,
                        AuditIssueSeverity::Warning,
                        ConstructDiagnosticCategory::InputValidation,
                        None,
                        AuditDiagnosticCode::DuplicateChainHeader,
                        format!(
                            "Duplicate FASTA header '{hdr_j}' on chain #{dup_cid} ({} aa) conflicts with non-identical chain #{first_cid} ({} aa).",
                            chains[j].residues.len(),
                            chains[first_idx].residues.len(),
                        ),
                    )
                    .with_remediation(format!(
                        "Assign distinct FASTA headers (e.g. '>{hdr_j}_1' and '>{hdr_j}_2') to non-identical chains in multi-chain submissions."
                    )),
                );
            }
        }
    }
}

fn append_parsed_chain_anomaly_diagnostics(
    chain_id_1based: u32,
    hdr: &str,
    residues: &[Residue],
    stats: &ParsedChainAnomalyStats,
    issues: &mut Vec<AuditIssueDto>,
) {
    append_parsed_chain_sequence_anomalies(chain_id_1based, hdr, residues, stats, issues);
    append_parsed_chain_formatting_anomalies(chain_id_1based, hdr, stats, issues);
}

fn append_parsed_chain_sequence_anomalies(
    chain_id_1based: u32,
    hdr: &str,
    residues: &[Residue],
    stats: &ParsedChainAnomalyStats,
    issues: &mut Vec<AuditIssueDto>,
) {
    let residues_len = residues.len();
    if stats.internal_stop_count > 0 {
        let pos_span = stats
            .first_internal_stop_pos1
            .and_then(|p| pvault_core::types::ConstructSpan1::from_raw_1based(p, p));
        let positions = stats.internal_stop_positions_label();
        issues.push(
            AuditIssueDto::for_chain(
                chain_id_1based,
                AuditIssueSeverity::Error,
                ConstructDiagnosticCategory::InputValidation,
                pos_span,
                AuditDiagnosticCode::InternalStopCodon,
                format!(
                    "Detected {} internal stop codon ('*') in chain '{hdr}' at residue position(s) {positions}; stripped '*' to continue evaluating downstream sequence.",
                    stats.internal_stop_count
                ),
            )
            .with_remediation(
                "Remove internal stop codons (premature translation termination / frameshift) or split multi-ORF inputs into separate chains.",
            ),
        );
    }
    let is_excessively_ambiguous = stats.ambiguous_count.saturating_mul(2) > residues_len
        || (residues_len >= MIN_CANONICAL_RESIDUES_WHEN_AMBIGUOUS
            && stats.ambiguous_count > 0
            && stats.canonical_20_count < MIN_CANONICAL_RESIDUES_WHEN_AMBIGUOUS);
    if is_excessively_ambiguous {
        let letters = stats.ambiguous_letters_label();
        issues.push(
            AuditIssueDto::for_chain(
                chain_id_1based,
                AuditIssueSeverity::Error,
                ConstructDiagnosticCategory::InputValidation,
                pvault_core::types::ConstructSpan1::from_raw_1based(
                    1,
                    u16::try_from(residues_len).unwrap_or(u16::MAX),
                ),
                AuditDiagnosticCode::AmbiguousResidueSequence,
                format!(
                    "Chain '{hdr}' contains excessive ambiguous IUPAC residues ({}/{residues_len} {letters}; {} canonical amino acid(s)) and cannot be reliably audited for homology or 3D structure.",
                    stats.ambiguous_count, stats.canonical_20_count
                ),
            )
            .with_remediation(
                "Provide a resolved protein sequence with <= 50% ambiguous residues and at least 15 canonical amino acids.",
            ),
        );
    } else if stats.ambiguous_count > 0 {
        let pos_span = stats
            .first_ambiguous_pos1
            .and_then(|p| pvault_core::types::ConstructSpan1::from_raw_1based(p, p));
        let letters = stats.ambiguous_letters_label();
        issues.push(
            AuditIssueDto::for_chain(
                chain_id_1based,
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::InputValidation,
                pos_span,
                AuditDiagnosticCode::AmbiguousResidueDetected,
                format!(
                    "Detected {} ambiguous IUPAC residue(s) ({letters}) in chain '{hdr}' (first at position {}); preserved in-place for coordinate alignment, which reduces biophysical and homology accuracy.",
                    stats.ambiguous_count,
                    stats.first_ambiguous_pos1.unwrap_or(1)
                ),
            )
            .with_remediation(
                "Resolve ambiguous X/B/Z/J residues to canonical amino acids before cloning and expression.",
            ),
        );
    }
    append_nucleotide_like_anomaly(chain_id_1based, hdr, residues, issues);
}

fn append_nucleotide_like_anomaly(
    chain_id_1based: u32,
    hdr: &str,
    residues: &[Residue],
    issues: &mut Vec<AuditIssueDto>,
) {
    let residues_len = residues.len();
    if let Some(ev) = pvault_core::biophysics::evaluate_nucleotide_like_sequence(residues) {
        issues.push(
            AuditIssueDto::for_chain(
                chain_id_1based,
                AuditIssueSeverity::Error,
                ConstructDiagnosticCategory::InputValidation,
                pvault_core::types::ConstructSpan1::from_raw_1based(
                    1,
                    u16::try_from(residues_len).unwrap_or(u16::MAX),
                ),
                AuditDiagnosticCode::NucleotideLikeSequence,
                format!(
                    "Chain '{hdr}' appears to be an untranslated DNA/RNA sequence ({}/{residues_len} A/C/G/T/U/N bases, H = {:.2} bits, NT-vs-AA LLR = +{:.1} bits).",
                    ev.nt_count, ev.entropy_bits, ev.llr_bits
                ),
            )
            .with_remediation(
                "Translate the nucleotide coding sequence (CDS) into protein amino acids before auditing.",
            ),
        );
    } else if is_pure_cpg_microsatellite_dna_repeat(residues) {
        issues.push(
            AuditIssueDto::for_chain(
                chain_id_1based,
                AuditIssueSeverity::Error,
                ConstructDiagnosticCategory::InputValidation,
                pvault_core::types::ConstructSpan1::from_raw_1based(
                    1,
                    u16::try_from(residues_len).unwrap_or(u16::MAX),
                ),
                AuditDiagnosticCode::NucleotideLikeSequence,
                format!(
                    "Chain '{hdr}' is a pure 2-base C/G nucleotide repeat ({residues_len}/{residues_len} C/G characters; non-protein CpG/GC microsatellite) and cannot be audited as a Cys/Gly protein."
                ),
            )
            .with_remediation(
                "Supply a real protein amino-acid sequence or a coding DNA sequence (CDS) rather than a low-entropy C/G nucleotide repeat.",
            ),
        );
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

fn append_parsed_chain_formatting_anomalies(
    chain_id_1based: u32,
    hdr: &str,
    stats: &ParsedChainAnomalyStats,
    issues: &mut Vec<AuditIssueDto>,
) {
    if stats.gap_chars > 0 {
        issues.push(AuditIssueDto::for_chain(
            chain_id_1based,
            AuditIssueSeverity::Info,
            ConstructDiagnosticCategory::InputValidation,
            None,
            AuditDiagnosticCode::AlignmentGapsStripped,
            format!(
                "Stripped {} alignment gap character(s) ('-'/'.') from chain '{hdr}' prior to construct evaluation.",
                stats.gap_chars
            ),
        ));
    }
    if stats.fasta_colon_chars > 0 {
        issues.push(
            AuditIssueDto::for_chain(
                chain_id_1based,
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::InputValidation,
                None,
                AuditDiagnosticCode::FastaColonSeparatorIgnored,
                format!(
                    "Ignored {} ':' character(s) inside FASTA chain '{hdr}'; ':' only splits chains in raw non-FASTA mode, so flanking residues were concatenated into one chain.",
                    stats.fasta_colon_chars
                ),
            )
            .with_remediation(
                "Use separate '>chain' FASTA headers on new lines to submit multiple chains in FASTA mode, or omit '>' headers to use ':'-delimited raw chains.",
            ),
        );
    }
    if stats.invalid_chars > 0 {
        issues.push(
            AuditIssueDto::for_chain(
                chain_id_1based,
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::InputValidation,
                None,
                AuditDiagnosticCode::NonIupacCharactersStripped,
                format!(
                    "Ignored {} non-canonical character(s) in chain '{hdr}'.",
                    stats.invalid_chars
                ),
            )
            .with_remediation("Remove digits or non-IUPAC formatting artifacts."),
        );
    } else if stats.formatting_line_number_tokens > 0 {
        issues.push(AuditIssueDto::for_chain(
            chain_id_1based,
            AuditIssueSeverity::Info,
            ConstructDiagnosticCategory::InputValidation,
            None,
            AuditDiagnosticCode::NonIupacCharactersStripped,
            format!(
                "Stripped {} GenBank/UniProt sequence-numbering token(s) from chain '{hdr}' prior to construct evaluation.",
                stats.formatting_line_number_tokens
            ),
        ));
    }
}

pub(crate) fn invalid_sequence_input_reason_and_remediation(
    rejection: RawInputRejectionKind,
) -> (&'static str, &'static str) {
    match rejection {
        RawInputRejectionKind::PastedAccession => (
            "looks like a database accession identifier rather than an amino acid sequence",
            "Resolve database accessions to their amino acid sequence first (e.g., via pvault_lookup_accession or UniProt/PDB fetch), then submit the FASTA or raw protein sequence.",
        ),
        RawInputRejectionKind::NonSequenceProse => (
            "appears to be non-sequence prose or invalid markup rather than an amino acid sequence",
            "Submit one or more valid protein sequences in FASTA (>header\\nSEQUENCE) or raw amino acid format (resolve accessions via pvault_lookup_accession first).",
        ),
        RawInputRejectionKind::ThreeLetterAminoAcidCode => (
            "appears to use 3-letter IUPAC amino acid codes (e.g., Met-Ser-His-Gly) rather than 1-letter amino acid notation",
            "Convert 3-letter amino acid codes to canonical 1-letter IUPAC amino acid codes (e.g., Met-Ser-His-Gly -> MSHG) before submitting for construct audit.",
        ),
    }
}

fn push_invalid_sequence_input_issue(
    raw_record_idx: usize,
    raw_seq: &str,
    rejection: RawInputRejectionKind,
    issues: &mut Vec<AuditIssueDto>,
) {
    let preview: String = pvault_core::epistasis::trim_bom_and_whitespace(raw_seq)
        .chars()
        .take(64)
        .collect();
    let (reason, remediation) = invalid_sequence_input_reason_and_remediation(rejection);
    let msg = format!(
        "Input segment #{} ('{preview}') {reason}.",
        raw_record_idx + 1
    );
    issues.push(
        AuditIssueDto::for_complex(
            AuditIssueSeverity::Error,
            ConstructDiagnosticCategory::InputValidation,
            AuditDiagnosticCode::InvalidSequenceInput,
            msg,
        )
        .with_remediation(remediation),
    );
}

fn parse_token_chars_into_residues(
    token: &str,
    syntax: AuditInputSyntax,
    residues: &mut Vec<Residue>,
    stats: &mut ParsedChainAnomalyStats,
    pending_stops: &mut (usize, u16),
) {
    for ch in token.chars() {
        if ch.is_ascii_whitespace() {
            continue;
        }
        if !ch.is_ascii() {
            stats.invalid_chars += 1;
            continue;
        }
        let b = ch as u8;
        if b == b'-' || b == b'.' {
            stats.gap_chars += 1;
            continue;
        }
        if b == b'*' {
            if pending_stops.0 == 0 {
                pending_stops.1 = u16::try_from(residues.len() + 1).unwrap_or(u16::MAX);
            }
            pending_stops.0 += 1;
            continue;
        }
        if syntax == AuditInputSyntax::Fasta && b == b':' {
            stats.fasta_colon_chars += 1;
            continue;
        }
        let upper = b.to_ascii_uppercase();
        if let Some(res) = Residue::from_ascii(b) {
            if pending_stops.0 > 0 {
                stats.record_internal_stops(pending_stops.0, pending_stops.1);
                pending_stops.0 = 0;
            }
            if res.as_u8() < 20 {
                stats.canonical_20_count += 1;
            }
            if matches!(upper, b'X' | b'B' | b'Z' | b'J') {
                let pos1 = u16::try_from(residues.len() + 1).unwrap_or(u16::MAX);
                stats.record_ambiguous(upper, pos1);
            }
            residues.push(res);
        } else {
            stats.invalid_chars += 1;
        }
    }
}

fn parse_single_audit_chain_record(
    raw_record_idx: usize,
    chain_id_1based: u32,
    record: &RawAuditChainRecord,
    issues: &mut Vec<AuditIssueDto>,
) -> Option<Vec<Residue>> {
    let hdr = record.header.as_str();
    let raw_seq = record.raw_seq.as_str();
    if let Some(rejection) = classify_invalid_sequence_input(raw_seq, Some(record.syntax)) {
        push_invalid_sequence_input_issue(raw_record_idx, raw_seq, rejection, issues);
        return None;
    }
    let mut residues = Vec::with_capacity(raw_seq.len());
    let mut stats = ParsedChainAnomalyStats::new();
    let mut pending_stops = (0usize, 1u16);
    let parsed_lines: Vec<ParsedNumberedLine<'_>> =
        raw_seq.lines().filter_map(classify_numbered_line).collect();
    let has_seq_lines = parsed_lines
        .iter()
        .any(|l| matches!(l, ParsedNumberedLine::Sequence { .. }));
    let strip_leads = validate_lead_indices(&parsed_lines);
    let strip_trails = validate_trail_indices(&parsed_lines);
    for line in &parsed_lines {
        match line {
            ParsedNumberedLine::Ruler { token_count } => {
                if has_seq_lines {
                    stats.formatting_line_number_tokens += *token_count;
                }
            }
            ParsedNumberedLine::Sequence {
                lead_idx,
                trail_idx,
                body_tokens,
                all_tokens,
                ..
            } => {
                let use_lead = strip_leads && lead_idx.is_some();
                let use_trail = strip_trails && trail_idx.is_some();
                if use_lead || use_trail {
                    let tokens_slice: &[&str] = if use_lead && use_trail {
                        stats.formatting_line_number_tokens += 2;
                        body_tokens.as_slice()
                    } else if use_lead {
                        stats.formatting_line_number_tokens += 1;
                        &all_tokens[1..]
                    } else {
                        stats.formatting_line_number_tokens += 1;
                        &all_tokens[..all_tokens.len() - 1]
                    };
                    for &tok in tokens_slice {
                        parse_token_chars_into_residues(
                            tok,
                            record.syntax,
                            &mut residues,
                            &mut stats,
                            &mut pending_stops,
                        );
                    }
                } else {
                    for &tok in all_tokens {
                        parse_token_chars_into_residues(
                            tok,
                            record.syntax,
                            &mut residues,
                            &mut stats,
                            &mut pending_stops,
                        );
                    }
                }
            }
        }
    }
    if residues.is_empty() {
        let empty_msg = match record.syntax {
            AuditInputSyntax::Fasta => format!(
                "FASTA record #{} ('{hdr}') contains zero canonical amino acid residues.",
                raw_record_idx + 1
            ),
            AuditInputSyntax::RawColonDelimited => format!(
                "Input segment #{} ('{hdr}') contains zero canonical amino acid residues.",
                raw_record_idx + 1
            ),
        };
        issues.push(
            AuditIssueDto::for_complex(
                AuditIssueSeverity::Error,
                ConstructDiagnosticCategory::InputValidation,
                AuditDiagnosticCode::EmptySequence,
                empty_msg,
            )
            .with_remediation("Provide at least one valid amino acid residue."),
        );
        return None;
    }
    append_parsed_chain_anomaly_diagnostics(chain_id_1based, hdr, &residues, &stats, issues);
    Some(residues)
}

pub(super) fn finalize_empty_audit_report(
    policy: crate::dto::AuditPolicyContext,
    issues: Vec<AuditIssueDto>,
) -> ConstructAuditReportDto {
    let mut rep = ConstructAuditReportDto {
        vault: None,
        status: ConstructPreFlightStatus::Error,
        error_count: 0,
        warning_count: 0,
        info_count: 0,
        skipped_count: 0,
        pass_count: 0,
        intent: policy.intent,
        host: policy.host,
        novelty_status: ConstructNoveltyStatus::None,
        paired_species_count: 0,
        operon_pair_count: 0,
        compartment_conflict: false,
        compartment_summary: String::new(),
        cofactors: Vec::new(),
        shared_pdb_assemblies: Vec::new(),
        issues,
        checks: AuditChecksSummaryDto::default(),
        post_crop: None,
        chains: Vec::new(),
        batch_leaderboard: None,
        dms_window: None,
        dna: None,
    };
    recompute_normalized_report_counts_and_sort(&mut rep);
    rep
}

#[inline]
const fn status_severity_rank(status: ConstructPreFlightStatus) -> u8 {
    match status {
        ConstructPreFlightStatus::Pass => 0,
        ConstructPreFlightStatus::Warning => 1,
        ConstructPreFlightStatus::Error => 2,
    }
}

#[inline]
const fn max_preflight_status(
    a: ConstructPreFlightStatus,
    b: ConstructPreFlightStatus,
) -> ConstructPreFlightStatus {
    if status_severity_rank(a) >= status_severity_rank(b) {
        a
    } else {
        b
    }
}

fn chain_own_raw_status(issues: &[AuditIssueDto], chain_id: u32) -> ConstructPreFlightStatus {
    let mut c_err = 0usize;
    let mut c_warn = 0usize;
    for d in issues {
        if d.affects_chain(chain_id) {
            match d.severity {
                AuditIssueSeverity::Error => c_err += 1,
                AuditIssueSeverity::Warning => c_warn += 1,
                AuditIssueSeverity::Info => {}
            }
        }
    }
    ConstructPreFlightStatus::from_counts(c_err, c_warn)
}

fn chain_inherited_raw_status(
    issues: &[AuditIssueDto],
    chain_id: u32,
    rep_id: u32,
) -> ConstructPreFlightStatus {
    let mut superseded_mask = 0u16;
    for d in issues {
        if d.chain_id == Some(chain_id)
            && d.category != ConstructDiagnosticCategory::InputValidation
        {
            superseded_mask |= 1u16 << (d.category as u8);
        }
    }
    let mut rep_err = 0usize;
    let mut rep_warn = 0usize;
    for d in issues {
        if d.chain_id == Some(rep_id)
            && d.category != ConstructDiagnosticCategory::InputValidation
            && (superseded_mask & (1u16 << (d.category as u8))) == 0
        {
            match d.severity {
                AuditIssueSeverity::Error => rep_err += 1,
                AuditIssueSeverity::Warning => rep_warn += 1,
                AuditIssueSeverity::Info => {}
            }
        }
    }
    ConstructPreFlightStatus::from_counts(rep_err, rep_warn)
}

fn sort_issues_slice(issues: &mut [AuditIssueDto]) {
    issues.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then_with(|| a.chain_id.cmp(&b.chain_id))
            .then_with(|| (a.category as u8).cmp(&(b.category as u8)))
            .then_with(|| a.code.cmp(&b.code))
            .then_with(|| a.span.cmp(&b.span))
    });
}

/// Partitions internal raw diagnostics into fact-normalized `(issues, checks)` while preserving
/// per-chain pass attribution and deterministic ordering (`INV-AUDIT-CHECKS-ISSUES-2`).
pub(crate) fn partition_raw_diagnostics(
    raw: Vec<ConstructDiagnosticItemDto>,
) -> (Vec<AuditIssueDto>, AuditChecksSummaryDto) {
    let mut issues = Vec::new();
    let mut complex_passed: Vec<AuditDiagnosticCode> = Vec::new();
    let mut chain_passed_map: BTreeMap<u32, Vec<AuditDiagnosticCode>> = BTreeMap::new();
    let mut skipped: Vec<SkippedCheckDto> = Vec::new();

    for diag in raw {
        if let Some(sev) = AuditIssueSeverity::from_diagnostic_severity(diag.severity) {
            issues.push(AuditIssueDto {
                severity: sev,
                category: diag.category,
                chain_id: diag.chain_id,
                chain_ids: diag.chain_ids,
                span: diag.span,
                code: diag.code,
                message: diag.message,
                remediation: diag.remediation,
                action_kind: diag.action_kind,
                action_payload: diag.action_payload,
                posterior_probability: diag.posterior_probability,
                evidence_terms: diag.evidence_terms,
            });
        } else {
            match diag.severity {
                ConstructDiagnosticSeverity::Pass => match diag.chain_id {
                    Some(cid) => chain_passed_map.entry(cid).or_default().push(diag.code),
                    None => complex_passed.push(diag.code),
                },
                ConstructDiagnosticSeverity::Skipped => {
                    let msg = diag.message.trim();
                    let reason = match diag
                        .remediation
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        Some(rem) if !msg.contains(rem) => format!("{msg} {rem}"),
                        _ => msg.to_owned(),
                    };
                    skipped.push(SkippedCheckDto {
                        code: diag.code,
                        chain_id: diag.chain_id,
                        reason,
                    });
                }
                ConstructDiagnosticSeverity::Info
                | ConstructDiagnosticSeverity::Warning
                | ConstructDiagnosticSeverity::Error => {}
            }
        }
    }

    sort_issues_slice(&mut issues);
    complex_passed.sort_unstable();
    complex_passed.dedup();
    let chain_passed: Vec<ChainPassedChecksDto> = chain_passed_map
        .into_iter()
        .map(|(chain_id, mut codes)| {
            codes.sort_unstable();
            codes.dedup();
            ChainPassedChecksDto { chain_id, codes }
        })
        .filter(|entry| !entry.codes.is_empty())
        .collect();
    skipped.sort_by(|a, b| {
        a.chain_id
            .cmp(&b.chain_id)
            .then_with(|| a.code.cmp(&b.code))
            .then_with(|| a.reason.cmp(&b.reason))
    });

    (
        issues,
        AuditChecksSummaryDto {
            passed: complex_passed,
            chain_passed,
            skipped,
        },
    )
}

pub(crate) fn recompute_normalized_report_counts_and_sort(report: &mut ConstructAuditReportDto) {
    sort_issues_slice(&mut report.issues);
    report.checks.passed.sort_unstable();
    report.checks.passed.dedup();
    for entry in &mut report.checks.chain_passed {
        entry.codes.sort_unstable();
        entry.codes.dedup();
    }
    report.checks.chain_passed.retain(|e| !e.codes.is_empty());
    report.checks.chain_passed.sort_by_key(|e| e.chain_id);
    report.checks.skipped.sort_by(|a, b| {
        a.chain_id
            .cmp(&b.chain_id)
            .then_with(|| a.code.cmp(&b.code))
            .then_with(|| a.reason.cmp(&b.reason))
    });
    if let Some(ref mut pc) = report.post_crop {
        sort_issues_slice(&mut pc.issues);
        for entry in &mut pc.resolved_codes {
            entry.codes.sort_unstable();
            entry.codes.dedup();
        }
        pc.resolved_codes.retain(|e| !e.codes.is_empty());
        pc.resolved_codes.sort_by_key(|e| e.chain_id);
        pc.checks.passed.sort_unstable();
        pc.checks.passed.dedup();
        for entry in &mut pc.checks.chain_passed {
            entry.codes.sort_unstable();
            entry.codes.dedup();
        }
        pc.checks.chain_passed.retain(|e| !e.codes.is_empty());
        pc.checks.chain_passed.sort_by_key(|e| e.chain_id);
        pc.checks.skipped.sort_by(|a, b| {
            a.chain_id
                .cmp(&b.chain_id)
                .then_with(|| a.code.cmp(&b.code))
                .then_with(|| a.reason.cmp(&b.reason))
        });
        pc.evaluated_chain_ids.sort_unstable();
        pc.evaluated_chain_ids.dedup();
    }

    let mut error_count = 0usize;
    let mut warning_count = 0usize;
    let mut info_count = 0usize;
    for d in &report.issues {
        match d.severity {
            AuditIssueSeverity::Error => error_count += 1,
            AuditIssueSeverity::Warning => warning_count += 1,
            AuditIssueSeverity::Info => info_count += 1,
        }
    }
    report.error_count = error_count;
    report.warning_count = warning_count;
    report.info_count = info_count;
    report.pass_count = report.checks.pass_count();
    report.skipped_count = report.checks.skipped.len();

    for chain in &mut report.chains {
        let own_status = chain_own_raw_status(&report.issues, chain.chain_id);
        chain.status = match chain.identical_to_chain_id {
            Some(rep_id) => {
                let inherited = chain_inherited_raw_status(&report.issues, chain.chain_id, rep_id);
                max_preflight_status(inherited, own_status)
            }
            None => own_status,
        };
    }
    report.status = ConstructPreFlightStatus::from_counts(report.error_count, report.warning_count);
}

fn project_chain_for_detail(
    chain: &mut ChainViabilityDto,
    detail: AuditDetailLevel,
    effective_include_curves: bool,
    effective_host: pvault_core::biophysics::EffectiveExpressionHost,
) {
    if let Some(ref mut rescue) = chain.construct_rescue
        && rescue.normalize_and_is_wire_empty()
    {
        chain.construct_rescue = None;
    }

    if chain.identical_to_chain_id.is_some() {
        *chain = chain.to_homomer_stub();
        return;
    }

    if !effective_include_curves {
        if let Some(ref mut buf) = chain.buffer_audit {
            buf.strip_titration_curves();
        }
        if let Some(ref mut cbuf) = chain.cropped_buffer_audit {
            cbuf.strip_titration_curves();
        }
    }

    match detail {
        AuditDetailLevel::Full => {}
        AuditDetailLevel::Standard => {
            for v in &mut chain.recommended_variants {
                v.sequence = None;
                v.fasta_snippet = None;
            }
            for o in &mut chain.backup_orthologs {
                o.sequence = None;
            }
            if let Some(ref mut cp) = chain.cleavage_profile {
                cp.compact_stable_n_degron_for_host(effective_host);
            }
            if chain.boundary_cap_audit.as_ref().is_some_and(|cap| {
                !cap.cuts_structured_element
                    && !cap.hydrophobic_overhang
                    && cap.snapped_span.is_none()
            }) {
                chain.boundary_cap_audit = None;
            }
            if chain
                .soluble_core_crop
                .as_ref()
                .is_some_and(pvault_core::biophysics::SolubleCoreCropDto::is_wire_noop)
            {
                chain.soluble_core_crop = None;
            }
        }
        AuditDetailLevel::Summary => {
            chain.primary_template = chain
                .surface_audit
                .as_ref()
                .and_then(|s| s.template_accession.clone());
            chain.backup_orthologs.clear();
            chain.cleavage_profile = None;
            chain.buffer_audit = None;
            chain.cropped_buffer_audit = None;
            chain.boundary_cap_audit = None;
            chain.soluble_core_crop = None;
            chain.domains.clear();
            chain.template_mutations.clear();
            chain.putative_nglyc_positions.clear();
            chain.inter_domain_linkers.clear();
            chain.recommended_variants.clear();
            chain.violations.clear();
            chain.construct_fitness = None;
            chain.surface_audit = None;
            chain.construct_rescue = None;
            chain.epistasis_gating_mode = None;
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
    let effective_host = report.host.resolve_effective(report.intent);
    for chain in &mut report.chains {
        project_chain_for_detail(chain, detail, effective_include_curves, effective_host);
    }
    if detail == AuditDetailLevel::Summary
        && let Some(ref mut dna_report) = report.dna
    {
        crate::dna::compact_dna_report_for_summary(dna_report);
    }
}
