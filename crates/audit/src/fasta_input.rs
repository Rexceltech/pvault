//! Tolerant Multi-Chain FASTA & Raw-Sequence Parser (`pvault_query::service::audit::fasta_input`).

use super::chain_eval::ShortCircuitReason;
use super::diagnostics::input_and_suite::{
    InputValidationFinding, materialize_input_validation_issues,
};
use super::dto::{
    AuditChecksSummaryDto, AuditDetailLevel, AuditIssueDto, AuditIssueSeverity, ChainViabilityDto,
    ConstructAuditReportDto, ConstructNoveltyStatus,
};
use pvault_core::biophysics::{ConstructDiagnosticCategory, ConstructPreFlightStatus};
use pvault_core::types::Residue;
use pvault_query::colabfold::{ParsedFastaChain, sanitize_glued_sv_suffix};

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

/// Closed per-chain Stage-0 ingress outcome (`INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChainIngressClass {
    ValidProtein,
    ShortCircuited(ShortCircuitReason),
}

/// Parsed multi-chain FASTA / raw amino-acid result alongside non-fatal input validation issues,
/// typed Stage-0 findings, per-chain ingress classifications, and optional pre-residue DNA
/// translation records.
#[derive(Clone, Debug)]
pub struct TolerantParsedChains {
    pub chains: Vec<ParsedFastaChain>,
    pub issues: Vec<AuditIssueDto>,
    pub dna_translations: Vec<ChainDnaTranslationRecord>,
    pub(crate) findings: Vec<InputValidationFinding>,
    pub(crate) chain_ingress: Vec<ChainIngressClass>,
}

impl TolerantParsedChains {
    fn from_parts(
        chains: Vec<ParsedFastaChain>,
        findings: Vec<InputValidationFinding>,
        dna_translations: Vec<ChainDnaTranslationRecord>,
    ) -> Self {
        let mut chain_ingress = vec![ChainIngressClass::ValidProtein; chains.len()];
        for finding in &findings {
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
        let issues = materialize_input_validation_issues(&findings);
        Self {
            chains,
            issues,
            dna_translations,
            findings,
            chain_ingress,
        }
    }

    /// Replaces empty/invalid parsed state with a single auto-seeded chain (parent/batch/bitmap
    /// seeding), clearing prior Stage-0 findings and keeping `chain_ingress` synchronized.
    pub(crate) fn replace_with_seeded_chain(&mut self, chain: ParsedFastaChain) {
        self.issues.clear();
        self.findings.clear();
        self.chains.push(chain);
        self.chain_ingress.push(ChainIngressClass::ValidProtein);
    }

    /// Replaces empty/invalid parsed state with one or more auto-seeded WT chains from `parent`
    /// (`INV-T1-B8`), clearing prior Stage-0 findings and keeping `chain_ingress` synchronized.
    pub(crate) fn replace_with_seeded_chains(&mut self, chains: Vec<ParsedFastaChain>) {
        self.issues.clear();
        self.findings.clear();
        self.chain_ingress.resize(
            self.chains.len() + chains.len(),
            ChainIngressClass::ValidProtein,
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
    pub(crate) const fn from_dna_mode(mode: pvault_core::dna::DnaInputMode) -> Self {
        match mode {
            pvault_core::dna::DnaInputMode::Off => Self::Protein,
            pvault_core::dna::DnaInputMode::LongestOrf | pvault_core::dna::DnaInputMode::Frame1 => {
                Self::Nucleotide
            }
        }
    }
}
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
fn is_ensembl_id_token(tok: &str) -> bool {
    let base = match tok.split_once('.') {
        Some((lhs, ver)) => {
            if ver.is_empty() || !ver.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
            lhs
        }
        None => tok,
    };
    let b = base.as_bytes();
    if !(15..=21).contains(&b.len()) || !b[..3].eq_ignore_ascii_case(b"ENS") {
        return false;
    }
    let digits_start = b.len() - 11;
    let kind_byte = b[digits_start - 1].to_ascii_uppercase();
    matches!(kind_byte, b'G' | b'T' | b'P')
        && b[3..digits_start - 1].iter().all(u8::is_ascii_alphabetic)
        && b[digits_start..].iter().all(u8::is_ascii_digit)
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

/// Returns `true` iff a raw non-FASTA input string looks like a database accession token
/// (e.g., `"P42212"`, `"1BZ1_A"`, `"UniRef100_..."`, `"PF00069"`, `"sp|P00918|CAH2_HUMAN"`)
/// rather than a protein/nucleotide sequence (`INV-AUDIT-STAGE-SSOT-1`).
#[must_use]
pub fn is_accession_like_sequence_token(raw: &str) -> bool {
    let trimmed = pvault_core::epistasis::trim_bom_and_whitespace(raw);
    if trimmed.is_empty() || trimmed.starts_with('>') || trimmed.contains('\n') {
        return false;
    }
    is_pasted_accession_input(trimmed)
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
        || is_ensembl_id_token(bare)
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
    if has_any_lead && !validate_lead_indices(&lines) {
        return false;
    }
    if has_any_trail && !validate_trail_indices(&lines) {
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
    if is_pasted_accession_input(trimmed) {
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
            vec![InputValidationFinding::EmptyAuditInput],
            Vec::new(),
        );
    }

    let alphabet = RawInputAlphabet::from_dna_mode(dna_mode);
    let raw_records = extract_raw_audit_records(trimmed, alphabet);
    let raw_chain_count = raw_records.len();
    let mut chains: Vec<ParsedFastaChain> = Vec::new();
    let mut findings: Vec<InputValidationFinding> = Vec::new();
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
            &mut findings,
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
                parse_single_audit_chain_record(idx, next_chain_id, &record, &mut findings)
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

    append_post_parse_multimer_and_short_peptide_findings(
        &chains,
        &dna_translations,
        &mut findings,
    );
    append_truncation_findings(raw_chain_count, residue_budget_truncated, &mut findings);

    TolerantParsedChains::from_parts(chains, findings, dna_translations)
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

fn push_dna_fail_closed_finding(
    raw_record_idx: usize,
    hdr: &str,
    dna_mode: pvault_core::dna::DnaInputMode,
    reason: impl Into<String>,
    remediation: &'static str,
    findings: &mut Vec<InputValidationFinding>,
) {
    findings.push(InputValidationFinding::ExplicitDnaRejected {
        raw_record_idx,
        header: hdr.to_owned(),
        dna_mode,
        reason: reason.into(),
        remediation,
    });
}

fn validate_and_clean_explicit_dna(
    raw_record_idx: usize,
    record: &RawAuditChainRecord,
    dna_mode: pvault_core::dna::DnaInputMode,
    remaining_dna_bp: usize,
    findings: &mut Vec<InputValidationFinding>,
) -> Option<Vec<u8>> {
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
        return None;
    }
    if remaining_dna_bp < 3 {
        push_dna_fail_closed_finding(
            raw_record_idx,
            record.header.as_str(),
            dna_mode,
            "construct DNA base-pair intake budget (262,144 bp) was exhausted before this chain.",
            "Split multi-chain plasmid/CDS submissions into smaller batches within the 262,144 bp ceiling.",
            findings,
        );
        return None;
    }

    let bp_cap = MAX_DNA_INPUT_BP_PER_CHAIN.min(remaining_dna_bp);
    let (cleaned, had_non_iupac, saw_canonical) =
        pvault_core::dna::clean_nucleotide_bases(&record.raw_seq, bp_cap);
    if had_non_iupac {
        push_dna_fail_closed_finding(
            raw_record_idx,
            record.header.as_str(),
            dna_mode,
            "input contains non-IUPAC nucleotide characters (e.g. protein amino-acid letters E/F/I/L/P/Q); refusing implicit protein fallback.",
            "Set translate_dna=false for protein amino-acid sequences, or supply a valid IUPAC DNA/RNA coding sequence (A/C/G/T/U).",
            findings,
        );
        return None;
    }
    if cleaned.len() < 3 || !saw_canonical {
        push_dna_fail_closed_finding(
            raw_record_idx,
            record.header.as_str(),
            dna_mode,
            "input contains fewer than 3 canonical DNA/RNA bases (A/C/G/T/U).",
            "Supply at least one valid DNA/RNA coding triplet (>= 3 canonical A/C/G/T/U bases) or set translate_dna=false.",
            findings,
        );
        return None;
    }
    if cleaned.len() >= MIN_DNA_ENTROPY_GATE_BP {
        let entropy = dna_shannon_entropy_bits(&cleaned);
        if entropy <= 1.0 {
            push_dna_fail_closed_finding(
                raw_record_idx,
                record.header.as_str(),
                dna_mode,
                format!(
                    "low-entropy repetitive nucleotide sequence ({} bp, H = {entropy:.2} <= 1.00 bits) is non-coding and cannot be audited as a protein construct.",
                    cleaned.len()
                ),
                "Supply a real coding DNA sequence (CDS) with >= 3 distinct bases (H > 1.00 bits) or set translate_dna=false.",
                findings,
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
    findings: &mut Vec<InputValidationFinding>,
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
        findings,
    ) else {
        return DnaIntakeOutcome::RejectedFailClosed;
    };

    let translated = match dna_mode {
        DnaInputMode::Off => return DnaIntakeOutcome::ProteinModeOff,
        DnaInputMode::Frame1 => {
            let Some(orf) = translate_frame1(&cleaned, transl_table) else {
                push_dna_fail_closed_finding(
                    raw_record_idx,
                    record.header.as_str(),
                    dna_mode,
                    "Frame +1 translation produced zero sense amino-acid codons (all stop codons).",
                    "Verify the coding frame or supply a valid protein-coding DNA sequence.",
                    findings,
                );
                return DnaIntakeOutcome::RejectedFailClosed;
            };
            orf
        }
        DnaInputMode::LongestOrf => {
            let Some(orf) = translate_longest_orf(&cleaned, transl_table) else {
                push_dna_fail_closed_finding(
                    raw_record_idx,
                    record.header.as_str(),
                    dna_mode,
                    "no valid start-initiated open reading frame (ORF) was found across all 6 reading frames.",
                    "Supply a DNA sequence containing a valid start codon (ATG, or GTG/TTG under Bacterial11), or submit the pre-translated protein sequence for a headless CDS fragment.",
                    findings,
                );
                return DnaIntakeOutcome::RejectedFailClosed;
            };
            orf
        }
    };

    *remaining_dna_bp = remaining_dna_bp.saturating_sub(cleaned.len());
    append_translated_dna_anomaly_findings(
        chain_id_1based,
        record.header.as_str(),
        &translated,
        findings,
    );
    DnaIntakeOutcome::Translated(translated)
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

fn append_translated_dna_anomaly_findings(
    chain_id_1based: u32,
    hdr: &str,
    translated: &pvault_core::dna::TranslatedDnaOrf,
    findings: &mut Vec<InputValidationFinding>,
) {
    let stats = collect_translated_dna_anomaly_stats(translated);
    let residues_len = translated.residues.len();
    if let Some(trunc) = translated.premature_stop_truncation {
        findings.push(InputValidationFinding::DnaPrematureStopTruncation {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            residues_len,
            trunc,
            cds_start_bp1: translated.metadata.cds_bp_span.start_bp1,
            cds_end_bp1: translated.metadata.cds_bp_span.end_bp1,
            frame: translated.metadata.frame,
        });
    } else if stats.internal_stop_count > 0 {
        findings.push(InputValidationFinding::DnaInternalStopCodons {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            stop_count: stats.internal_stop_count,
            first_pos1: stats.first_internal_stop_pos1,
            positions_label: stats.internal_stop_positions_label(),
        });
    }
    let is_excessively_ambiguous = stats.ambiguous_count.saturating_mul(2) > residues_len
        || (residues_len >= MIN_CANONICAL_RESIDUES_WHEN_AMBIGUOUS
            && stats.ambiguous_count > 0
            && stats.canonical_20_count < MIN_CANONICAL_RESIDUES_WHEN_AMBIGUOUS);
    if is_excessively_ambiguous {
        findings.push(InputValidationFinding::DnaExcessiveAmbiguity {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            residues_len,
            ambiguous_count: stats.ambiguous_count,
            canonical_count: stats.canonical_20_count,
        });
    } else if stats.ambiguous_count > 0 {
        findings.push(InputValidationFinding::DnaPartialAmbiguity {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            ambiguous_count: stats.ambiguous_count,
            first_pos1: stats.first_ambiguous_pos1,
        });
    } else if (1..MIN_PROTEIN_AUDIT_PEPTIDE_LEN).contains(&residues_len) {
        findings.push(InputValidationFinding::DnaTooShortPeptide {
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
        findings.push(InputValidationFinding::ProteinTooShortPeptide {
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
    stats: &ParsedChainAnomalyStats,
    findings: &mut Vec<InputValidationFinding>,
) {
    append_parsed_chain_sequence_anomalies(chain_id_1based, hdr, residues, stats, findings);
    append_parsed_chain_formatting_anomalies(chain_id_1based, hdr, stats, findings);
}

fn append_parsed_chain_sequence_anomalies(
    chain_id_1based: u32,
    hdr: &str,
    residues: &[Residue],
    stats: &ParsedChainAnomalyStats,
    findings: &mut Vec<InputValidationFinding>,
) {
    let residues_len = residues.len();
    if stats.internal_stop_count > 0 {
        findings.push(InputValidationFinding::ProteinInternalStopCodons {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            stop_count: stats.internal_stop_count,
            first_pos1: stats.first_internal_stop_pos1,
            positions_label: stats.internal_stop_positions_label(),
        });
    }
    let is_excessively_ambiguous = stats.ambiguous_count.saturating_mul(2) > residues_len
        || (residues_len >= MIN_CANONICAL_RESIDUES_WHEN_AMBIGUOUS
            && stats.ambiguous_count > 0
            && stats.canonical_20_count < MIN_CANONICAL_RESIDUES_WHEN_AMBIGUOUS);
    if is_excessively_ambiguous {
        findings.push(InputValidationFinding::ProteinExcessiveAmbiguity {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            residues_len,
            ambiguous_count: stats.ambiguous_count,
            canonical_count: stats.canonical_20_count,
            letters_label: stats.ambiguous_letters_label(),
        });
    } else if stats.ambiguous_count > 0 {
        findings.push(InputValidationFinding::ProteinPartialAmbiguity {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            ambiguous_count: stats.ambiguous_count,
            first_pos1: stats.first_ambiguous_pos1,
            letters_label: stats.ambiguous_letters_label(),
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

fn append_parsed_chain_formatting_anomalies(
    chain_id_1based: u32,
    hdr: &str,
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
        findings.push(InputValidationFinding::NonIupacCharactersStripped {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            invalid_chars: stats.invalid_chars,
        });
    } else if stats.formatting_line_number_tokens > 0 {
        findings.push(InputValidationFinding::FormattingLineNumbersStripped {
            chain_id: chain_id_1based,
            header: hdr.to_owned(),
            token_count: stats.formatting_line_number_tokens,
        });
    }
}

pub(crate) fn invalid_sequence_input_reason_and_remediation(
    rejection: RawInputRejectionKind,
    alphabet: RawInputAlphabet,
) -> (&'static str, &'static str) {
    match (rejection, alphabet) {
        (RawInputRejectionKind::PastedAccession, RawInputAlphabet::Protein) => (
            "looks like a database accession identifier rather than an amino acid sequence",
            "Resolve database accessions to their amino acid sequence first (via accession lookup or UniProt/PDB fetch) and submit the FASTA or raw protein sequence, or supply the accession as `parent` alongside `mutations` or `scan_mutagenesis_span`.",
        ),
        (RawInputRejectionKind::PastedAccession, RawInputAlphabet::Nucleotide) => (
            "looks like a database accession identifier rather than a DNA/RNA nucleotide sequence",
            "Resolve database accessions to their DNA/RNA coding sequence (or set translate_dna=false and submit the protein amino acid sequence, or supply the accession as `parent` alongside `mutations` or `scan_mutagenesis_span`).",
        ),
        (RawInputRejectionKind::NonSequenceProse, RawInputAlphabet::Protein) => (
            "appears to be non-sequence prose or invalid markup rather than an amino acid sequence",
            "Submit one or more valid protein sequences in FASTA (>header\\nSEQUENCE) or raw amino acid format (resolve database accessions to their amino acid sequence first).",
        ),
        (RawInputRejectionKind::NonSequenceProse, RawInputAlphabet::Nucleotide) => (
            "appears to be non-sequence prose or invalid markup rather than a DNA/RNA nucleotide sequence",
            "Submit one or more valid IUPAC DNA/RNA nucleotide sequences in FASTA (>header\\nSEQUENCE) or raw A/C/G/T/U format when translate_dna=true (or set translate_dna=false for protein sequences).",
        ),
        (RawInputRejectionKind::ThreeLetterAminoAcidCode, RawInputAlphabet::Protein) => (
            "appears to use 3-letter IUPAC amino acid codes (e.g., Met-Ser-His-Gly) rather than 1-letter amino acid notation",
            "Convert 3-letter amino acid codes to canonical 1-letter IUPAC amino acid codes (e.g., Met-Ser-His-Gly -> MSHG) before submitting for construct audit.",
        ),
        (RawInputRejectionKind::ThreeLetterAminoAcidCode, RawInputAlphabet::Nucleotide) => (
            "appears to use 3-letter IUPAC amino acid codes (e.g., Met-Ser-His-Gly) rather than a DNA/RNA nucleotide sequence",
            "Submit a valid IUPAC DNA/RNA coding sequence (A/C/G/T/U) when translate_dna=true, or convert 3-letter amino acid codes to 1-letter IUPAC amino acids with translate_dna=false.",
        ),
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
    findings: &mut Vec<InputValidationFinding>,
) -> Option<Vec<Residue>> {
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
        findings.push(InputValidationFinding::EmptyRecord {
            raw_record_idx,
            header: hdr.to_owned(),
            syntax: record.syntax,
        });
        return None;
    }
    append_parsed_chain_anomaly_findings(chain_id_1based, hdr, &residues, &stats, findings);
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
        batch_leaderboard_meta: None,
        batch_leaderboard: None,
        dms_window: None,
        dna: None,
    };
    recompute_normalized_report_counts_and_sort(&mut rep);
    rep
}

/// Returns `true` for complex-level cross-chain incompatibility diagnostics (`chain_id == None`)
/// that must escalate `report.status` without poisoning individual clean chains' `chain.status`
/// (`INV-P2-3B-COMPLEX-COMPARTMENT-CHAIN-SCOPE-1`).
#[inline]
const fn is_complex_scoped_non_chain_status_issue(issue: &AuditIssueDto) -> bool {
    issue.chain_id.is_none()
        && matches!(
            issue.code,
            crate::diagnostics::AuditIssueCode::MultimerCompartmentConflict
        )
}

fn chain_own_issue_counts(issues: &[AuditIssueDto], chain_id: u32) -> (usize, usize) {
    let mut c_err = 0usize;
    let mut c_warn = 0usize;
    for d in issues {
        if d.affects_chain(chain_id) && !is_complex_scoped_non_chain_status_issue(d) {
            match d.severity {
                AuditIssueSeverity::Error => c_err += 1,
                AuditIssueSeverity::Warning => c_warn += 1,
                AuditIssueSeverity::Info => {}
            }
        }
    }
    (c_err, c_warn)
}

fn chain_inherited_issue_counts(
    issues: &[AuditIssueDto],
    chain_id: u32,
    rep_id: u32,
) -> (usize, usize) {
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
    (rep_err, rep_warn)
}

pub(crate) fn sort_issues_slice(issues: &mut [AuditIssueDto]) {
    issues.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then_with(|| a.chain_id.cmp(&b.chain_id))
            .then_with(|| (a.category as u8).cmp(&(b.category as u8)))
            .then_with(|| a.code.cmp(&b.code))
            .then_with(|| a.span.cmp(&b.span))
    });
}

/// Canonical `Summary`-invariant predicate determining whether a chain received real homology
/// conservation/fitness OR 3D structural verification coverage (`INV-TRUST-UNVERIFIED-5`).
///
/// A weak partial `UniRef30` hit where evolutionary conservation, fitness, AND 3D structure were
/// ALL skipped returns `false`, forcing `ConstructPreFlightStatus::Unverified` (never
/// `NoIssuesFound`) across `Full`, `Standard`, and `Summary` detail levels.
#[must_use]
pub(crate) fn report_chain_has_verification_coverage(
    report: &ConstructAuditReportDto,
    chain_id: u32,
) -> bool {
    use crate::diagnostics::{AuditPassCode, AuditSkippedCode};
    let Some(resolved) = report.resolve_chain(chain_id) else {
        return false;
    };
    let has_3d = resolved.surface_audit.is_some()
        || resolved.primary_template.is_some()
        || report
            .checks
            .chain_passed_has(resolved.chain_id, AuditPassCode::Surface3dAndCysPass);
    if has_3d {
        return true;
    }
    if resolved.matched_accession.is_none() {
        return false;
    }
    let conservation_ran = !report.checks.chain_skipped_has(
        resolved.chain_id,
        AuditSkippedCode::CladeConservationSkipped,
    );
    let fitness_ran = !report
        .checks
        .chain_skipped_has(resolved.chain_id, AuditSkippedCode::EpistasisFitnessSkipped);
    conservation_ran || fitness_ran
}

/// Returns `true` for 1D heuristic pass codes that must be suppressed on unverified chains so
/// unverified sequences (`MWCHYNFQPK × 14`) never inflate `pass_count` (`INV-TRUST-UNVERIFIED-5`).
#[inline]
const fn is_vacuous_unverified_pass(code: crate::diagnostics::AuditPassCode) -> bool {
    use crate::diagnostics::AuditPassCode;
    matches!(
        code,
        AuditPassCode::BufferSolubilityPh74Pass
            | AuditPassCode::CytosolicExpressionSolubilityPass
            | AuditPassCode::GlobularOrderAndHydropathyPass
            | AuditPassCode::TerminalBoundaryCapPass
            | AuditPassCode::Cysteine1dCountPass
    )
}

fn rollup_uniform_n_degron_skipped(report: &mut ConstructAuditReportDto) {
    use crate::diagnostics::AuditSkippedCode;
    if report
        .checks
        .skipped
        .iter()
        .any(|s| s.chain_id.is_none() && s.code == AuditSkippedCode::NDegronSkipped)
    {
        return;
    }
    let unique_valid_ids: Vec<u32> = report
        .chains
        .iter()
        .filter(|ch| {
            ch.identical_to_chain_id.is_none()
                && !report.issues.iter().any(|i| {
                    i.chain_id == Some(ch.chain_id)
                        && i.severity == AuditIssueSeverity::Error
                        && i.category == ConstructDiagnosticCategory::InputValidation
                })
        })
        .map(|ch| ch.chain_id)
        .collect();
    if unique_valid_ids.len() < 2 {
        return;
    }
    let mut uniform_reason: Option<String> = None;
    for &cid in &unique_valid_ids {
        let Some(entry) = report
            .checks
            .skipped
            .iter()
            .find(|s| s.chain_id == Some(cid) && s.code == AuditSkippedCode::NDegronSkipped)
        else {
            return;
        };
        match &uniform_reason {
            None => uniform_reason = Some(entry.reason.clone()),
            Some(prev) if prev == &entry.reason => {}
            Some(_) => return,
        }
    }
    let Some(reason) = uniform_reason else {
        return;
    };
    report.checks.skipped.retain(|s| {
        !(s.code == AuditSkippedCode::NDegronSkipped
            && s.chain_id
                .is_some_and(|cid| unique_valid_ids.contains(&cid)))
    });
    let body = if let Some(first) = reason.chars().next() {
        let mut s = String::with_capacity(reason.len());
        for lc in first.to_lowercase() {
            s.push(lc);
        }
        s.push_str(&reason[first.len_utf8()..]);
        s
    } else {
        reason
    };
    report.checks.skipped.push(crate::dto::SkippedCheckDto {
        chain_id: None,
        code: AuditSkippedCode::NDegronSkipped,
        reason: format!("All {} unique chains: {body}", unique_valid_ids.len()),
    });
}

fn strip_unverified_vacuous_passes(report: &mut ConstructAuditReportDto, verified_flags: &[bool]) {
    let unverified_chain_ids: Vec<u32> = report
        .chains
        .iter()
        .zip(verified_flags.iter().copied())
        .filter_map(|(ch, is_v)| (!is_v).then_some(ch.chain_id))
        .collect();
    if unverified_chain_ids.is_empty() {
        return;
    }
    for entry in &mut report.checks.chain_passed {
        if unverified_chain_ids.contains(&entry.chain_id) {
            entry.codes.retain(|&c| !is_vacuous_unverified_pass(c));
        }
    }
    if let Some(ref mut pc) = report.post_crop {
        for entry in &mut pc.checks.chain_passed {
            if unverified_chain_ids.contains(&entry.chain_id) {
                entry.codes.retain(|&c| !is_vacuous_unverified_pass(c));
            }
        }
    }
    report
        .checks
        .passed
        .retain(|&c| c != crate::diagnostics::AuditPassCode::PdbNovelTargetPass);
}

pub(crate) fn recompute_normalized_report_counts_and_sort(report: &mut ConstructAuditReportDto) {
    sort_issues_slice(&mut report.issues);
    rollup_uniform_n_degron_skipped(report);

    let verified_flags: Vec<bool> = report
        .chains
        .iter()
        .map(|ch| report_chain_has_verification_coverage(report, ch.chain_id))
        .collect();
    strip_unverified_vacuous_passes(report, &verified_flags);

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

    for (chain, is_verified) in report.chains.iter_mut().zip(verified_flags) {
        let (own_err, own_warn) = chain_own_issue_counts(&report.issues, chain.chain_id);
        let (rep_err, rep_warn) = chain.identical_to_chain_id.map_or((0, 0), |rep_id| {
            chain_inherited_issue_counts(&report.issues, chain.chain_id, rep_id)
        });
        chain.status = ConstructPreFlightStatus::from_counts_and_verification(
            own_err.saturating_add(rep_err),
            own_warn.saturating_add(rep_warn),
            is_verified,
        );
    }
    let all_chains_verified = !report.chains.is_empty()
        && report
            .chains
            .iter()
            .all(|c| c.status != ConstructPreFlightStatus::Unverified);
    report.status = ConstructPreFlightStatus::from_counts_and_verification(
        report.error_count,
        report.warning_count,
        all_chains_verified,
    );
}

fn project_chain_for_detail(
    chain: &mut ChainViabilityDto,
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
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

    if intent == pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic {
        chain.putative_nglyc_positions.clear();
    }
    if chain
        .boundary_cap_audit
        .as_ref()
        .is_some_and(pvault_core::biophysics::TerminalBoundaryCapAuditDto::is_noop)
    {
        chain.boundary_cap_audit = None;
    }
    if chain
        .soluble_core_crop
        .as_ref()
        .is_some_and(pvault_core::biophysics::SolubleCoreCropDto::is_wire_noop)
    {
        chain.soluble_core_crop = None;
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
            }
            if let Some(ref mut cp) = chain.cleavage_profile {
                cp.compact_stable_n_degron_for_host(effective_host);
            }
        }
        AuditDetailLevel::Summary => {
            chain.primary_template = chain
                .surface_audit
                .as_ref()
                .and_then(|s| s.template_accession.clone())
                .or_else(|| chain.primary_template.take());
            chain.cleavage_profile = None;
            chain.exact_mass = None;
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
    let intent = report.intent;
    for chain in &mut report.chains {
        project_chain_for_detail(
            chain,
            intent,
            detail,
            effective_include_curves,
            effective_host,
        );
    }
    if detail == AuditDetailLevel::Summary
        && let Some(ref mut dna_report) = report.dna
    {
        crate::dna::compact_dna_report_for_summary(dna_report);
    }
}
