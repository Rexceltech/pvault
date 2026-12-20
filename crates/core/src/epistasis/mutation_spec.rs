//! Canonical Parent-Relative Mutation Shorthand Parser & Simultaneous Applicator
//! (`pvault_core::epistasis::mutation_spec`, `RM-168`, `INV-MUTATION-SPEC-SSOT-3`).
//!
//! Supports compact parent-relative variant specs (`1..=128`) across CLI, REST/OpenAPI 3.1.0,
//! Python SDK, and MCP:
//! - Point substitutions: `S100R` (including WT controls like `S100S`)
//! - Multi-mutants (`:`, `/`, or `+` delimited): `A42V:K89E`, `A42V/K89E`, `A42V+K89E`
//! - Deletions: `del54`, `del54-56`, `del54_56`, `S54del`, `S54_G56del`
//! - Insertions: `ins54G`, `ins54GSG`, `54_55insGSG`, `S54_G55insGSG`, `ins0M`, `0_1insM`
//! - Optional explicit label prefix (`=` sole label delimiter, `INV-AUDIT-ADT-TRUST-6`):
//!   `V01=S100R`, `V02=A42V:K89E`, `V03=del54-56`, `del1=E11A`
//!
//! All edits within a variant are validated against original 1-based WT coordinates, verified
//! strictly disjoint (including co-located insertions and deletion-flanking insertions), and
//! applied simultaneously in descending parent coordinate order for 100% permutation invariance.

use super::{MAX_CONSTRUCT_BATCH_SIZE, MAX_CONSTRUCT_SEQ_LEN, trim_bom_and_whitespace};
use crate::types::Residue;
use std::fmt;

/// Maximum byte length for an explicit or derived variant label (`INV-MUTATION-SPEC-SSOT-3`).
pub const MAX_MUTATION_LABEL_BYTES: usize = 64;

/// Single validated parent-relative mutation edit in original 1-based WT coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MutationEditOp {
    Substitution {
        pos_1based: u16,
        wt: Residue,
        alt: Residue,
    },
    Deletion {
        start_1based: u16,
        end_1based: u16,
        expected_start_wt: Option<Residue>,
        expected_end_wt: Option<Residue>,
    },
    Insertion {
        after_pos_1based: u16,
        expected_left_wt: Option<Residue>,
        expected_right_wt: Option<Residue>,
        inserted: Vec<Residue>,
    },
    Truncation {
        pos_1based: u16,
        expected_wt: Residue,
    },
}

impl MutationEditOp {
    fn canonical_token(&self) -> String {
        match self {
            Self::Substitution {
                pos_1based,
                wt,
                alt,
            } => format!(
                "{}{}{}",
                char::from(wt.to_ascii_upper()),
                pos_1based,
                char::from(alt.to_ascii_upper())
            ),
            Self::Deletion {
                start_1based,
                end_1based,
                expected_start_wt,
                expected_end_wt,
            } => match (expected_start_wt, expected_end_wt) {
                (Some(s_wt), Some(e_wt)) if start_1based != end_1based => format!(
                    "{}{start_1based}_{}{end_1based}del",
                    char::from(s_wt.to_ascii_upper()),
                    char::from(e_wt.to_ascii_upper())
                ),
                (Some(s_wt), _) if start_1based == end_1based => {
                    format!("{}{start_1based}del", char::from(s_wt.to_ascii_upper()))
                }
                _ if start_1based == end_1based => format!("del{start_1based}"),
                _ => format!("del{start_1based}-{end_1based}"),
            },
            Self::Insertion {
                after_pos_1based,
                expected_left_wt,
                expected_right_wt,
                inserted,
            } => {
                let ins_str: String = inserted
                    .iter()
                    .map(|r| char::from(r.to_ascii_upper()))
                    .collect();
                match (expected_left_wt, expected_right_wt) {
                    (Some(l_wt), Some(r_wt)) => format!(
                        "{}{after_pos_1based}_{}{}ins{ins_str}",
                        char::from(l_wt.to_ascii_upper()),
                        char::from(r_wt.to_ascii_upper()),
                        after_pos_1based.saturating_add(1)
                    ),
                    _ => format!("ins{after_pos_1based}{ins_str}"),
                }
            }
            Self::Truncation {
                pos_1based,
                expected_wt,
            } => format!("{}{pos_1based}*", char::from(expected_wt.to_ascii_upper())),
        }
    }

    const fn descending_anchor_key(&self) -> (u16, u8) {
        match self {
            Self::Insertion {
                after_pos_1based, ..
            } => (*after_pos_1based, 1),
            Self::Substitution { pos_1based, .. } => (*pos_1based, 0),
            Self::Deletion { end_1based, .. } => (*end_1based, 0),
            Self::Truncation { pos_1based, .. } => (*pos_1based, 2),
        }
    }
}

/// Parsed parent-relative variant specification containing a sanitized display label and edits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedMutationSpec {
    pub label: String,
    pub edits: Vec<MutationEditOp>,
}

/// Fail-closed validation error for parent-relative mutation specs (`INV-MUTATION-SPEC-SSOT-3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MutationSpecError {
    EmptyBatch,
    BatchTooLarge {
        len: usize,
        max: usize,
    },
    EmptyEntry {
        idx: usize,
    },
    InvalidLabel {
        idx: usize,
        label: String,
    },
    MalformedToken {
        idx: usize,
        token: String,
    },
    NonCanonicalResidue {
        idx: usize,
        token: String,
        residue: char,
    },
    OutOfBounds {
        idx: usize,
        pos_1based: usize,
        parent_len: usize,
    },
    WtResidueMismatch {
        idx: usize,
        pos_1based: u16,
        expected: char,
        actual: char,
    },
    OverlappingEdits {
        idx: usize,
        pos_1based: u16,
    },
    EmptyResultSequence {
        idx: usize,
    },
    ResultTooLong {
        idx: usize,
        len: usize,
        max: usize,
    },
    InsertionSpanNonAdjacent {
        idx: usize,
        left: u16,
        right: u16,
    },
    DuplicateLabel {
        idx: usize,
        first_idx: usize,
        label: String,
    },
}

impl fmt::Display for MutationSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyBatch => {
                write!(f, "mutations must contain at least 1 variant spec (got 0)")
            }
            Self::BatchTooLarge { len, max } => {
                write!(
                    f,
                    "mutations must contain 1..={max} variant specs (got {len})"
                )
            }
            Self::EmptyEntry { idx } => write!(f, "mutations[{idx}] must not be empty"),
            Self::InvalidLabel { idx, label } => write!(
                f,
                "mutations[{idx}] has invalid label '{label}' (use 'label=edits' with 1..={MAX_MUTATION_LABEL_BYTES} ASCII chars in [A-Za-z0-9_.-] and no whitespace, control characters, '=', '>', or '\\')"
            ),
            Self::MalformedToken { idx, token } => write!(
                f,
                "mutations[{idx}] contains malformed edit token '{token}' (expected e.g. 'S100R', 'del54-56', 'S54del', 'ins54G', '54_55insGSG', or labeled 'V01=S100R')"
            ),
            Self::NonCanonicalResidue {
                idx,
                token,
                residue,
            } => write!(
                f,
                "mutations[{idx}] token '{token}' contains non-canonical amino acid '{residue}' (only the 20 standard amino acids ACDEFGHIKLMNPQRSTVWY are permitted in edits)"
            ),
            Self::OutOfBounds {
                idx,
                pos_1based,
                parent_len,
            } => write!(
                f,
                "mutations[{idx}] position {pos_1based} is out of bounds for parent length {parent_len}"
            ),
            Self::WtResidueMismatch {
                idx,
                pos_1based,
                expected,
                actual,
            } => write!(
                f,
                "mutations[{idx}] wild-type residue mismatch at position {pos_1based}: spec expects '{expected}' but parent has '{actual}'"
            ),
            Self::OverlappingEdits { idx, pos_1based } => write!(
                f,
                "mutations[{idx}] contains overlapping, duplicate, or deletion-flanking edits near position {pos_1based}"
            ),
            Self::EmptyResultSequence { idx } => {
                write!(f, "mutations[{idx}] deletes the entire parent sequence")
            }
            Self::ResultTooLong { idx, len, max } => write!(
                f,
                "mutations[{idx}] materialized length {len} exceeds maximum allowed ({max} aa)"
            ),
            Self::InsertionSpanNonAdjacent { idx, left, right } => write!(
                f,
                "mutations[{idx}] insertion coordinates {left}_{right} must be adjacent (expected {left}_{})",
                left.saturating_add(1)
            ),
            Self::DuplicateLabel {
                idx,
                first_idx,
                label,
            } => write!(
                f,
                "mutations[{idx}] duplicates variant label '{label}' already used at mutations[{first_idx}]; assign distinct labels (e.g. 'V1=...' and 'V2=...')"
            ),
        }
    }
}

impl std::error::Error for MutationSpecError {}

/// Validates an explicit variant label prefix (`[A-Za-z0-9_.-]{1,64}`).
fn is_valid_explicit_label(raw: &str) -> bool {
    !raw.is_empty()
        && raw.len() <= MAX_MUTATION_LABEL_BYTES
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn parse_canonical_residue(b: u8, idx: usize, token: &str) -> Result<Residue, MutationSpecError> {
    if !b.is_ascii_alphabetic() {
        return Err(MutationSpecError::MalformedToken {
            idx,
            token: token.to_owned(),
        });
    }
    let upper = b.to_ascii_uppercase();
    match Residue::from_ascii(upper) {
        Some(res) if res.is_canonical() => Ok(res),
        _ => Err(MutationSpecError::NonCanonicalResidue {
            idx,
            token: token.to_owned(),
            residue: char::from(upper),
        }),
    }
}

fn parse_pos_u16(s: &str, idx: usize, token: &str) -> Result<u16, MutationSpecError> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(MutationSpecError::MalformedToken {
            idx,
            token: token.to_owned(),
        });
    }
    s.parse::<u16>()
        .map_err(|_| MutationSpecError::MalformedToken {
            idx,
            token: token.to_owned(),
        })
}

fn parse_insertion_residues(
    raw_ins: &str,
    idx: usize,
    token: &str,
) -> Result<Vec<Residue>, MutationSpecError> {
    if raw_ins.is_empty() {
        return Err(MutationSpecError::MalformedToken {
            idx,
            token: token.to_owned(),
        });
    }
    let mut out = Vec::with_capacity(raw_ins.len());
    for b in raw_ins.bytes() {
        out.push(parse_canonical_residue(b, idx, token)?);
    }
    Ok(out)
}

fn parse_wt_and_pos(
    seg: &str,
    idx: usize,
    token: &str,
) -> Result<(Option<Residue>, u16), MutationSpecError> {
    let b = seg.as_bytes();
    if b.is_empty() {
        return Err(MutationSpecError::MalformedToken {
            idx,
            token: token.to_owned(),
        });
    }
    if b[0].is_ascii_alphabetic() {
        let wt = parse_canonical_residue(b[0], idx, token)?;
        let pos = parse_pos_u16(&seg[1..], idx, token)?;
        Ok((Some(wt), pos))
    } else {
        let pos = parse_pos_u16(seg, idx, token)?;
        Ok((None, pos))
    }
}

fn parse_deletion_atom(
    token: &str,
    lower: &str,
    idx: usize,
) -> Result<MutationEditOp, MutationSpecError> {
    // Form 1: `del54`, `del54-56`, `del54_56`
    if let Some(rest) = lower.strip_prefix("del") {
        let (start_s, end_s) = rest
            .split_once('-')
            .or_else(|| rest.split_once('_'))
            .unwrap_or((rest, rest));
        let start = parse_pos_u16(start_s, idx, token)?;
        let end = parse_pos_u16(end_s, idx, token)?;
        if start == 0 || end < start {
            return Err(MutationSpecError::MalformedToken {
                idx,
                token: token.to_owned(),
            });
        }
        return Ok(MutationEditOp::Deletion {
            start_1based: start,
            end_1based: end,
            expected_start_wt: None,
            expected_end_wt: None,
        });
    }

    // Form 2: `S54del`, `S54_G56del`, `S54-G56del`
    let stem = &token[..token.len() - 3];
    if let Some((left_s, right_s)) = stem.split_once('_').or_else(|| stem.split_once('-')) {
        let (left_wt, start) = parse_wt_and_pos(left_s, idx, token)?;
        let (right_wt, end) = parse_wt_and_pos(right_s, idx, token)?;
        if start == 0 || end < start {
            return Err(MutationSpecError::MalformedToken {
                idx,
                token: token.to_owned(),
            });
        }
        return Ok(MutationEditOp::Deletion {
            start_1based: start,
            end_1based: end,
            expected_start_wt: left_wt,
            expected_end_wt: right_wt,
        });
    }
    let (wt, pos) = parse_wt_and_pos(stem, idx, token)?;
    if pos == 0 {
        return Err(MutationSpecError::MalformedToken {
            idx,
            token: token.to_owned(),
        });
    }
    Ok(MutationEditOp::Deletion {
        start_1based: pos,
        end_1based: pos,
        expected_start_wt: wt,
        expected_end_wt: wt,
    })
}

fn parse_insertion_atom(
    token: &str,
    lower: &str,
    idx: usize,
) -> Result<MutationEditOp, MutationSpecError> {
    // Form 1: `ins54G`, `ins54GSG`, `ins54_GG`, `ins0M`
    if lower.starts_with("ins") {
        let rest = &token[3..];
        let digit_end = rest
            .bytes()
            .position(|b| !b.is_ascii_digit())
            .ok_or_else(|| MutationSpecError::MalformedToken {
                idx,
                token: token.to_owned(),
            })?;
        let after_pos = parse_pos_u16(&rest[..digit_end], idx, token)?;
        let ins_tail = rest[digit_end..]
            .strip_prefix('_')
            .unwrap_or(&rest[digit_end..]);
        let inserted = parse_insertion_residues(ins_tail, idx, token)?;
        return Ok(MutationEditOp::Insertion {
            after_pos_1based: after_pos,
            expected_left_wt: None,
            expected_right_wt: None,
            inserted,
        });
    }

    // Form 2: `54_55insGSG`, `0_1insM`, `S54_G55insGSG`
    let ins_idx = lower
        .find("ins")
        .ok_or_else(|| MutationSpecError::MalformedToken {
            idx,
            token: token.to_owned(),
        })?;
    let coord_part = &token[..ins_idx];
    let ins_part = &token[ins_idx + 3..];
    let (left_s, right_s) =
        coord_part
            .split_once('_')
            .ok_or_else(|| MutationSpecError::MalformedToken {
                idx,
                token: token.to_owned(),
            })?;
    let (left_wt, left_pos) = parse_wt_and_pos(left_s, idx, token)?;
    let (right_wt, right_pos) = parse_wt_and_pos(right_s, idx, token)?;
    if left_pos.checked_add(1) != Some(right_pos) {
        return Err(MutationSpecError::InsertionSpanNonAdjacent {
            idx,
            left: left_pos,
            right: right_pos,
        });
    }
    if left_pos == 0 && left_wt.is_some() {
        return Err(MutationSpecError::MalformedToken {
            idx,
            token: token.to_owned(),
        });
    }
    let inserted = parse_insertion_residues(ins_part, idx, token)?;
    Ok(MutationEditOp::Insertion {
        after_pos_1based: left_pos,
        expected_left_wt: left_wt,
        expected_right_wt: right_wt,
        inserted,
    })
}

fn parse_single_edit_atom(token: &str, idx: usize) -> Result<MutationEditOp, MutationSpecError> {
    let trimmed = token.trim();
    if trimmed.len() < 3 || !trimmed.is_ascii() {
        return Err(MutationSpecError::MalformedToken {
            idx,
            token: trimmed.to_owned(),
        });
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("del") {
        return parse_deletion_atom(trimmed, &lower, idx);
    }
    if lower.starts_with("ins") || lower.contains("ins") {
        return parse_insertion_atom(trimmed, &lower, idx);
    }
    if lower.ends_with("del") {
        return parse_deletion_atom(trimmed, &lower, idx);
    }
    let bytes = trimmed.as_bytes();
    let wt = parse_canonical_residue(bytes[0], idx, trimmed)?;
    let pos_1based = parse_pos_u16(&trimmed[1..trimmed.len() - 1], idx, trimmed)?;
    if pos_1based == 0 {
        return Err(MutationSpecError::MalformedToken {
            idx,
            token: trimmed.to_owned(),
        });
    }
    if bytes[bytes.len() - 1] == b'*' {
        return Ok(MutationEditOp::Truncation {
            pos_1based,
            expected_wt: wt,
        });
    }
    let alt = parse_canonical_residue(bytes[bytes.len() - 1], idx, trimmed)?;
    Ok(MutationEditOp::Substitution {
        pos_1based,
        wt,
        alt,
    })
}

fn build_bounded_unlabeled_display(edits: &[MutationEditOp]) -> String {
    let full = edits
        .iter()
        .map(MutationEditOp::canonical_token)
        .collect::<Vec<_>>()
        .join(":");
    if full.len() <= MAX_MUTATION_LABEL_BYTES {
        full
    } else {
        let mut truncated = full[..MAX_MUTATION_LABEL_BYTES - 3].to_owned();
        truncated.push_str("...");
        truncated
    }
}

/// Parses a single parent-relative mutation specification string (with optional `label=edits`
/// explicit prefix; `=` is the sole label delimiter and `:`, `/`, `+` separate multi-mutant edits,
/// `INV-AUDIT-ADT-TRUST-6`).
pub fn parse_mutation_spec(raw: &str, idx: usize) -> Result<ParsedMutationSpec, MutationSpecError> {
    let trimmed = trim_bom_and_whitespace(raw);
    if trimmed.is_empty() {
        return Err(MutationSpecError::EmptyEntry { idx });
    }

    let (explicit_label, edit_expr) = match trimmed.split_once('=') {
        Some((head, tail)) => {
            if !is_valid_explicit_label(head) {
                return Err(MutationSpecError::InvalidLabel {
                    idx,
                    label: head.chars().take(32).collect(),
                });
            }
            let tail_trimmed = tail.trim();
            if tail_trimmed.is_empty() {
                return Err(MutationSpecError::MalformedToken {
                    idx,
                    token: trimmed.to_owned(),
                });
            }
            if tail_trimmed.contains('=') {
                return Err(MutationSpecError::InvalidLabel {
                    idx,
                    label: trimmed.chars().take(32).collect(),
                });
            }
            (Some(head.to_owned()), tail_trimmed)
        }
        None => (None, trimmed),
    };

    let mut edits = Vec::new();
    for raw_tok in edit_expr.split([':', '/', '+']) {
        let tok = raw_tok.trim();
        if tok.is_empty() {
            return Err(MutationSpecError::MalformedToken {
                idx,
                token: edit_expr.to_owned(),
            });
        }
        edits.push(parse_single_edit_atom(tok, idx)?);
    }
    if edits.is_empty() {
        return Err(MutationSpecError::MalformedToken {
            idx,
            token: trimmed.to_owned(),
        });
    }

    let label = explicit_label.unwrap_or_else(|| build_bounded_unlabeled_display(&edits));
    Ok(ParsedMutationSpec { label, edits })
}

fn check_wt_residue(
    wt: &[Residue],
    pos_1based: u16,
    expected: Residue,
    idx: usize,
) -> Result<(), MutationSpecError> {
    let pos = usize::from(pos_1based);
    let actual = if pos == 0 {
        None
    } else {
        wt.get(pos - 1).copied()
    }
    .ok_or(MutationSpecError::OutOfBounds {
        idx,
        pos_1based: pos,
        parent_len: wt.len(),
    })?;
    if actual != expected {
        return Err(MutationSpecError::WtResidueMismatch {
            idx,
            pos_1based,
            expected: char::from(expected.to_ascii_upper()),
            actual: char::from(actual.to_ascii_upper()),
        });
    }
    Ok(())
}

fn validate_edit_against_wt(
    edit: &MutationEditOp,
    wt: &[Residue],
    idx: usize,
) -> Result<(), MutationSpecError> {
    let parent_len = wt.len();
    match edit {
        MutationEditOp::Substitution {
            pos_1based,
            wt: expected,
            ..
        } => check_wt_residue(wt, *pos_1based, *expected, idx),
        MutationEditOp::Deletion {
            start_1based,
            end_1based,
            expected_start_wt,
            expected_end_wt,
        } => {
            let start = usize::from(*start_1based);
            let end = usize::from(*end_1based);
            if start == 0 || end > parent_len || end < start {
                return Err(MutationSpecError::OutOfBounds {
                    idx,
                    pos_1based: end.max(start),
                    parent_len,
                });
            }
            if let Some(exp) = expected_start_wt {
                check_wt_residue(wt, *start_1based, *exp, idx)?;
            }
            if let Some(exp) = expected_end_wt {
                check_wt_residue(wt, *end_1based, *exp, idx)?;
            }
            Ok(())
        }
        MutationEditOp::Insertion {
            after_pos_1based,
            expected_left_wt,
            expected_right_wt,
            ..
        } => {
            let after = usize::from(*after_pos_1based);
            if after > parent_len {
                return Err(MutationSpecError::OutOfBounds {
                    idx,
                    pos_1based: after,
                    parent_len,
                });
            }
            if let Some(exp_l) = expected_left_wt {
                check_wt_residue(wt, *after_pos_1based, *exp_l, idx)?;
            }
            if let Some(exp_r) = expected_right_wt {
                check_wt_residue(wt, after_pos_1based.saturating_add(1), *exp_r, idx)?;
            }
            Ok(())
        }
        MutationEditOp::Truncation {
            pos_1based,
            expected_wt,
        } => check_wt_residue(wt, *pos_1based, *expected_wt, idx),
    }
}

fn truncation_conflicts_with(trunc_pos: u16, other: &MutationEditOp) -> Option<u16> {
    match other {
        MutationEditOp::Truncation { pos_1based, .. } => Some(trunc_pos.min(*pos_1based)),
        MutationEditOp::Substitution { pos_1based, .. } => {
            (*pos_1based >= trunc_pos).then_some(*pos_1based)
        }
        MutationEditOp::Deletion { end_1based, .. } => {
            (*end_1based >= trunc_pos).then_some(trunc_pos.max(*end_1based))
        }
        MutationEditOp::Insertion {
            after_pos_1based, ..
        } => (*after_pos_1based >= trunc_pos.saturating_sub(1)).then_some(*after_pos_1based),
    }
}

fn edits_conflict(lhs: &MutationEditOp, rhs: &MutationEditOp) -> Option<u16> {
    if let MutationEditOp::Truncation { pos_1based, .. } = lhs {
        return truncation_conflicts_with(*pos_1based, rhs);
    }
    if let MutationEditOp::Truncation { pos_1based, .. } = rhs {
        return truncation_conflicts_with(*pos_1based, lhs);
    }
    match (lhs, rhs) {
        (
            MutationEditOp::Substitution { pos_1based: p1, .. },
            MutationEditOp::Substitution { pos_1based: p2, .. },
        ) => (p1 == p2).then_some(*p1),
        (
            MutationEditOp::Deletion {
                start_1based: s1,
                end_1based: e1,
                ..
            },
            MutationEditOp::Deletion {
                start_1based: s2,
                end_1based: e2,
                ..
            },
        ) => (s1 <= e2 && s2 <= e1).then_some((*s1).max(*s2)),
        (
            MutationEditOp::Substitution {
                pos_1based: sub_pos,
                ..
            },
            MutationEditOp::Deletion {
                start_1based: del_start,
                end_1based: del_end,
                ..
            },
        )
        | (
            MutationEditOp::Deletion {
                start_1based: del_start,
                end_1based: del_end,
                ..
            },
            MutationEditOp::Substitution {
                pos_1based: sub_pos,
                ..
            },
        ) => (del_start <= sub_pos && sub_pos <= del_end).then_some(*sub_pos),
        (
            MutationEditOp::Insertion {
                after_pos_1based: a1,
                ..
            },
            MutationEditOp::Insertion {
                after_pos_1based: a2,
                ..
            },
        ) => (a1 == a2).then_some(*a1),
        (
            MutationEditOp::Insertion {
                after_pos_1based: after,
                ..
            },
            MutationEditOp::Deletion {
                start_1based: del_start,
                end_1based: del_end,
                ..
            },
        )
        | (
            MutationEditOp::Deletion {
                start_1based: del_start,
                end_1based: del_end,
                ..
            },
            MutationEditOp::Insertion {
                after_pos_1based: after,
                ..
            },
        ) => (*after >= del_start.saturating_sub(1) && *after <= *del_end).then_some(*after),
        // Adjacent substitution and insertion (e.g. `S54R:ins54G` or `S55R:ins54G`) are strictly
        // disjoint and order-independent.
        (MutationEditOp::Substitution { .. }, MutationEditOp::Insertion { .. })
        | (MutationEditOp::Insertion { .. }, MutationEditOp::Substitution { .. })
        | (MutationEditOp::Truncation { .. }, _)
        | (_, MutationEditOp::Truncation { .. }) => None,
    }
}

/// Validates a slice of [`MutationEditOp`] against `wt` (bounds, WT residue matches, pairwise
/// non-overlap, and resulting length in `1..=max_len`) with **zero sequence cloning**
/// (`O(|edits|^2)` time, `0 B` heap allocation), returning the exact resulting sequence length.
pub fn validate_mutation_edits_against_wt(
    edits: &[MutationEditOp],
    wt: &[Residue],
    idx: usize,
    max_len: usize,
) -> Result<usize, MutationSpecError> {
    for edit in edits {
        validate_edit_against_wt(edit, wt, idx)?;
    }
    for i in 0..edits.len() {
        for j in (i + 1)..edits.len() {
            if let Some(conflict_pos) = edits_conflict(&edits[i], &edits[j]) {
                return Err(MutationSpecError::OverlappingEdits {
                    idx,
                    pos_1based: conflict_pos,
                });
            }
        }
    }
    let mut base_len = wt.len();
    let mut deleted_total = 0usize;
    let mut inserted_total = 0usize;
    for edit in edits {
        match edit {
            MutationEditOp::Substitution { .. } => {}
            MutationEditOp::Deletion {
                start_1based,
                end_1based,
                ..
            } => {
                deleted_total = deleted_total
                    .saturating_add(usize::from(*end_1based) - usize::from(*start_1based) + 1);
            }
            MutationEditOp::Insertion { inserted, .. } => {
                inserted_total = inserted_total.saturating_add(inserted.len());
            }
            MutationEditOp::Truncation { pos_1based, .. } => {
                base_len = usize::from(*pos_1based) - 1;
            }
        }
    }
    let out_len = base_len
        .saturating_sub(deleted_total)
        .saturating_add(inserted_total);
    if out_len == 0 {
        return Err(MutationSpecError::EmptyResultSequence { idx });
    }
    if out_len > max_len {
        return Err(MutationSpecError::ResultTooLong {
            idx,
            len: out_len,
            max: max_len,
        });
    }
    Ok(out_len)
}

/// Validates and applies a slice of [`MutationEditOp`] simultaneously against `wt` in descending
/// parent-coordinate order (`INV-MUTATION-SPEC-SSOT-3`), enforcing `MAX_CONSTRUCT_SEQ_LEN`.
pub fn apply_mutation_edits(
    edits: &[MutationEditOp],
    wt: &[Residue],
    idx: usize,
) -> Result<Vec<Residue>, MutationSpecError> {
    apply_mutation_edits_with_max_len(edits, wt, idx, MAX_CONSTRUCT_SEQ_LEN)
}

/// Validates and applies a slice of [`MutationEditOp`] simultaneously against `wt` in descending
/// parent-coordinate order with an explicit caller-supplied result length ceiling `max_len`
/// (enabling giant-chain `L > 2048` batch variant scoring without artificial `MAX_CONSTRUCT_SEQ_LEN` caps).
pub fn apply_mutation_edits_with_max_len(
    edits: &[MutationEditOp],
    wt: &[Residue],
    idx: usize,
    max_len: usize,
) -> Result<Vec<Residue>, MutationSpecError> {
    let _expected_len = validate_mutation_edits_against_wt(edits, wt, idx, max_len)?;

    let mut ordered: Vec<&MutationEditOp> = edits.iter().collect();
    ordered.sort_by_key(|edit| std::cmp::Reverse(edit.descending_anchor_key()));

    let mut out = wt.to_vec();
    for edit in ordered {
        match edit {
            MutationEditOp::Substitution {
                pos_1based, alt, ..
            } => {
                let slot = usize::from(*pos_1based) - 1;
                out[slot] = *alt;
            }
            MutationEditOp::Deletion {
                start_1based,
                end_1based,
                ..
            } => {
                let s = usize::from(*start_1based) - 1;
                let e = usize::from(*end_1based);
                out.drain(s..e);
            }
            MutationEditOp::Insertion {
                after_pos_1based,
                inserted,
                ..
            } => {
                let at = usize::from(*after_pos_1based);
                out.splice(at..at, inserted.iter().copied());
            }
            MutationEditOp::Truncation { pos_1based, .. } => {
                let cut = usize::from(*pos_1based) - 1;
                out.truncate(cut);
            }
        }
    }

    Ok(out)
}

/// Exact deterministic `cand <-> parent` coordinate correspondence derived directly from validated
/// disjoint [`MutationEditOp`]s in $O(L_{\text{wt}} + |\text{edits}|)$ without Gotoh re-alignment
/// (`Bug 1.6`, `INV-MUTATION-SPEC-SSOT-3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExplicitParentEditAlignment {
    /// Length of the expressed wild-type parent template (`wt_template`) against which edits were
    /// materialized.
    pub parent_len: u16,
    /// Length of the materialized candidate residue sequence.
    pub cand_len: u16,
    /// Strictly ascending 0-based `(q_raw, p_raw)` correspondence for every surviving non-deleted
    /// parent residue in expressed parent coordinates.
    pub cand_to_parent_pairs: Vec<(u16, u16)>,
}

/// Candidate cargo window `[cand_start0..cand_end0)` produced by rebasing an
/// [`ExplicitParentEditAlignment`] onto a parent cargo sub-window.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RebasedExplicitCandWindow {
    pub cand_start0: usize,
    pub cand_end0: usize,
}

impl ExplicitParentEditAlignment {
    /// Builds an exact deterministic [`Self`] from validated, pairwise-disjoint `edits` applied to
    /// a parent sequence of length `parent_len` producing a candidate of length `cand_len`.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Construct lengths are bounded by MAX_CONSTRUCT_SEQ_LEN (16384) < u16::MAX"
    )]
    #[must_use]
    pub fn from_validated_edits(
        parent_len: usize,
        cand_len: usize,
        edits: &[MutationEditOp],
    ) -> Self {
        let mut del_spans: Vec<(usize, usize)> = Vec::new();
        let mut ins_after: Vec<(usize, usize)> = Vec::new();
        for edit in edits {
            match edit {
                MutationEditOp::Substitution { .. } => {}
                MutationEditOp::Deletion {
                    start_1based,
                    end_1based,
                    ..
                } => {
                    del_spans.push((usize::from(*start_1based) - 1, usize::from(*end_1based)));
                }
                MutationEditOp::Insertion {
                    after_pos_1based,
                    inserted,
                    ..
                } => {
                    ins_after.push((usize::from(*after_pos_1based), inserted.len()));
                }
                MutationEditOp::Truncation { pos_1based, .. } => {
                    del_spans.push((usize::from(*pos_1based) - 1, parent_len));
                }
            }
        }
        del_spans.sort_unstable_by_key(|&(s, _)| s);
        ins_after.sort_unstable_by_key(|&(pos, _)| pos);

        let mut cand_to_parent_pairs = Vec::with_capacity(parent_len.min(cand_len));
        let mut del_cursor = 0usize;
        let mut ins_cursor = 0usize;
        let mut q = 0usize;

        while ins_cursor < ins_after.len() && ins_after[ins_cursor].0 == 0 {
            q = q.saturating_add(ins_after[ins_cursor].1);
            ins_cursor += 1;
        }
        for p in 0..parent_len {
            while del_cursor < del_spans.len() && del_spans[del_cursor].1 <= p {
                del_cursor += 1;
            }
            let is_deleted = del_cursor < del_spans.len()
                && p >= del_spans[del_cursor].0
                && p < del_spans[del_cursor].1;
            if !is_deleted {
                if q < cand_len {
                    cand_to_parent_pairs.push((q as u16, p as u16));
                }
                q = q.saturating_add(1);
            }
            let p1 = p + 1;
            while ins_cursor < ins_after.len() && ins_after[ins_cursor].0 == p1 {
                q = q.saturating_add(ins_after[ins_cursor].1);
                ins_cursor += 1;
            }
        }
        Self {
            parent_len: parent_len as u16,
            cand_len: cand_len as u16,
            cand_to_parent_pairs,
        }
    }

    /// Returns `true` iff `self` matches the expressed parent length and candidate raw length.
    #[inline]
    #[must_use]
    pub const fn matches_lengths(&self, expressed_parent_len: usize, cand_raw_len: usize) -> bool {
        self.parent_len as usize == expressed_parent_len && self.cand_len as usize == cand_raw_len
    }

    /// Projects raw `(q_raw, p_raw)` pairs for surviving parent positions inside
    /// `parent_start0..parent_end0` into `out_pairs` as `(q_local, p_local)` relative to the
    /// returned [`RebasedExplicitCandWindow`] and `parent_start0`.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Rebased offsets <= MAX_CONSTRUCT_SEQ_LEN (16384) < u16::MAX"
    )]
    pub fn rebase_for_parent_window(
        &self,
        parent_window: core::ops::Range<usize>,
        out_pairs: &mut Vec<(u16, u16)>,
    ) -> Option<RebasedExplicitCandWindow> {
        out_pairs.clear();
        let parent_start0 = parent_window.start;
        let parent_end0 = parent_window.end;
        let mut first_q: Option<usize> = None;
        let mut last_q = 0usize;
        for &(q_u16, p_u16) in &self.cand_to_parent_pairs {
            let p = usize::from(p_u16);
            if p < parent_start0 {
                continue;
            }
            if p >= parent_end0 {
                break;
            }
            let q = usize::from(q_u16);
            let q0 = *first_q.get_or_insert(q);
            last_q = q;
            out_pairs.push(((q - q0) as u16, (p - parent_start0) as u16));
        }
        let cand_start0 = first_q?;
        Some(RebasedExplicitCandWindow {
            cand_start0,
            cand_end0: last_q.saturating_add(1),
        })
    }
}

/// Materialized batch of FASTA records paired 1:1 with exact deterministic
/// [`ExplicitParentEditAlignment`] coordinate maps (`Bug 1.6`, `INV-MUTATION-SPEC-SSOT-3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaterializedMutationBatch {
    pub records: Vec<String>,
    pub alignments: Vec<ExplicitParentEditAlignment>,
}

/// Materializes `1..=128` parent-relative mutation specs against `wt` into labeled FASTA records
/// paired 1:1 with exact [`ExplicitParentEditAlignment`] provenance so downstream evaluators
/// bypass Gotoh DP re-alignment (`Bug 1.6`, `INV-MUTATION-SPEC-SSOT-3`).
pub fn materialize_mutation_specs_with_edits(
    specs: &[String],
    wt: &[Residue],
) -> Result<MaterializedMutationBatch, MutationSpecError> {
    if specs.is_empty() {
        return Err(MutationSpecError::EmptyBatch);
    }
    if specs.len() > MAX_CONSTRUCT_BATCH_SIZE {
        return Err(MutationSpecError::BatchTooLarge {
            len: specs.len(),
            max: MAX_CONSTRUCT_BATCH_SIZE,
        });
    }

    let mut records = Vec::with_capacity(specs.len());
    let mut alignments = Vec::with_capacity(specs.len());
    let mut seen_labels: std::collections::HashMap<String, usize> =
        std::collections::HashMap::with_capacity(specs.len());
    for (idx, raw) in specs.iter().enumerate() {
        let parsed = parse_mutation_spec(raw, idx)?;
        if let Some(&first_idx) = seen_labels.get(&parsed.label) {
            return Err(MutationSpecError::DuplicateLabel {
                idx,
                first_idx,
                label: parsed.label,
            });
        }
        seen_labels.insert(parsed.label.clone(), idx);
        let mutated = apply_mutation_edits(&parsed.edits, wt, idx)?;
        let alignment = ExplicitParentEditAlignment::from_validated_edits(
            wt.len(),
            mutated.len(),
            &parsed.edits,
        );
        let mut record = String::with_capacity(parsed.label.len() + mutated.len() + 2);
        record.push('>');
        record.push_str(&parsed.label);
        record.push('\n');
        for r in mutated {
            record.push(char::from(r.to_ascii_upper()));
        }
        records.push(record);
        alignments.push(alignment);
    }
    Ok(MaterializedMutationBatch {
        records,
        alignments,
    })
}

/// Materializes `1..=128` parent-relative mutation specs against `wt` into labeled FASTA records
/// (`">{label}\n{materialized_aa}"`) ready for `PreparedBatchEvaluator` (`INV-MUTATION-SPEC-SSOT-3`).
pub fn materialize_mutation_specs(
    specs: &[String],
    wt: &[Residue],
) -> Result<Vec<String>, MutationSpecError> {
    materialize_mutation_specs_with_edits(specs, wt).map(|batch| batch.records)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_helpers::parse_seq as to_res;

    #[test]
    fn mutation_spec_supports_subs_dels_ins_multimutants_and_labels() {
        // 1-based: 1=M 2=A 3=C 4=D 5=E 6=F 7=G 8=H 9=I 10=K
        let wt = to_res("MACDEFGHIK");
        let specs = vec![
            "V01=A2V".to_owned(),
            "V02=A2V:K10R".to_owned(),
            "A2V/D4N+K10R".to_owned(),
            "V03=del4-6".to_owned(),
            "D4del".to_owned(),
            "D4_F6del".to_owned(),
            "V04=ins5GS".to_owned(),
            "5_6insGS".to_owned(),
            "E5_F6insGS".to_owned(),
            "ins0M".to_owned(),
            "ins0M_alias=0_1insM".to_owned(),
            "WT_ctrl=A2A".to_owned(),
            // Edit-like label names are 100% unambiguous under `=` (`INV-AUDIT-ADT-TRUST-6`)
            "del1=A2V".to_owned(),
            "ins1=K10R".to_owned(),
            "S10A=A2V".to_owned(),
        ];
        let out = materialize_mutation_specs(&specs, &wt).expect("materialize valid specs");
        assert_eq!(out[0], ">V01\nMVCDEFGHIK");
        assert_eq!(out[1], ">V02\nMVCDEFGHIR");
        assert_eq!(out[2], ">A2V:D4N:K10R\nMVCNEFGHIR");
        assert_eq!(out[3], ">V03\nMACGHIK");
        assert_eq!(out[4], ">D4del\nMACEFGHIK");
        assert_eq!(out[5], ">D4_F6del\nMACGHIK");
        assert_eq!(out[6], ">V04\nMACDEGSFGHIK");
        assert_eq!(out[7], ">ins5GS\nMACDEGSFGHIK");
        assert_eq!(out[8], ">E5_F6insGS\nMACDEGSFGHIK");
        assert_eq!(out[9], ">ins0M\nMMACDEFGHIK");
        assert_eq!(out[10], ">ins0M_alias\nMMACDEFGHIK");
        assert_eq!(out[11], ">WT_ctrl\nMACDEFGHIK");
        assert_eq!(out[12], ">del1\nMVCDEFGHIK");
        assert_eq!(out[13], ">ins1\nMACDEFGHIR");
        assert_eq!(out[14], ">S10A\nMVCDEFGHIK");
    }

    #[test]
    fn mutation_spec_is_permutation_invariant_across_disjoint_sub_del_ins() {
        let wt = to_res("MACDEFGHIKLMNPQRSTVW");
        let orders = [
            "A2V:del6-8:ins15GS:W20Y",
            "W20Y:ins15GS:del6-8:A2V",
            "del6-8:W20Y:A2V:ins15GS",
            "ins15GS:A2V:W20Y:del6-8",
            "A2V/del6-8:ins15GS+W20Y",
        ];
        let baseline = {
            let p = parse_mutation_spec(orders[0], 0).expect("parse baseline");
            apply_mutation_edits(&p.edits, &wt, 0).expect("apply baseline")
        };
        for spec in orders {
            let p = parse_mutation_spec(spec, 0).expect("parse order");
            let applied = apply_mutation_edits(&p.edits, &wt, 0).expect("apply order");
            assert_eq!(applied, baseline, "order '{spec}' must match baseline");
        }
        // Adjacent substitution + insertion (`A2V:ins2GG`) must also be permutation-invariant.
        let p_ab = parse_mutation_spec("A2V:ins2GG", 0).expect("parse ab");
        let p_ba = parse_mutation_spec("ins2GG:A2V", 0).expect("parse ba");
        assert_eq!(
            apply_mutation_edits(&p_ab.edits, &wt, 0).expect("ab"),
            apply_mutation_edits(&p_ba.edits, &wt, 0).expect("ba")
        );
    }

    #[test]
    fn mutation_spec_fails_closed_on_injection_malformed_leading_edits_and_conflicts() {
        let wt = to_res("MACDEFGHIK");
        // FASTA injection / invalid labels / leading `=` / multiple `=` / legacy `:` label
        assert!(matches!(
            parse_mutation_spec("V1\nMKVL=A2V", 0),
            Err(MutationSpecError::InvalidLabel { .. })
        ));
        assert!(matches!(
            parse_mutation_spec("V1>evil=A2V", 0),
            Err(MutationSpecError::InvalidLabel { .. })
        ));
        assert!(matches!(
            parse_mutation_spec("V1\\nMKVL=A2V", 0),
            Err(MutationSpecError::InvalidLabel { .. })
        ));
        assert!(matches!(
            parse_mutation_spec("=A2V", 0),
            Err(MutationSpecError::InvalidLabel { .. })
        ));
        assert!(matches!(
            parse_mutation_spec("V1=V2=A2V", 0),
            Err(MutationSpecError::InvalidLabel { .. })
        ));
        assert!(matches!(
            parse_mutation_spec("V1=", 0),
            Err(MutationSpecError::MalformedToken { .. })
        ));
        assert!(matches!(
            parse_mutation_spec(":A2V", 0),
            Err(MutationSpecError::MalformedToken { .. })
        ));
        // Legacy `V01:A2V` colon label is rejected under `INV-AUDIT-ADT-TRUST-6` (`=` is sole label delimiter)
        assert!(matches!(
            parse_mutation_spec("V01:A2V", 0),
            Err(MutationSpecError::MalformedToken { .. })
        ));
        // Malformed/invalid leading edits MUST NOT be swallowed as labels
        assert!(matches!(
            parse_mutation_spec("A2X:K10R", 0),
            Err(MutationSpecError::NonCanonicalResidue { residue: 'X', .. })
        ));
        assert!(matches!(
            parse_mutation_spec("del6-4:K10R", 0),
            Err(MutationSpecError::MalformedToken { .. })
        ));
        assert!(matches!(
            parse_mutation_spec("4_7insG:K10R", 0),
            Err(MutationSpecError::InsertionSpanNonAdjacent {
                left: 4,
                right: 7,
                ..
            })
        ));
        assert!(matches!(
            parse_mutation_spec("A0V:K10R", 0),
            Err(MutationSpecError::MalformedToken { .. })
        ));
        // Mixed delimiter leading multi-mutant must parse all 3 edits (not drop first 2 as label)
        let mixed = parse_mutation_spec("A2V/D4N:K10R", 0).expect("mixed delimiters");
        assert_eq!(mixed.edits.len(), 3);
        assert_eq!(mixed.label, "A2V:D4N:K10R");

        // WT mismatch & OOB
        assert!(matches!(
            materialize_mutation_specs(&["S2V".to_owned()], &wt),
            Err(MutationSpecError::WtResidueMismatch {
                pos_1based: 2,
                expected: 'S',
                actual: 'A',
                ..
            })
        ));
        assert!(matches!(
            materialize_mutation_specs(&["A99V".to_owned()], &wt),
            Err(MutationSpecError::OutOfBounds { pos_1based: 99, .. })
        ));

        // Co-located insertions, deletion-flanking insertions, and overlapping sub/del
        for bad in [
            "A2V:A2I",
            "del3-5:D4N",
            "del3-5:del5-7",
            "ins5G:ins5A",
            "del4-6:ins3G",
            "del4-6:ins4G",
            "del4-6:ins6G",
        ] {
            let err = materialize_mutation_specs(&[bad.to_owned()], &wt)
                .expect_err(&format!("expected OverlappingEdits for '{bad}'"));
            assert!(
                matches!(err, MutationSpecError::OverlappingEdits { .. }),
                "expected OverlappingEdits for '{bad}', got {err:?}"
            );
        }

        // Empty batch, > 128 batch, full deletion
        assert!(matches!(
            materialize_mutation_specs(&[], &wt),
            Err(MutationSpecError::EmptyBatch)
        ));
        let too_many = vec!["A2V".to_owned(); MAX_CONSTRUCT_BATCH_SIZE + 1];
        assert!(matches!(
            materialize_mutation_specs(&too_many, &wt),
            Err(MutationSpecError::BatchTooLarge { .. })
        ));
        assert!(matches!(
            materialize_mutation_specs(&["del1-10".to_owned()], &wt),
            Err(MutationSpecError::EmptyResultSequence { .. })
        ));
    }

    #[test]
    fn mutation_spec_preserves_untouched_wt_noncanonical_and_bounds_long_unlabeled_label() {
        // Untouched `X` at position 5 passes through unchanged while canonical edits succeed.
        let wt = vec![
            Residue::M,
            Residue::A,
            Residue::C,
            Residue::D,
            Residue::X,
            Residue::F,
            Residue::G,
            Residue::H,
            Residue::I,
            Residue::K,
            Residue::L,
            Residue::M,
            Residue::N,
            Residue::P,
            Residue::Q,
            Residue::R,
            Residue::S,
            Residue::T,
            Residue::V,
            Residue::W,
        ];
        let out = materialize_mutation_specs(&["V01=A2V".to_owned()], &wt)
            .expect("untouched WT X passes through");
        assert_eq!(out[0], ">V01\nMVCDXFGHI KLMNPQRSTVW".replace(' ', ""));

        // Long unlabeled combinatorial variant (> 64 B) succeeds with bounded label <= 64 B.
        let long_spec = "M1V:A2V:C3V:D4V:F6V:G7V:H8V:I9V:K10V:L11V:M12V:N13V:P14V:Q15V:R16V:S17V";
        let parsed = parse_mutation_spec(long_spec, 0).expect("long unlabeled combinatorial");
        assert_eq!(parsed.edits.len(), 16);
        assert!(parsed.label.len() <= MAX_MUTATION_LABEL_BYTES);
        assert!(parsed.label.ends_with("..."));
    }

    #[test]
    fn mutation_spec_supports_del_suffixed_insertions_and_digit_led_del_permutation_invariance() {
        let wt = to_res("MACDEFGHIK");
        // Insertions ending in canonical amino-acid motifs `DEL` / `KDEL` / `INSDEL` must not be
        // misrouted to deletion parsing (e.g. canonical ER-retention tag KDEL).
        let del_suffix_specs = vec![
            "ins5KDEL".to_owned(),
            "V01=ins5KDEL".to_owned(),
            "V02=5_6insKDEL".to_owned(),
            "E5_F6insKDEL".to_owned(),
            "ins5DEL".to_owned(),
            "ins5INSDEL".to_owned(),
            "ins10HDEL".to_owned(),
        ];
        let out = materialize_mutation_specs(&del_suffix_specs, &wt)
            .expect("DEL-suffixed insertions must parse and apply cleanly");
        assert_eq!(out[0], ">ins5KDEL\nMACDEKDELFGHIK");
        assert_eq!(out[1], ">V01\nMACDEKDELFGHIK");
        assert_eq!(out[2], ">V02\nMACDEKDELFGHIK");
        assert_eq!(out[3], ">E5_F6insKDEL\nMACDEKDELFGHIK");
        assert_eq!(out[4], ">ins5DEL\nMACDEDELFGHIK");
        assert_eq!(out[5], ">ins5INSDEL\nMACDEINSDELFGHIK");
        assert_eq!(out[6], ">ins10HDEL\nMACDEFGHIKHDEL");

        // Digit-led deletions must remain permutation-invariant with substitutions and never be
        // silently swallowed as variant labels.
        let p_ab = parse_mutation_spec("4_6del:K10R", 0).expect("4_6del:K10R");
        let p_ba = parse_mutation_spec("K10R:4_6del", 0).expect("K10R:4_6del");
        assert_eq!(p_ab.edits.len(), 2);
        assert_eq!(p_ba.edits.len(), 2);
        assert_eq!(
            apply_mutation_edits(&p_ab.edits, &wt, 0).expect("ab"),
            apply_mutation_edits(&p_ba.edits, &wt, 0).expect("ba")
        );
        assert_eq!(
            apply_mutation_edits(&p_ab.edits, &wt, 0).expect("ab"),
            to_res("MACGHIR")
        );

        let s_ab = parse_mutation_spec("5del:K10R", 0).expect("5del:K10R");
        let s_ba = parse_mutation_spec("K10R:5del", 0).expect("K10R:5del");
        assert_eq!(s_ab.edits.len(), 2);
        assert_eq!(
            apply_mutation_edits(&s_ab.edits, &wt, 0).expect("s_ab"),
            apply_mutation_edits(&s_ba.edits, &wt, 0).expect("s_ba")
        );

        // Malformed leading digit-led deletions must fail closed instead of becoming labels.
        assert!(matches!(
            parse_mutation_spec("6_4del:K10R", 0),
            Err(MutationSpecError::MalformedToken { .. })
        ));
        assert!(matches!(
            parse_mutation_spec("0del:K10R", 0),
            Err(MutationSpecError::MalformedToken { .. })
        ));
    }

    #[test]
    fn mutation_spec_rejects_duplicate_explicit_and_implicit_labels() {
        let wt = to_res("MACDEFGHIK");
        let dup_explicit = vec!["v1=A2V".to_owned(), "v1=K10R".to_owned()];
        assert!(matches!(
            materialize_mutation_specs(&dup_explicit, &wt),
            Err(MutationSpecError::DuplicateLabel {
                idx: 1,
                first_idx: 0,
                ref label,
            }) if label == "v1"
        ));
        let dup_implicit = vec!["ins0M".to_owned(), "0_1insM".to_owned()];
        assert!(matches!(
            materialize_mutation_specs(&dup_implicit, &wt),
            Err(MutationSpecError::DuplicateLabel {
                idx: 1,
                first_idx: 0,
                ref label,
            }) if label == "ins0M"
        ));
    }

    #[test]
    fn mutation_spec_supports_underscore_insertion_and_nonsense_truncation() {
        let wt = to_res("MACDEFGHIK");
        let ins_u = parse_mutation_spec("ins5_GG", 0).expect("ins5_GG");
        assert_eq!(
            apply_mutation_edits(&ins_u.edits, &wt, 0).expect("apply ins5_GG"),
            to_res("MACDEGGFGHIK")
        );

        let trunc = parse_mutation_spec("G7*", 0).expect("G7*");
        assert_eq!(trunc.label, "G7*");
        assert_eq!(
            apply_mutation_edits(&trunc.edits, &wt, 0).expect("apply G7*"),
            to_res("MACDEF")
        );
        let up_sub_trunc = parse_mutation_spec("A2V:G7*", 0).expect("A2V:G7*");
        assert_eq!(
            apply_mutation_edits(&up_sub_trunc.edits, &wt, 0).expect("apply A2V:G7*"),
            to_res("MVCDEF")
        );

        // Truncation at pos 1 deletes entire sequence -> EmptyResultSequence.
        let m1 = parse_mutation_spec("M1*", 0).expect("M1*");
        assert!(matches!(
            apply_mutation_edits(&m1.edits, &wt, 0),
            Err(MutationSpecError::EmptyResultSequence { idx: 0 })
        ));

        // Conflicts with downstream sub, overlapping/downstream del, flanking/downstream ins, or second truncation.
        for bad in ["G7*:H8R", "G7*:G7A", "G7*:del6-8", "G7*:ins6A", "G7*:H8*"] {
            let parsed = parse_mutation_spec(bad, 0).expect("parse conflict case");
            assert!(
                matches!(
                    apply_mutation_edits(&parsed.edits, &wt, 0),
                    Err(MutationSpecError::OverlappingEdits { .. })
                ),
                "expected OverlappingEdits for '{bad}'"
            );
        }

        // Giant-chain max_len override allows applying edits beyond MAX_CONSTRUCT_SEQ_LEN.
        let giant_wt = vec![Residue::A; MAX_CONSTRUCT_SEQ_LEN + 64];
        let parsed = parse_mutation_spec("A5V", 0).expect("A5V");
        assert!(matches!(
            apply_mutation_edits(&parsed.edits, &giant_wt, 0),
            Err(MutationSpecError::ResultTooLong { .. })
        ));
        let applied =
            apply_mutation_edits_with_max_len(&parsed.edits, &giant_wt, 0, usize::from(u16::MAX))
                .expect("giant chain edit");
        assert_eq!(applied.len(), giant_wt.len());
        assert_eq!(applied[4], Residue::V);
    }
}
