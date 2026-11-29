//! Candidate Construct FASTA/Label Parsers, DMS Window Span Parsing, and Defect Formatting.

use super::evaluator::ProjectedMutatedSite;
use super::indel_hmm::{IndelDefectKind, ProjectedIndelDefect};
use super::{MAX_CONSTRUCT_BATCH_SIZE, MAX_CONSTRUCT_SEQ_LEN, MAX_DMS_WINDOW_COLS};
use crate::types::Residue;
use std::borrow::Cow;

/// Strips arbitrary leading/trailing UTF-8 BOM (`\u{feff}`, Unicode category `Cf`) and
/// whitespace without allocation (`SYN-1`, `INV-W1B-1`).
#[inline]
#[must_use]
pub fn trim_bom_and_whitespace(s: &str) -> &str {
    s.trim_matches(|c: char| c == '\u{feff}' || c.is_whitespace())
}

/// Normalizes literal escape sequences (`\r\n`, `\n`, `\r` -> `'\n'`; `\t` -> `'\t'`) before
/// trimming or splitting FASTA/raw construct inputs (`INV-AUDIT-INPUT-UNESCAPE-4`).
/// Returns `Cow::Borrowed` with zero allocation when no literal escape sequence is present.
#[inline]
#[must_use]
pub fn unescape_literal_whitespace(raw: &str) -> Cow<'_, str> {
    if raw.contains("\\n") || raw.contains("\\r") || raw.contains("\\t") {
        Cow::Owned(
            raw.replace("\\r\\n", "\n")
                .replace("\\n", "\n")
                .replace("\\r", "\n")
                .replace("\\t", "\t"),
        )
    } else {
        Cow::Borrowed(raw)
    }
}

/// Strips optional FASTA `">header\n"` lines or `"label:SEQUENCE"` prefixes and fills `out_residues`
/// with canonical [`Residue`] values, reusing `out_residues`'s heap capacity.
pub fn extract_construct_residues_clean_into(raw: &str, out_residues: &mut Vec<Residue>) {
    out_residues.clear();
    let normalized = unescape_literal_whitespace(raw);
    let trimmed = trim_bom_and_whitespace(&normalized);
    if trimmed.is_empty() {
        return;
    }
    let seq_body = if let Some(rest) = trimmed.strip_prefix('>') {
        rest.split_once('\n').map_or("", |(_, body)| body)
    } else if let Some((_, body)) = trimmed.split_once(':') {
        body
    } else {
        trimmed
    };
    out_residues.reserve(seq_body.len());
    for line in seq_body.lines() {
        let cleaned_line = trim_bom_and_whitespace(line);
        if cleaned_line.starts_with('>') {
            continue;
        }
        for b in cleaned_line.bytes() {
            if !b.is_ascii_whitespace()
                && b != b'-'
                && b != b'.'
                && let Some(res) = Residue::from_ascii(b)
            {
                out_residues.push(res);
            }
        }
    }
}

/// Strips optional FASTA `">header\n"` lines or `"label:SEQUENCE"` prefixes and extracts canonical
/// [`Residue`] values, ignoring whitespace and gap characters (`-`, `.`).
#[must_use]
pub fn extract_construct_residues_clean(raw: &str) -> Vec<Residue> {
    let mut out = Vec::new();
    extract_construct_residues_clean_into(raw, &mut out);
    out
}

/// Scratch-reusing sibling of [`parse_labeled_construct_sequence_tolerant`] (`INV-BATCH-EVAL-FASTPATH-2`).
pub fn parse_labeled_construct_sequence_tolerant_into(
    raw: &str,
    default_idx: usize,
    out_residues: &mut Vec<Residue>,
) -> anyhow::Result<String> {
    out_residues.clear();
    let normalized = unescape_literal_whitespace(raw);
    let trimmed = trim_bom_and_whitespace(&normalized);
    if trimmed.is_empty() {
        return Ok(format!("construct_{default_idx}"));
    }
    let label = if let Some(rest) = trimmed.strip_prefix('>') {
        let hdr = rest.split_once('\n').map_or(rest, |(h, _)| h);
        let lbl = trim_bom_and_whitespace(hdr)
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim();
        if lbl.is_empty() {
            format!("construct_{default_idx}")
        } else {
            lbl.to_string()
        }
    } else if let Some((prefix, _)) = trimmed.split_once(':') {
        let lbl = trim_bom_and_whitespace(prefix);
        if lbl.is_empty() {
            format!("construct_{default_idx}")
        } else {
            lbl.to_string()
        }
    } else {
        format!("construct_{default_idx}")
    };

    extract_construct_residues_clean_into(trimmed, out_residues);
    if out_residues.len() > MAX_CONSTRUCT_SEQ_LEN {
        anyhow::bail!(
            "Candidate construct '{label}' length {} exceeds maximum allowed ({MAX_CONSTRUCT_SEQ_LEN})",
            out_residues.len()
        );
    }
    Ok(label)
}

/// Tolerant sibling of [`parse_labeled_construct_sequence`] for batch evaluation (`P1-8`):
/// preserves empty or zero-residue entries as `Ok((label, Vec::new()))` so an empty record in a
/// multi-construct batch emits a ranked `EMPTY_SEQUENCE` outlier and diagnostic rather than
/// aborting the entire batch, while still enforcing `<= MAX_CONSTRUCT_SEQ_LEN`.
pub fn parse_labeled_construct_sequence_tolerant(
    raw: &str,
    default_idx: usize,
) -> anyhow::Result<(String, Vec<Residue>)> {
    let mut residues = Vec::new();
    let label = parse_labeled_construct_sequence_tolerant_into(raw, default_idx, &mut residues)?;
    Ok((label, residues))
}

/// Parses a single candidate construct string, supporting optional `"label:SEQUENCE"` or
/// inline FASTA `">label\nSEQUENCE"` headers, and validates length bounds (`1..=MAX_CONSTRUCT_SEQ_LEN`).
pub fn parse_labeled_construct_sequence(
    raw: &str,
    default_idx: usize,
) -> anyhow::Result<(String, Vec<Residue>)> {
    let normalized = unescape_literal_whitespace(raw);
    let trimmed = trim_bom_and_whitespace(&normalized);
    if trimmed.is_empty() {
        anyhow::bail!("Candidate construct sequence at index {default_idx} is empty");
    }

    let label = if let Some(rest) = trimmed.strip_prefix('>') {
        if let Some((hdr, _)) = rest.split_once('\n') {
            let lbl = trim_bom_and_whitespace(hdr)
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim();
            if lbl.is_empty() {
                format!("construct_{default_idx}")
            } else {
                lbl.to_string()
            }
        } else {
            anyhow::bail!(
                "FASTA header at construct index {default_idx} is missing sequence lines"
            );
        }
    } else if let Some((prefix, _)) = trimmed.split_once(':') {
        let lbl = trim_bom_and_whitespace(prefix);
        if lbl.is_empty() {
            format!("construct_{default_idx}")
        } else {
            lbl.to_string()
        }
    } else {
        format!("construct_{default_idx}")
    };

    let residues = extract_construct_residues_clean(trimmed);

    if residues.is_empty() {
        anyhow::bail!(
            "Candidate construct '{label}' (index {default_idx}) contains 0 valid amino-acid residues"
        );
    }
    if residues.len() > MAX_CONSTRUCT_SEQ_LEN {
        anyhow::bail!(
            "Candidate construct '{label}' length {} exceeds maximum allowed ({MAX_CONSTRUCT_SEQ_LEN})",
            residues.len()
        );
    }

    Ok((label, residues))
}

/// Parses a multi-record FASTA text stream into `"label:SEQUENCE"` strings bounded by [`MAX_CONSTRUCT_BATCH_SIZE`],
/// stripping leading UTF-8 BOMs (`SYN-1`) and preserving empty FASTA records as `"label:"` (`SYN-3`).
pub fn parse_batch_fasta_constructs(fasta_text: &str) -> anyhow::Result<Vec<String>> {
    let normalized = unescape_literal_whitespace(fasta_text);
    let mut out = Vec::new();
    let mut cur_label: Option<String> = None;
    let mut cur_seq = String::new();

    for raw_line in normalized.lines() {
        let line = trim_bom_and_whitespace(raw_line);
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(hdr) = line.strip_prefix('>') {
            if let Some(lbl) = cur_label.take() {
                out.push(format!("{lbl}:{cur_seq}"));
                cur_seq.clear();
            } else if !cur_seq.is_empty() {
                out.push(cur_seq.clone());
                cur_seq.clear();
            }
            let id = trim_bom_and_whitespace(hdr)
                .split_whitespace()
                .next()
                .unwrap_or("construct")
                .replace(':', "_");
            cur_label = Some(id);
        } else if cur_label.is_some() {
            if !cur_seq.is_empty() {
                cur_seq.push('\n');
            }
            cur_seq.push_str(line);
        } else {
            out.push(line.to_string());
        }
    }

    if let Some(lbl) = cur_label.take() {
        out.push(format!("{lbl}:{cur_seq}"));
    } else if !cur_seq.is_empty() {
        out.push(cur_seq);
    }

    if out.is_empty() {
        anyhow::bail!("Batch construct FASTA input contains no sequences");
    }
    if out.len() > MAX_CONSTRUCT_BATCH_SIZE {
        anyhow::bail!(
            "Batch construct FASTA contains {} sequences, exceeding maximum ({MAX_CONSTRUCT_BATCH_SIZE})",
            out.len()
        );
    }
    Ok(out)
}

/// Parses a `"START..END"` or `"START-END"` or `"START:END"` 1-indexed inclusive DMS column window specification.
pub fn parse_dms_window_spec(spec: &str) -> anyhow::Result<crate::types::ConstructSpan1> {
    let trimmed = spec.trim();
    let parts = trimmed
        .split_once("..")
        .or_else(|| trimmed.split_once('-'))
        .or_else(|| trimmed.split_once(':'));
    let Some((s_str, e_str)) = parts else {
        anyhow::bail!(
            "Invalid DMS window '{trimmed}': expected 1-indexed inclusive 'START..END' (e.g. '1..32')"
        );
    };
    let start: u16 = s_str
        .trim()
        .strip_prefix('=')
        .unwrap_or(s_str.trim())
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid DMS window start column in '{trimmed}'"))?;
    let end: u16 = e_str
        .trim()
        .strip_prefix('=')
        .unwrap_or(e_str.trim())
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid DMS window end column in '{trimmed}'"))?;
    let Some(span) = crate::types::ConstructSpan1::from_raw_1based(start, end) else {
        anyhow::bail!(
            "Invalid DMS window '{trimmed}': must satisfy 1 <= start <= end and width <= {MAX_DMS_WINDOW_COLS}"
        );
    };
    if span.len_u16() > MAX_DMS_WINDOW_COLS {
        anyhow::bail!(
            "Invalid DMS window '{trimmed}': must satisfy 1 <= start <= end and width <= {MAX_DMS_WINDOW_COLS}"
        );
    }
    Ok(span)
}

pub(super) fn format_top_defect(
    sites: &[ProjectedMutatedSite],
    worst_single: Option<ProjectedMutatedSite>,
    worst_indel: Option<ProjectedIndelDefect>,
) -> String {
    let best_sub_score = worst_single.map_or(f32::INFINITY, |s| s.indep_delta_e);
    if let Some(indel) = worst_indel
        && (sites.is_empty() || indel.penalty_bits < best_sub_score)
    {
        return format_indel_defect(indel);
    }
    if sites.is_empty() {
        return "WT".to_string();
    }
    if let Some(single) = worst_single {
        return format!(
            "{}{}{} ({:+.2})",
            single.wt_aa.to_char(),
            single.display_pos_1based(),
            single.mut_aa.to_char(),
            single.indep_delta_e,
        );
    }
    "WT".to_string()
}

fn format_indel_defect(indel: ProjectedIndelDefect) -> String {
    match indel.kind {
        IndelDefectKind::Deletion {
            start_col_1based,
            end_col_1based,
            construct_after_pos,
            construct_before_pos,
        } => {
            let del_len = end_col_1based
                .saturating_sub(start_col_1based)
                .saturating_add(1);
            match (construct_after_pos, construct_before_pos) {
                (Some(after), Some(before)) => format!(
                    "DEL {}^{} (-{del_len}aa, {:+.2})",
                    after.get(),
                    before.get(),
                    indel.penalty_bits
                ),
                (None, Some(before)) => format!(
                    "DEL N-term<{} (-{del_len}aa, {:+.2})",
                    before.get(),
                    indel.penalty_bits
                ),
                (Some(after), None) => format!(
                    "DEL C-term>{} (-{del_len}aa, {:+.2})",
                    after.get(),
                    indel.penalty_bits
                ),
                (None, None) => {
                    if start_col_1based == end_col_1based {
                        format!("DEL {start_col_1based} ({:+.2})", indel.penalty_bits)
                    } else {
                        format!(
                            "DEL {start_col_1based}..{end_col_1based} ({:+.2})",
                            indel.penalty_bits
                        )
                    }
                }
            }
        }
        IndelDefectKind::Insertion {
            after_col_1based,
            after_construct_pos,
            inserted_len,
        } => {
            let anchor =
                after_construct_pos.map_or(after_col_1based, crate::types::ConstructPos1::get);
            format!("INS {anchor}+{inserted_len} ({:+.2})", indel.penalty_bits)
        }
    }
}
