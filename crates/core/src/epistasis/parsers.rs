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

/// Formatting style for a single-site substitution in [`TopDefectCandidate`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum TopDefectSubStyle {
    /// Standard composite / MSA bits readout: `"{ref}{pos}{cand} ({score:+.2})"`.
    Bits,
    /// 3D-only overhang under dual MSA+3D scoring: `"{ref}{pos}{cand} (3D:{ddg:+.2} nats)"`.
    Overhang3dNats,
    /// Orphan `Mpnn3dOnly` scoring: `"{ref}{pos}{cand} (MPNN={ddg:+.2} nats)"`.
    MpnnOnlyNats,
}

/// Closed indel descriptor for [`TopDefectCandidate::Indel`], preserving exact canonical wire
/// formatting without premature `String` allocation during alignment scanning.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum TopDefectIndelKind {
    DelInternal {
        after1: u16,
        before1: u16,
        deleted_len: u16,
    },
    DelBefore {
        before1: u16,
        deleted_len: u16,
        n_term_label: bool,
    },
    DelAfter {
        after1: u16,
        deleted_len: u16,
        c_term_label: bool,
    },
    DelSpan {
        start1: u16,
        end1: u16,
        include_len: bool,
    },
    Ins {
        after1: u16,
        inserted_len: u16,
    },
    MpnnDel {
        start1: u16,
        end1: u16,
        is_core: bool,
    },
    MpnnIns {
        after1: u16,
        inserted_len: u16,
    },
}

/// Primary disulfide-breaking edit descriptor for [`TopDefectCandidate::DisulfideBreak`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum DisulfideBreakSite {
    Sub {
        ref_aa: Residue,
        pos1: u16,
        cand_aa: Residue,
    },
    DelSpan {
        start1: u16,
        end1: u16,
    },
    Generic,
}

/// Typed internal worst-defect candidate resolved strictly AFTER [`super::batch_eval::VariantVerdict`]
/// assembly and rendered once at serialization (`INV-4`, making sign contradictions between
/// `composite_score`, `effect_class`, and `top_defect` unrepresentable by construction).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) enum TopDefectCandidate {
    WildType,
    DivergentAnchor,
    Substitution {
        ref_aa: Residue,
        pos1: u16,
        cand_aa: Residue,
        score_bits: f32,
        display_score: f32,
        style: TopDefectSubStyle,
    },
    Indel {
        kind: TopDefectIndelKind,
        score_bits: f32,
    },
    DisulfideBreak {
        site: DisulfideBreakSite,
        penalized_score: f32,
    },
}

impl TopDefectCandidate {
    /// Comparable severity score in bits (lower is more deleterious).
    #[inline]
    #[must_use]
    pub(super) const fn score_bits(self) -> f32 {
        match self {
            Self::WildType | Self::DivergentAnchor => 0.0,
            Self::Substitution { score_bits, .. } | Self::Indel { score_bits, .. } => score_bits,
            Self::DisulfideBreak {
                penalized_score, ..
            } => penalized_score,
        }
    }

    /// Returns `true` iff this candidate is the wild-type sentinel.
    #[inline]
    #[must_use]
    pub(super) const fn is_wild_type(self) -> bool {
        matches!(self, Self::WildType)
    }

    /// Resolves a single-edit defect's displayed score from the final `ParentAnchored` verdict so
    /// `top_defect` and `composite_score` are guaranteed algebraically identical on single-edit
    /// variants (`INV-4`).
    #[inline]
    #[must_use]
    pub(super) fn with_resolved_verdict_score(
        self,
        composite_score: f32,
        mpnn_3d_delta_e: Option<f32>,
    ) -> Self {
        match self {
            Self::Substitution {
                ref_aa,
                pos1,
                cand_aa,
                style: TopDefectSubStyle::Bits,
                ..
            } => Self::Substitution {
                ref_aa,
                pos1,
                cand_aa,
                score_bits: composite_score,
                display_score: composite_score,
                style: TopDefectSubStyle::Bits,
            },
            Self::Substitution {
                ref_aa,
                pos1,
                cand_aa,
                display_score,
                style: style @ (TopDefectSubStyle::Overhang3dNats | TopDefectSubStyle::MpnnOnlyNats),
                ..
            } => Self::Substitution {
                ref_aa,
                pos1,
                cand_aa,
                score_bits: composite_score,
                display_score: mpnn_3d_delta_e
                    .filter(|m| m.is_finite())
                    .unwrap_or(display_score),
                style,
            },
            Self::Indel { kind, .. } => Self::Indel {
                kind,
                score_bits: composite_score,
            },
            other => other,
        }
    }

    /// Constructs a [`TopDefectCandidate`] from centroid-projected mutated sites and indel scan
    /// outputs (used on Mode 2 / `DivergentOrtholog` or standalone projected scans).
    #[must_use]
    pub(super) fn from_projected_scan(
        sites: &[ProjectedMutatedSite],
        worst_single: Option<ProjectedMutatedSite>,
        worst_indel: Option<ProjectedIndelDefect>,
    ) -> Self {
        let best_sub_score = worst_single.map_or(f32::INFINITY, |s| s.indep_delta_e);
        if let Some(indel) = worst_indel
            && (sites.is_empty() || indel.penalty_bits < best_sub_score)
        {
            return Self::from_projected_indel(indel);
        }
        if sites.is_empty() {
            return Self::WildType;
        }
        if let Some(single) = worst_single {
            return Self::Substitution {
                ref_aa: single.wt_aa,
                pos1: u16::try_from(single.display_pos_1based()).unwrap_or(u16::MAX),
                cand_aa: single.mut_aa,
                score_bits: single.indep_delta_e,
                display_score: single.indep_delta_e,
                style: TopDefectSubStyle::Bits,
            };
        }
        Self::WildType
    }

    #[must_use]
    fn from_projected_indel(indel: ProjectedIndelDefect) -> Self {
        let kind = match indel.kind {
            IndelDefectKind::Deletion {
                start_col_1based,
                end_col_1based,
                construct_after_pos,
                construct_before_pos,
            } => {
                let deleted_len = end_col_1based
                    .saturating_sub(start_col_1based)
                    .saturating_add(1);
                match (construct_after_pos, construct_before_pos) {
                    (Some(after), Some(before)) => TopDefectIndelKind::DelInternal {
                        after1: after.get(),
                        before1: before.get(),
                        deleted_len,
                    },
                    (None, Some(before)) => TopDefectIndelKind::DelBefore {
                        before1: before.get(),
                        deleted_len,
                        n_term_label: true,
                    },
                    (Some(after), None) => TopDefectIndelKind::DelAfter {
                        after1: after.get(),
                        deleted_len,
                        c_term_label: true,
                    },
                    (None, None) => TopDefectIndelKind::DelSpan {
                        start1: start_col_1based,
                        end1: end_col_1based,
                        include_len: false,
                    },
                }
            }
            IndelDefectKind::Insertion {
                after_col_1based,
                after_construct_pos,
                inserted_len,
            } => TopDefectIndelKind::Ins {
                after1: after_construct_pos
                    .map_or(after_col_1based, crate::types::ConstructPos1::get),
                inserted_len,
            },
        };
        Self::Indel {
            kind,
            score_bits: indel.penalty_bits,
        }
    }

    /// Single-point canonical wire renderer invoked strictly after final verdict assembly.
    #[must_use]
    pub(super) fn render(self) -> String {
        match self {
            Self::WildType => "WT".to_owned(),
            Self::DivergentAnchor => "ANCHOR".to_owned(),
            Self::Substitution {
                ref_aa,
                pos1,
                cand_aa,
                display_score,
                style,
                ..
            } => match style {
                TopDefectSubStyle::Bits => format!(
                    "{}{}{} ({display_score:+.2})",
                    ref_aa.to_char(),
                    pos1,
                    cand_aa.to_char()
                ),
                TopDefectSubStyle::Overhang3dNats => format!(
                    "{}{}{} (3D:{display_score:+.2} nats)",
                    ref_aa.to_char(),
                    pos1,
                    cand_aa.to_char()
                ),
                TopDefectSubStyle::MpnnOnlyNats => format!(
                    "{}{}{} (MPNN={display_score:+.2} nats)",
                    ref_aa.to_char(),
                    pos1,
                    cand_aa.to_char()
                ),
            },
            Self::Indel { kind, score_bits } => render_indel_defect(kind, score_bits),
            Self::DisulfideBreak {
                site,
                penalized_score,
            } => match site {
                DisulfideBreakSite::Sub {
                    ref_aa,
                    pos1,
                    cand_aa,
                } => format!(
                    "{}{}{} (SS-break, {penalized_score:+.2})",
                    ref_aa.to_char(),
                    pos1,
                    cand_aa.to_char()
                ),
                DisulfideBreakSite::DelSpan { start1, end1 } => {
                    if start1 == end1 {
                        format!("del{start1} (SS-break, {penalized_score:+.2})")
                    } else {
                        format!("del{start1}-{end1} (SS-break, {penalized_score:+.2})")
                    }
                }
                DisulfideBreakSite::Generic => format!("SS-break ({penalized_score:+.2})"),
            },
        }
    }
}

fn render_indel_defect(kind: TopDefectIndelKind, score_bits: f32) -> String {
    match kind {
        TopDefectIndelKind::DelInternal {
            after1,
            before1,
            deleted_len,
        } => format!("DEL {after1}^{before1} (-{deleted_len}aa, {score_bits:+.2})"),
        TopDefectIndelKind::DelBefore {
            before1,
            deleted_len,
            n_term_label,
        } => {
            if n_term_label {
                format!("DEL N-term<{before1} (-{deleted_len}aa, {score_bits:+.2})")
            } else {
                format!("DEL ^{before1} (-{deleted_len}aa, {score_bits:+.2})")
            }
        }
        TopDefectIndelKind::DelAfter {
            after1,
            deleted_len,
            c_term_label,
        } => {
            if c_term_label {
                format!("DEL C-term>{after1} (-{deleted_len}aa, {score_bits:+.2})")
            } else {
                format!("DEL {after1}^ (-{deleted_len}aa, {score_bits:+.2})")
            }
        }
        TopDefectIndelKind::DelSpan {
            start1,
            end1,
            include_len,
        } => {
            if include_len {
                let del_len = end1.saturating_sub(start1).saturating_add(1);
                format!("DEL {start1}..{end1} (-{del_len}aa, {score_bits:+.2})")
            } else if start1 == end1 {
                format!("DEL {start1} ({score_bits:+.2})")
            } else {
                format!("DEL {start1}..{end1} ({score_bits:+.2})")
            }
        }
        TopDefectIndelKind::Ins {
            after1,
            inserted_len,
        } => format!("INS {after1}+{inserted_len} ({score_bits:+.2})"),
        TopDefectIndelKind::MpnnDel {
            start1,
            end1,
            is_core,
        } => {
            if is_core {
                format!("del_core({start1}..={end1})")
            } else {
                format!("del({start1}..={end1})")
            }
        }
        TopDefectIndelKind::MpnnIns {
            after1,
            inserted_len,
        } => format!("ins({after1}+{inserted_len})"),
    }
}
