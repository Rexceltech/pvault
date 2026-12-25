//! Candidate Construct FASTA/Label Parsers, DMS Window Span Parsing, and Defect Formatting.

use super::evaluator::ProjectedMutatedSite;
use super::indel_hmm::{IndelDefectKind, ProjectedIndelDefect};
use super::{MAX_CONSTRUCT_BATCH_SIZE, MAX_CONSTRUCT_SEQ_LEN, MAX_DMS_WINDOW_COLS};
use crate::types::{ConstructPos1, ConstructSpan1, Residue};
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

/// Formatting style for a single-site substitution in [`PrimaryEditCandidate`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PrimaryEditSubStyle {
    /// Standard composite / MSA nats readout: `"{ref}{pos}{cand} ({score:+.2})"`.
    Nats,
    /// 3D-only overhang under dual MSA+3D scoring: `"{ref}{pos}{cand} (3D:{ddg:+.2} nats)"`.
    Overhang3dNats,
    /// Orphan `Pvvep3dOnly` scoring: `"{ref}{pos}{cand} (3D={ddg:+.2} nats)"`.
    Struct3dOnlyNats,
}

/// Closed indel descriptor for [`PrimaryEditCandidate::Indel`], unifying all deletion rendering
/// onto HGVS parent-frame shorthand (`del{start1}-{end1}` / `del{pos1}`) with typed
/// [`ConstructSpan1`] / [`ConstructPos1`] coordinates and zero formatting booleans
/// (`INV-W4C-PRIMARY-EDIT-4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PrimaryEditIndelKind {
    /// Parent-frame deletion span (`del{start1}-{end1} (-{len}aa, {score:+.2})` or
    /// `del{pos1} (-1aa, {score:+.2})`).
    Del { span: ConstructSpan1 },
    /// 3D buried-core deletion span (`del{start1}-{end1} (core, {score:+.2})` or
    /// `del{pos1} (core, {score:+.2})`).
    Struct3dCoreDel { span: ConstructSpan1 },
    /// Insertion after 1-based position (`INS {after}+{inserted_len} ({score:+.2})`).
    Ins {
        after: ConstructPos1,
        inserted_len: core::num::NonZeroU16,
    },
}

/// Primary disulfide-breaking edit descriptor for [`PrimaryEditCandidate::DisulfideBreak`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DisulfideBreakSite {
    Sub {
        ref_aa: Residue,
        pos: ConstructPos1,
        cand_aa: Residue,
    },
    DelSpan {
        span: ConstructSpan1,
    },
    Generic,
}

/// Typed internal primary-edit candidate resolved strictly AFTER [`super::batch_eval::VariantVerdict`]
/// assembly and rendered once at serialization (`INV-4`, `INV-W4C-PRIMARY-EDIT-4`).
///
/// Wild-type rows (`mutated_sites == 0` in `ParentAnchored` mode) are represented strictly as
/// `Option::None` so literal `"WT"` emission on the wire is unrepresentable by construction.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum PrimaryEditCandidate {
    DivergentAnchor,
    Substitution {
        ref_aa: Residue,
        pos: ConstructPos1,
        cand_aa: Residue,
        score_bits: f32,
        display_score: f32,
        style: PrimaryEditSubStyle,
    },
    Indel {
        kind: PrimaryEditIndelKind,
        score_bits: f32,
    },
    DisulfideBreak {
        site: DisulfideBreakSite,
        penalized_score: f32,
    },
}

/// Stack-only accumulator tracking the primary driving edit across all scored sites and indels of
/// a variant (`INV-W4C-PRIMARY-EDIT-4`):
/// - If any finite edit has `score_bits < 0.0`, resolves to the **worst deleterious** edit
///   (minimum `score_bits`).
/// - Otherwise (all finite edits have `score_bits >= 0.0`), resolves to the **strongest positive**
///   edit (maximum `score_bits`).
/// - If no finite scored edit was observed (WT or all-unscored), resolves to `None`.
#[derive(Copy, Clone, Debug, Default)]
pub struct PrimaryEditTracker {
    worst_deleterious: Option<PrimaryEditCandidate>,
    best_non_negative: Option<PrimaryEditCandidate>,
}

impl PrimaryEditTracker {
    #[inline]
    pub fn observe(&mut self, cand: PrimaryEditCandidate) {
        let score = cand.score_bits();
        if !score.is_finite() {
            return;
        }
        if score < 0.0 {
            if self
                .worst_deleterious
                .is_none_or(|cur| score < cur.score_bits())
            {
                self.worst_deleterious = Some(cand);
            }
        } else if self
            .best_non_negative
            .is_none_or(|cur| score > cur.score_bits())
        {
            self.best_non_negative = Some(cand);
        }
    }

    #[inline]
    pub fn merge(&mut self, other: Self) {
        if let Some(c) = other.worst_deleterious {
            self.observe(c);
        }
        if let Some(c) = other.best_non_negative {
            self.observe(c);
        }
    }

    #[inline]
    #[must_use]
    pub const fn resolve(self) -> Option<PrimaryEditCandidate> {
        if self.worst_deleterious.is_some() {
            self.worst_deleterious
        } else {
            self.best_non_negative
        }
    }

    /// Polarity-aware primary-edit resolution (`INV-W12-UNANCHORED-AND-VEP-HONESTY-6`):
    /// - When the variant's combined score is strictly beneficial (`combined_score > 0.0`, e.g.
    ///   eGFP `F64L:S65T`), selects the strongest positive individual driver (`best_non_negative`),
    ///   falling back to `worst_deleterious` only if no non-negative edit exists.
    /// - Otherwise (`combined_score <= 0.0` or non-finite), selects the worst deleterious driver
    ///   (`worst_deleterious`), falling back to `best_non_negative`.
    #[inline]
    #[must_use]
    pub fn resolve_for_combined(self, combined_score: f32) -> Option<PrimaryEditCandidate> {
        if combined_score.is_finite() && combined_score > 0.0 {
            if self.best_non_negative.is_some() {
                self.best_non_negative
            } else {
                self.worst_deleterious
            }
        } else {
            self.resolve()
        }
    }
}

impl PrimaryEditCandidate {
    /// Comparable severity/benefit score in bits (negative is deleterious, non-negative is beneficial/neutral).
    #[inline]
    #[must_use]
    pub const fn score_bits(self) -> f32 {
        match self {
            Self::DivergentAnchor => 0.0,
            Self::Substitution { score_bits, .. } | Self::Indel { score_bits, .. } => score_bits,
            Self::DisulfideBreak {
                penalized_score, ..
            } => penalized_score,
        }
    }

    /// Resolves a single-edit candidate's displayed score from the final `ParentAnchored` verdict so
    /// `primary_edit` and `composite_score` are guaranteed algebraically identical on single-edit
    /// variants (`INV-4`).
    #[inline]
    #[must_use]
    pub fn with_resolved_verdict_score(
        self,
        composite_score: f32,
        struct3d_delta_e: Option<f32>,
    ) -> Self {
        match self {
            Self::Substitution {
                ref_aa,
                pos,
                cand_aa,
                style: PrimaryEditSubStyle::Nats,
                ..
            } => Self::Substitution {
                ref_aa,
                pos,
                cand_aa,
                score_bits: composite_score,
                display_score: composite_score,
                style: PrimaryEditSubStyle::Nats,
            },
            Self::Substitution {
                ref_aa,
                pos,
                cand_aa,
                display_score,
                style:
                    style
                    @ (PrimaryEditSubStyle::Overhang3dNats | PrimaryEditSubStyle::Struct3dOnlyNats),
                ..
            } => Self::Substitution {
                ref_aa,
                pos,
                cand_aa,
                score_bits: composite_score,
                display_score: struct3d_delta_e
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

    /// Constructs a [`PrimaryEditCandidate`] from centroid-projected mutated sites and indel scan
    /// outputs (used on Mode 2 / `DivergentOrtholog` or standalone projected scans), converting
    /// internal bit-space scores to calibrated physical nats (`* LN_2`) and selecting the worst
    /// deleterious edit when any edit is `< 0.0`, else the strongest positive edit, or `None` on
    /// WT (`INV-W4C-PRIMARY-EDIT-4`, `INV-VEP-UNITS-HOMOGENEITY-6`).
    #[must_use]
    pub(super) fn from_projected_scan(
        sites: &[ProjectedMutatedSite],
        worst_single: Option<ProjectedMutatedSite>,
        best_positive_single: Option<ProjectedMutatedSite>,
        worst_indel: Option<ProjectedIndelDefect>,
    ) -> Option<Self> {
        let mut tracker = PrimaryEditTracker::default();
        if let Some(indel) = worst_indel
            && let Some(cand) = Self::from_projected_indel(indel)
        {
            tracker.observe(cand);
        }
        let mut observe_site = |site: ProjectedMutatedSite| {
            let raw_pos1 = u16::try_from(site.display_pos_1based()).unwrap_or(u16::MAX);
            if let Some(pos) = ConstructPos1::new(raw_pos1.max(1)) {
                let score_nats = site.indep_delta_e * core::f32::consts::LN_2;
                tracker.observe(Self::Substitution {
                    ref_aa: site.wt_aa,
                    pos,
                    cand_aa: site.mut_aa,
                    score_bits: score_nats,
                    display_score: score_nats,
                    style: PrimaryEditSubStyle::Nats,
                });
            }
        };
        if let Some(s) = worst_single {
            observe_site(s);
        }
        if let Some(s) = best_positive_single {
            observe_site(s);
        }
        for &site in sites {
            observe_site(site);
        }
        tracker.resolve()
    }

    #[must_use]
    fn from_projected_indel(indel: ProjectedIndelDefect) -> Option<Self> {
        let kind = match indel.kind {
            IndelDefectKind::Deletion {
                start_col_1based,
                end_col_1based,
                ..
            } => {
                let s1 = start_col_1based.max(1);
                let e1 = end_col_1based.max(s1);
                let span = ConstructSpan1::from_raw_1based(s1, e1)?;
                PrimaryEditIndelKind::Del { span }
            }
            IndelDefectKind::Insertion {
                after_col_1based,
                after_construct_pos,
                inserted_len,
            } => {
                let after =
                    after_construct_pos.or_else(|| ConstructPos1::new(after_col_1based.max(1)))?;
                let len = core::num::NonZeroU16::new(inserted_len)?;
                PrimaryEditIndelKind::Ins {
                    after,
                    inserted_len: len,
                }
            }
        };
        Some(Self::Indel {
            kind,
            score_bits: indel.penalty_bits * core::f32::consts::LN_2,
        })
    }

    /// Single-point canonical wire renderer invoked strictly after final verdict assembly.
    #[must_use]
    pub fn render(self) -> String {
        match self {
            Self::DivergentAnchor => "ANCHOR".to_owned(),
            Self::Substitution {
                ref_aa,
                pos,
                cand_aa,
                display_score,
                style,
                ..
            } => match style {
                PrimaryEditSubStyle::Nats => format!(
                    "{}{pos}{} ({display_score:+.2})",
                    ref_aa.to_char(),
                    cand_aa.to_char()
                ),
                PrimaryEditSubStyle::Overhang3dNats => format!(
                    "{}{pos}{} (3D:{display_score:+.2} nats)",
                    ref_aa.to_char(),
                    cand_aa.to_char()
                ),
                PrimaryEditSubStyle::Struct3dOnlyNats => format!(
                    "{}{pos}{} (3D={display_score:+.2} nats)",
                    ref_aa.to_char(),
                    cand_aa.to_char()
                ),
            },
            Self::Indel { kind, score_bits } => render_indel_edit(kind, score_bits),
            Self::DisulfideBreak {
                site,
                penalized_score,
            } => match site {
                DisulfideBreakSite::Sub {
                    ref_aa,
                    pos,
                    cand_aa,
                } => format!(
                    "{}{pos}{} (SS-break, {penalized_score:+.2})",
                    ref_aa.to_char(),
                    cand_aa.to_char()
                ),
                DisulfideBreakSite::DelSpan { span } => {
                    let s1 = span.start_1based();
                    let e1 = span.end_1based();
                    if s1 == e1 {
                        format!("del{s1} (SS-break, {penalized_score:+.2})")
                    } else {
                        format!("del{s1}-{e1} (SS-break, {penalized_score:+.2})")
                    }
                }
                DisulfideBreakSite::Generic => format!("SS-break ({penalized_score:+.2})"),
            },
        }
    }
}

fn render_indel_edit(kind: PrimaryEditIndelKind, score_bits: f32) -> String {
    match kind {
        PrimaryEditIndelKind::Del { span } => {
            let s1 = span.start_1based();
            let e1 = span.end_1based();
            let del_len = span.len();
            if s1 == e1 {
                format!("del{s1} (-1aa, {score_bits:+.2})")
            } else {
                format!("del{s1}-{e1} (-{del_len}aa, {score_bits:+.2})")
            }
        }
        PrimaryEditIndelKind::Struct3dCoreDel { span } => {
            let s1 = span.start_1based();
            let e1 = span.end_1based();
            if s1 == e1 {
                format!("del{s1} (core, {score_bits:+.2})")
            } else {
                format!("del{s1}-{e1} (core, {score_bits:+.2})")
            }
        }
        PrimaryEditIndelKind::Ins {
            after,
            inserted_len,
        } => format!("INS {after}+{inserted_len} ({score_bits:+.2})"),
    }
}
