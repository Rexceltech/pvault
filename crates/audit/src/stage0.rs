//! Stage-0 Fail-Closed Construct Audit Ingress, Parent Resolution & Batch Request Validation
//! (`pvault_audit::stage0`, `INV-AUDIT-STAGE-SSOT-1`, `INV-AUDIT-WRITEONLY-SINK-1`).
//!
//! Pure Stage-0 validation producing closed typed findings ([`BatchValidationFinding`]) with zero
//! direct wire diagnostic construction.

use crate::dto::ConstructAuditQuery;
use crate::fasta_input::{
    AuditInputSyntax, MAX_AUDIT_CHAINS, MAX_AUDIT_RESIDUES, MIN_PROTEIN_AUDIT_PEPTIDE_LEN,
    RawInputAlphabet, RawInputRejectionKind, classify_invalid_sequence_input,
    is_accession_like_sequence_token,
};
use crate::sibling_assembly::SubunitEquivalencePartition;
use crate::{
    MAX_MODAL_BATCH_SEED_SAMPLES, ParsedBatchCandidate, ResolvedParentChain, ResolvedParentSource,
};
use pvault_core::epistasis::{
    MAX_CONSTRUCT_BATCH_SIZE, MAX_DMS_WINDOW_COLS, parse_labeled_construct_sequence_tolerant,
    trim_bom_and_whitespace, unescape_literal_whitespace,
};
use pvault_core::types::Residue;

/// Closed Stage-0 batch-entry validation finding translated into wire diagnostics solely inside
/// `crate::diagnostics::input_and_suite` (`INV-AUDIT-WRITEONLY-SINK-1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BatchValidationFinding {
    InvalidEntry {
        label: String,
        idx: usize,
        rejection: RawInputRejectionKind,
    },
    EmptyEntry {
        label: String,
        idx: usize,
    },
}

pub(crate) struct BatchValidationResult {
    pub(crate) sampled_candidates: Vec<ParsedBatchCandidate>,
    pub(crate) entry_findings: Vec<BatchValidationFinding>,
    pub(crate) invalid_entry_indices: Vec<usize>,
}

/// Minimum residue length (`25 aa`) for an unrecognized bare non-FASTA raw `parent=` sequence
/// (strictly canonical 20-AA `ACDEFGHIKLMNPQRSTVWY` only; `INV-W1-BARE-PARENT-FAILCLOSED-3`).
pub(crate) const MIN_BARE_RAW_PARENT_AA_LEN: usize = 25;

pub(crate) fn validate_parent_chain_length(label: &str, len: usize) -> anyhow::Result<()> {
    if len < MIN_PROTEIN_AUDIT_PEPTIDE_LEN {
        anyhow::bail!(
            "Resolved parent '{label}' length ({len} aa) is below the minimum allowed ({MIN_PROTEIN_AUDIT_PEPTIDE_LEN} aa)"
        );
    }
    if len > MAX_AUDIT_RESIDUES {
        anyhow::bail!(
            "Resolved parent '{label}' length ({len} aa) exceeds maximum allowed ({MAX_AUDIT_RESIDUES} aa)"
        );
    }
    Ok(())
}

fn parse_strict_parent_aa_bytes(raw: &str, label: &str) -> anyhow::Result<Vec<Residue>> {
    let mut residues = Vec::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        let Some(aa) = Residue::from_ascii(b) else {
            anyhow::bail!(
                "Parent sequence '{label}' contains invalid non-amino-acid character '{}'",
                char::from(b)
            );
        };
        residues.push(aa);
    }
    validate_parent_chain_length(label, residues.len())?;
    Ok(residues)
}

pub(crate) fn parse_fasta_parent_chains(
    raw_fasta: &str,
) -> anyhow::Result<Vec<ResolvedParentChain>> {
    let mut out: Vec<ResolvedParentChain> = Vec::new();
    let mut cur_label: Option<String> = None;
    let mut cur_seq = String::new();
    let flush = |label_opt: &mut Option<String>,
                 seq_buf: &mut String,
                 out: &mut Vec<ResolvedParentChain>|
     -> anyhow::Result<()> {
        if let Some(raw_lbl) = label_opt.take() {
            if out.len() >= MAX_AUDIT_CHAINS {
                anyhow::bail!(
                    "Multi-chain parent exceeds maximum chain ceiling ({MAX_AUDIT_CHAINS} chains)"
                );
            }
            let label = if raw_lbl.is_empty() {
                format!("parent_chain_{}", out.len() + 1)
            } else {
                raw_lbl
            };
            let residues = parse_strict_parent_aa_bytes(seq_buf, &label)?;
            out.push(ResolvedParentChain {
                source: ResolvedParentSource::RawSequence {
                    label: label.clone(),
                },
                label,
                residues,
                domain_slice_span: None,
            });
            seq_buf.clear();
        }
        Ok(())
    };
    for line in raw_fasta.lines() {
        let trimmed = trim_bom_and_whitespace(line);
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(header_rest) = trimmed.strip_prefix('>') {
            flush(&mut cur_label, &mut cur_seq, &mut out)?;
            let tok = trim_bom_and_whitespace(header_rest)
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim()
                .to_owned();
            cur_label = Some(tok);
        } else {
            cur_seq.push_str(trimmed);
        }
    }
    flush(&mut cur_label, &mut cur_seq, &mut out)?;
    if out.is_empty() {
        anyhow::bail!("FASTA parent input contains 0 valid sequences");
    }
    Ok(out)
}

pub(crate) fn try_parse_raw_aa_parent_chains(
    raw: &str,
) -> Option<anyhow::Result<Vec<ResolvedParentChain>>> {
    let segments: Vec<&str> = raw.split(':').map(trim_bom_and_whitespace).collect();
    if segments.len() > MAX_AUDIT_CHAINS {
        return Some(Err(anyhow::anyhow!(
            "Multi-chain parent exceeds maximum chain ceiling ({MAX_AUDIT_CHAINS} chains)"
        )));
    }
    // INV-W1-BARE-PARENT-FAILCLOSED-3: unrecognized non-FASTA bare `parent=` tokens are ONLY
    // accepted as raw sequences when every segment is >= 25 aa AND strictly canonical 20-AA
    // (`ACDEFGHIKLMNPQRSTVWY` only — zero O/U/B/Z/J/X, digits, or punctuation), failing closed
    // on English words like "THIOREDOXIN" or "NOTANACCESSIONNAME".
    let all_strict_canonical_20 = segments.iter().all(|seg| {
        let mut count = 0usize;
        for b in seg.bytes() {
            if b.is_ascii_whitespace() {
                continue;
            }
            let Some(res) = Residue::from_ascii(b) else {
                return false;
            };
            if !b.is_ascii_alphabetic() || res.as_u8() >= 20 {
                return false;
            }
            count += 1;
        }
        count >= MIN_BARE_RAW_PARENT_AA_LEN
    });
    if !all_strict_canonical_20 {
        return None;
    }
    let multi = segments.len() > 1;
    let mut out = Vec::with_capacity(segments.len());
    for (idx, seg) in segments.iter().enumerate() {
        let label = if multi {
            format!("parent_chain_{}", idx + 1)
        } else {
            "explicit_parent".to_owned()
        };
        let residues = match parse_strict_parent_aa_bytes(seg, &label) {
            Ok(r) => r,
            Err(e) => return Some(Err(e)),
        };
        out.push(ResolvedParentChain {
            source: ResolvedParentSource::RawSequence {
                label: label.clone(),
            },
            label,
            residues,
            domain_slice_span: None,
        });
    }
    Some(Ok(out))
}

pub(crate) fn bind_resolved_parents_to_prepared_chains(
    prepared_len: usize,
    partitions: &SubunitEquivalencePartition,
    raw_parents: Vec<ResolvedParentChain>,
) -> anyhow::Result<Vec<Option<ResolvedParentChain>>> {
    let n = prepared_len;
    let m = raw_parents.len();
    if m == 0 {
        return Ok(vec![None; n]);
    }
    if m == n {
        for class in partitions.expressed_identity_classes.classes() {
            let rep = class.rep_idx;
            for &member in &class.member_indices {
                if raw_parents[member].residues != raw_parents[rep].residues {
                    anyhow::bail!(
                        "Multi-chain parent assigns distinct reference sequences ('{}' vs '{}') to sequence-identical expressed chains #{} and #{}; provide matching parent sequences for identical subunits.",
                        raw_parents[rep].label,
                        raw_parents[member].label,
                        rep + 1,
                        member + 1
                    );
                }
            }
        }
        return Ok(raw_parents.into_iter().map(Some).collect());
    }
    if m == 1 && n > 1 {
        let unique_cargo = partitions.cargo_core_classes.unique_count();
        if unique_cargo == 1 {
            return Ok(vec![Some(raw_parents[0].clone()); n]);
        }
        anyhow::bail!(
            "Single-chain parent '{}' cannot anchor a {n}-chain heteromer ({unique_cargo} distinct subunit sequences); provide a multi-chain FASTA or ':'-separated parent matching all {n} chains.",
            raw_parents[0].label
        );
    }
    anyhow::bail!(
        "Multi-chain parent chain count ({m}) does not match construct query chain count ({n}); provide {n} parent chains or a single parent for a homomer."
    )
}

/// Returns `true` when a raw batch construct entry (`"label:SEQ"`, `">hdr\nSEQ"`, or raw string)
/// fails Stage-0 invalid-input classification (pasted accession, 3-letter amino-acid notation, or
/// non-sequence prose) (`SYN-3`, `INV-W1B-3`).
///
/// Exported as the single source of truth shared between `pvault-audit` batch validation and
/// `pvault-mcp` cold multi-vault batch seeding (`extract_clean_first_batch_seq`).
#[must_use]
pub fn is_stage0_invalid_batch_entry(raw: &str) -> bool {
    classify_batch_entry_stage0(raw, 0).is_some()
}

#[inline]
fn is_valid_batch_label_prefix(prefix: &str) -> bool {
    let p = trim_bom_and_whitespace(prefix);
    if p.is_empty() {
        return true;
    }
    if p.eq_ignore_ascii_case("http") || p.eq_ignore_ascii_case("https") {
        return false;
    }
    !p.bytes()
        .any(|b| b.is_ascii_whitespace() || matches!(b, b'{' | b'}' | b'"' | b'\'' | b'[' | b']'))
}

fn split_batch_entry_label_and_body(
    raw: &str,
    default_idx: usize,
) -> (String, String, Option<AuditInputSyntax>) {
    let normalized = unescape_literal_whitespace(raw);
    let trimmed = trim_bom_and_whitespace(&normalized);
    if trimmed.is_empty() {
        return (format!("construct_{default_idx}"), String::new(), None);
    }
    if let Some(rest) = trimmed.strip_prefix('>') {
        let (hdr, body) = rest.split_once('\n').unwrap_or((rest, ""));
        let lbl = trim_bom_and_whitespace(hdr)
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim();
        let label = if lbl.is_empty() {
            format!("construct_{default_idx}")
        } else {
            lbl.to_owned()
        };
        return (label, body.to_owned(), Some(AuditInputSyntax::Fasta));
    }
    if let Some((prefix, body)) = trimmed.split_once(':')
        && is_valid_batch_label_prefix(prefix)
    {
        let lbl = trim_bom_and_whitespace(prefix);
        let label = if lbl.is_empty() {
            format!("construct_{default_idx}")
        } else {
            lbl.to_owned()
        };
        return (label, body.to_owned(), Some(AuditInputSyntax::Fasta));
    }
    (format!("construct_{default_idx}"), trimmed.to_owned(), None)
}

fn classify_batch_entry_stage0(
    raw: &str,
    default_idx: usize,
) -> Option<(String, RawInputRejectionKind)> {
    let (label, body, syntax) = split_batch_entry_label_and_body(raw, default_idx);
    classify_invalid_sequence_input(&body, syntax, RawInputAlphabet::Protein)
        .map(|rejection| (label, rejection))
}

/// Stage-0 fail-closed request conflict & pasted-accession validator (`INV-AUDIT-STAGE-SSOT-1`).
///
/// Rejects conflicting target/suite combinations (`mutations` + `construct_seqs`, `sequence` +
/// `parent` + `mutations`) and pasted database accessions in `fasta_or_seq` uniformly across CLI,
/// REST, MCP, and Python SDK before any vault search runs.
pub fn validate_audit_request_stage0(query: &ConstructAuditQuery<'_>) -> anyhow::Result<()> {
    let raw_trimmed = trim_bom_and_whitespace(query.fasta_or_seq);
    let has_seq = !raw_trimmed.is_empty();
    let has_parent = query
        .parent
        .map(trim_bom_and_whitespace)
        .is_some_and(|s| !s.is_empty());
    let has_mutations = query.mutations.is_some();
    let has_batch = query.batch_construct_seqs.is_some();
    if query.emit_dna.is_enabled() && (has_mutations || has_batch) {
        anyhow::bail!(
            "Invalid audit request (INV-W11-EMIT-DNA-FAILCLOSED-1): emit_dna=true synthesizes DNA for a single construct sequence and cannot be combined with batch 'mutations' or 'construct_seqs'; pass the mutated sequence via 'sequence' to synthesize mutant DNA, or omit emit_dna for batch scoring"
        );
    }
    if has_mutations && has_batch {
        anyhow::bail!("Specify either mutations or construct_seqs, not both");
    }
    if has_mutations && has_seq && has_parent {
        anyhow::bail!(
            "Conflicting audit inputs: cannot combine sequence, parent, and mutations simultaneously; pass mutations with either parent OR sequence (not both)"
        );
    }
    if has_seq && !raw_trimmed.starts_with('>') {
        for seg in raw_trimmed.split(':') {
            let tok = seg.trim();
            if is_accession_like_sequence_token(tok) {
                let preview: String = tok.chars().take(48).collect();
                anyhow::bail!(
                    "Input '{preview}' looks like a database accession rather than an amino-acid sequence; resolve the sequence first (or pass an accession via parent) and supply a valid amino-acid or FASTA sequence"
                );
            }
        }
    }
    if let Some(ref ms_q) = query.mass_spec {
        ms_q.validate_stage0()?;
    }
    Ok(())
}

pub(crate) fn validate_batch_and_dms_request(
    query: &ConstructAuditQuery<'_>,
) -> anyhow::Result<BatchValidationResult> {
    let mut sampled_candidates: Vec<ParsedBatchCandidate> = Vec::new();
    let mut entry_findings: Vec<BatchValidationFinding> = Vec::new();
    let mut invalid_entry_indices: Vec<usize> = Vec::new();
    if let Some(seqs) = query.batch_construct_seqs {
        if seqs.is_empty() {
            anyhow::bail!("construct_seqs cannot be empty");
        }
        if seqs.len() > MAX_CONSTRUCT_BATCH_SIZE {
            anyhow::bail!(
                "construct_seqs batch size {} exceeds maximum allowed ({MAX_CONSTRUCT_BATCH_SIZE})",
                seqs.len()
            );
        }
        let mut non_empty_parsed: Vec<ParsedBatchCandidate> = Vec::new();
        for (idx, raw) in seqs.iter().enumerate() {
            if let Some((label, rejection)) = classify_batch_entry_stage0(raw.as_ref(), idx) {
                entry_findings.push(BatchValidationFinding::InvalidEntry {
                    label,
                    idx,
                    rejection,
                });
                invalid_entry_indices.push(idx);
                continue;
            }
            let (label, res) = parse_labeled_construct_sequence_tolerant(raw.as_ref(), idx)?;
            if res.is_empty() {
                entry_findings.push(BatchValidationFinding::EmptyEntry { label, idx });
            } else {
                non_empty_parsed.push(ParsedBatchCandidate {
                    orig_idx: idx,
                    label,
                    residues: res,
                });
            }
        }
        let n = non_empty_parsed.len();
        let sample_count = n.min(MAX_MODAL_BATCH_SEED_SAMPLES);
        sampled_candidates.reserve(sample_count);
        for slot in 0..sample_count {
            let pick = if n <= MAX_MODAL_BATCH_SEED_SAMPLES {
                slot
            } else {
                (slot * (n - 1)) / (sample_count - 1)
            };
            sampled_candidates.push(non_empty_parsed[pick].clone());
        }
    }
    if let Some(span) = query.dms_span {
        let width = span.len_u16();
        if width > MAX_DMS_WINDOW_COLS {
            anyhow::bail!(
                "scan_mutagenesis_span width {width} exceeds maximum allowed ({MAX_DMS_WINDOW_COLS} columns)"
            );
        }
    }
    Ok(BatchValidationResult {
        sampled_candidates,
        entry_findings,
        invalid_entry_indices,
    })
}
