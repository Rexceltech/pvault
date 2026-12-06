//! FASTA & Header Normalization Helpers (`pvault_query::colabfold::fasta`).

use super::{MAX_COLABFOLD_CHAINS, MAX_COLABFOLD_QUERY_RESIDUES, ParsedFastaChain};
use pvault_core::types::{Residue, SeqId};

/// Assigns request-wide mutually disjoint integer query IDs across all chains (`INV-COLABFOLD-TAR-NUL-1`).
///
/// Explicit `u32` headers are preserved **iff** every chain header parses as a valid `u32` and all
/// parsed IDs are mutually distinct; otherwise **all** chains map deterministically to `101 + idx`.
#[must_use]
pub(super) fn resolve_disjoint_colabfold_query_ids(parsed_chains: &[ParsedFastaChain]) -> Vec<u32> {
    resolve_disjoint_header_tokens(
        parsed_chains.iter().map(|c| c.header.as_str()),
        parsed_chains.len(),
    )
}

pub(crate) fn resolve_disjoint_header_tokens<'a, I>(headers: I, count: usize) -> Vec<u32>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut parsed = Vec::with_capacity(count);
    for hdr in headers {
        let tok = hdr
            .trim()
            .trim_start_matches('>')
            .split_ascii_whitespace()
            .next();
        if let Some(id) = tok.and_then(|t| t.parse::<u32>().ok())
            && !parsed.contains(&id)
        {
            parsed.push(id);
        } else {
            return (0..count)
                .map(|idx| 101u32.saturating_add(u32::try_from(idx).unwrap_or(0)))
                .collect();
        }
    }
    if parsed.len() == count {
        parsed
    } else {
        (0..count)
            .map(|idx| 101u32.saturating_add(u32::try_from(idx).unwrap_or(0)))
            .collect()
    }
}

/// Parses a single- or multi-chain FASTA string (with optional leading `#` cardinality/comment
/// headers and `:` chain separators inside FASTA records or raw amino acid sequences, as used by
/// `ColabFold`) into validated [`ParsedFastaChain`] records.
pub fn parse_colabfold_fasta(raw_q: &str) -> anyhow::Result<Vec<ParsedFastaChain>> {
    let trimmed = raw_q.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Empty ColabFold query sequence");
    }

    let normalized: std::borrow::Cow<'_, str> =
        if trimmed.contains("\\n") || trimmed.contains("\\r") {
            std::borrow::Cow::Owned(trimmed.replace("\\r\\n", "\n").replace("\\n", "\n"))
        } else {
            std::borrow::Cow::Borrowed(trimmed)
        };

    let first_content_line = normalized
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with('#'));
    let Some(first_line) = first_content_line else {
        anyhow::bail!("No valid protein chains found in query");
    };

    let mut chains: Vec<ParsedFastaChain> = Vec::new();
    let mut total_residues = 0usize;

    if first_line.starts_with('>') {
        let mut current_header: Option<(String, String)> = None;
        let mut current_seq = String::new();

        for line in normalized.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(hdr) = line.strip_prefix('>') {
                if let Some((prev_clean, prev_raw)) = current_header.take() {
                    push_fasta_record_chains(
                        &mut chains,
                        &prev_clean,
                        &prev_raw,
                        &current_seq,
                        &mut total_residues,
                    )?;
                    current_seq.clear();
                }
                let raw_hdr = sanitize_glued_sv_suffix(hdr.trim());
                let clean_hdr = raw_hdr
                    .split_whitespace()
                    .next()
                    .unwrap_or("101")
                    .to_owned();
                current_header = Some((clean_hdr, raw_hdr));
            } else {
                current_seq.push_str(line);
            }
        }
        if let Some((last_clean, last_raw)) = current_header.take() {
            push_fasta_record_chains(
                &mut chains,
                &last_clean,
                &last_raw,
                &current_seq,
                &mut total_residues,
            )?;
        }
    } else {
        // Raw sequence or colon-delimited multimer (`SEQ_A:SEQ_B`), ignoring comment lines.
        let mut joined = String::with_capacity(normalized.len());
        for line in normalized.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            joined.push_str(line);
        }
        for (idx, part) in joined.split(':').enumerate() {
            let hdr = format!("{}", 101 + idx);
            push_parsed_chain(&mut chains, &hdr, &hdr, part, &mut total_residues)?;
        }
    }

    if chains.is_empty() {
        anyhow::bail!("No valid protein chains found in query");
    }
    Ok(chains)
}

fn push_fasta_record_chains(
    chains: &mut Vec<ParsedFastaChain>,
    clean_header: &str,
    raw_header: &str,
    raw_seq: &str,
    total_residues: &mut usize,
) -> anyhow::Result<()> {
    if !raw_seq.contains(':') {
        return push_parsed_chain(chains, clean_header, raw_header, raw_seq, total_residues);
    }
    let desc_suffix = raw_header
        .find(char::is_whitespace)
        .map_or("", |ws_idx| &raw_header[ws_idx..]);
    for (sub_idx, segment) in raw_seq.split(':').enumerate() {
        let sub_clean = if clean_header.is_empty() {
            format!("{}", 101 + chains.len())
        } else {
            format!("{clean_header}_{}", sub_idx + 1)
        };
        let sub_raw = if desc_suffix.is_empty() {
            sub_clean.clone()
        } else {
            format!("{sub_clean}{desc_suffix}")
        };
        push_parsed_chain(chains, &sub_clean, &sub_raw, segment, total_residues)?;
    }
    Ok(())
}

/// Sanitizes glued `SV=<digits>_<annotation>` tokens in descriptive FASTA headers (e.g.
/// `SV=1_cytosolic component` -> `SV=1 cytosolic component`) while leaving the primary
/// FASTA identifier token completely untouched.
#[must_use]
pub fn sanitize_glued_sv_suffix(raw_hdr: &str) -> String {
    let trimmed = raw_hdr.trim();
    let Some(ws_idx) = trimmed.find(char::is_whitespace) else {
        return trimmed.to_owned();
    };
    let (id_tok, rest) = trimmed.split_at(ws_idx);
    if !rest.contains("SV=") {
        return trimmed.to_owned();
    }
    let mut out = String::with_capacity(trimmed.len());
    out.push_str(id_tok);
    for (idx, tok) in rest.split_whitespace().enumerate() {
        out.push(' ');
        let _ = idx;
        if let Some(after_sv) = tok.strip_prefix("SV=") {
            let digits_end = after_sv
                .bytes()
                .position(|b| !b.is_ascii_digit())
                .unwrap_or(after_sv.len());
            if digits_end > 0
                && after_sv.as_bytes().get(digits_end) == Some(&b'_')
                && digits_end + 1 < after_sv.len()
            {
                out.push_str("SV=");
                out.push_str(&after_sv[..digits_end]);
                out.push(' ');
                out.push_str(&after_sv[digits_end + 1..]);
                continue;
            }
        }
        out.push_str(tok);
    }
    out
}

/// Extracts the canonical primary accession from a FASTA identifier token (e.g. `sp|Q8GRN0|FLZ13_ARATH`
/// -> `Q8GRN0`, `Q9ZV48/1-862` -> `Q9ZV48`, `P04637.2` -> `P04637`).
#[inline]
#[must_use]
pub fn extract_canonical_query_accession(header: &str) -> Option<&str> {
    let tok = header
        .trim()
        .trim_start_matches('>')
        .split_whitespace()
        .next()
        .filter(|s| !s.is_empty())?;
    let core = if let Some((db, rest)) = tok.split_once('|')
        && matches!(
            db,
            "sp" | "tr" | "SP" | "TR" | "ref" | "gb" | "emb" | "dbj" | "pdb"
        ) {
        rest.split('|').next().unwrap_or(tok)
    } else {
        tok
    };
    let no_span = core.split('/').next().unwrap_or(core);
    let stem = no_span.split('.').next().unwrap_or(no_span);
    (!stem.is_empty()).then_some(stem)
}

/// Resolves a FASTA header token against [`pvault_storage::metadata::MetadataIndex`] by probing
/// the raw identifier token first, then the canonical decomposed accession (`sp|ACC|ENTRY` -> `ACC`),
/// and finally `UniRef100_{ACC}` / `UniRef90_{ACC}` representative keys.
#[must_use]
pub fn lookup_header_accession_seq_id(
    meta: &pvault_storage::metadata::MetadataIndex,
    header: &str,
) -> Option<SeqId> {
    let first_tok = header
        .trim()
        .trim_start_matches('>')
        .split_whitespace()
        .next()
        .filter(|s| !s.is_empty())?;
    if let Some(sid) = meta.lookup_accession(first_tok) {
        return Some(sid);
    }
    let acc = extract_canonical_query_accession(first_tok)?;
    if acc != first_tok
        && let Some(sid) = meta.lookup_accession(acc)
    {
        return Some(sid);
    }
    for prefix in ["UniRef100_", "UniRef90_", "UniRef50_"] {
        let candidate = format!("{prefix}{acc}");
        if let Some(sid) = meta.lookup_accession(&candidate) {
            return Some(sid);
        }
    }
    None
}

fn push_parsed_chain(
    chains: &mut Vec<ParsedFastaChain>,
    header: &str,
    raw_header: &str,
    raw_seq: &str,
    total_residues: &mut usize,
) -> anyhow::Result<()> {
    if chains.len() >= MAX_COLABFOLD_CHAINS {
        anyhow::bail!("Query chain count exceeds maximum ({MAX_COLABFOLD_CHAINS})");
    }
    // Strip trailing stop codon marker(s) (`*`) and trailing whitespace while rejecting internal `*`.
    let trimmed_seq = raw_seq.trim_end_matches(|c: char| c.is_ascii_whitespace() || c == '*');
    let mut residues = Vec::with_capacity(trimmed_seq.len());
    for b in trimmed_seq.bytes() {
        if b.is_ascii_whitespace() || b == b'-' || b == b'.' {
            continue;
        }
        let res = Residue::from_ascii(b)
            .ok_or_else(|| anyhow::anyhow!("Invalid amino acid character '{}'", b as char))?;
        residues.push(res);
    }
    if residues.is_empty() {
        anyhow::bail!("Chain '{header}' contains zero canonical amino acid residues");
    }
    *total_residues = total_residues.saturating_add(residues.len());
    if *total_residues > MAX_COLABFOLD_QUERY_RESIDUES {
        anyhow::bail!(
            "Total query length ({total_residues}) exceeds maximum ({MAX_COLABFOLD_QUERY_RESIDUES})"
        );
    }
    let chain_id = u16::try_from(chains.len()).unwrap_or(0);
    let clean_header = if header.is_empty() {
        format!("{}", 101 + usize::from(chain_id))
    } else {
        header.to_owned()
    };
    let full_header = if raw_header.is_empty() {
        clean_header.clone()
    } else {
        raw_header.to_owned()
    };
    chains.push(ParsedFastaChain {
        chain_id,
        header: clean_header,
        raw_header: full_header,
        residues,
        termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
    });
    Ok(())
}
