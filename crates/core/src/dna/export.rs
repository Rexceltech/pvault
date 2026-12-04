//! Pure-Rust Zero-Dependency Synthesis DNA Exporters: FASTA (`.fna`), Benchling / `SnapGene`
//! `GenBank` (`.gb`), and Gene-Synthesis Order-Ready CSV (`.csv`) (`pvault_core::dna::export`).

use super::codon_tables::DnaCodonHost;
use super::transl_tables::DnaTranslTable;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

/// Optional `GenBank` `misc_feature` annotation span (1-based inclusive nucleotide coordinates).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct GenBankFeatureAnnotation {
    pub label: String,
    /// `GenBank` feature key (e.g. `"misc_feature"`, `"sig_peptide"`, `"mat_peptide"`).
    pub feature_key: String,
    pub start_bp1: u32,
    pub end_bp1: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Cohesive export descriptor for `.fna`, `.gb`, and `.csv` rendering.
#[derive(Clone, Debug)]
pub struct DnaExportRecord<'a> {
    pub name: &'a str,
    pub dna: &'a str,
    pub protein_translation: &'a str,
    pub host: DnaCodonHost,
    pub transl_table: DnaTranslTable,
    pub cai: f32,
    pub gc_pct: f32,
    pub synthesis_ready: bool,
    pub features: &'a [GenBankFeatureAnnotation],
}

/// Sanitizes a `GenBank` qualifier string value by stripping control chars, newlines, and `"`
/// (`INV-DNA-WEB-SECURITY-6`).
#[must_use]
fn sanitize_gb_qualifier(raw: &str, max_len: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_len));
    for ch in raw.chars() {
        if out.len() >= max_len {
            break;
        }
        if ch.is_control() || ch == '"' {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        "CONSTRUCT".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Sanitizes a `GenBank` `LOCUS` token strictly to `1..=16` ASCII `[A-Za-z0-9_]` characters.
#[must_use]
fn sanitize_gb_locus(raw: &str) -> String {
    let mut out = String::with_capacity(16);
    for ch in raw.chars() {
        if out.len() >= 16 {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else if ch == '-' || ch == ' ' {
            out.push('_');
        }
    }
    if out.is_empty() {
        "PVAULT_CDS".to_owned()
    } else {
        out
    }
}

/// Escapes an RFC 4180 CSV cell and neutralizes spreadsheet formula injection
/// (`=`, `+`, `-`, `@`, `\t`, `\r` prefixed with `'`; `INV-DNA-WEB-SECURITY-6`).
#[must_use]
pub fn escape_csv_cell_safe(raw: &str) -> String {
    let sanitized = raw.replace(['\r', '\n'], " ");
    let formula_safe = if sanitized
        .as_bytes()
        .first()
        .is_some_and(|b| matches!(b, b'=' | b'+' | b'-' | b'@' | b'\t' | b'\r'))
    {
        format!("'{sanitized}")
    } else {
        sanitized
    };
    if formula_safe.contains([',', '"']) {
        format!("\"{}\"", formula_safe.replace('"', "\"\""))
    } else {
        formula_safe
    }
}

/// Formats one or more DNA records as 80-column wrapped FASTA (`.fna`).
#[must_use]
pub fn format_dna_fasta(records: &[DnaExportRecord<'_>]) -> String {
    let mut out = String::new();
    for rec in records {
        let safe_name = sanitize_gb_qualifier(rec.name, 128);
        let _ = writeln!(
            out,
            ">{safe_name} | host={} | CAI={:.3} | GC={:.1}% | len={}bp | ready={}",
            rec.host.as_str(),
            rec.cai,
            rec.gc_pct,
            rec.dna.len(),
            rec.synthesis_ready
        );
        for chunk in rec.dna.as_bytes().chunks(80) {
            if let Ok(line) = core::str::from_utf8(chunk) {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    out
}

/// Formats a single DNA record as a Benchling / `SnapGene`-compatible `GenBank` flat file (`.gb`).
#[must_use]
pub fn format_dna_genbank(rec: &DnaExportRecord<'_>) -> String {
    let locus = sanitize_gb_locus(rec.name);
    let len_bp = rec.dna.len();
    let safe_def = sanitize_gb_qualifier(rec.name, 120);
    let mut out = String::with_capacity(len_bp + len_bp / 4 + 1024);

    let _ = writeln!(
        out,
        "LOCUS       {locus:<16} {len_bp:>7} bp    DNA     linear   SYN 01-JAN-2026"
    );
    let _ = writeln!(
        out,
        "DEFINITION  {safe_def} (codon-optimized for {}, CAI={:.3}, GC={:.1}%).",
        rec.host.display_label(),
        rec.cai,
        rec.gc_pct
    );
    let _ = writeln!(out, "ACCESSION   {locus}");
    let _ = writeln!(out, "VERSION     {locus}.1");
    let _ = writeln!(out, "KEYWORDS    codon_optimized; pvault.");
    let _ = writeln!(out, "SOURCE      synthetic DNA construct");
    let _ = writeln!(out, "  ORGANISM  synthetic construct");
    let _ = writeln!(out, "FEATURES             Location/Qualifiers");

    if len_bp > 0 {
        let _ = writeln!(out, "     CDS             1..{len_bp}");
        let _ = writeln!(out, "                     /label=\"{safe_def}\"");
        let _ = writeln!(out, "                     /codon_start=1");
        let _ = writeln!(
            out,
            "                     /transl_table={}",
            rec.transl_table.ncbi_id()
        );
        if !rec.protein_translation.is_empty() {
            let safe_prot = sanitize_gb_translation(rec.protein_translation);
            if !safe_prot.is_empty() {
                write_wrapped_gb_qualifier(&mut out, "translation", &safe_prot);
            }
        }
    }

    for feat in rec.features {
        if feat.start_bp1 == 0
            || feat.end_bp1 < feat.start_bp1
            || usize::try_from(feat.end_bp1).unwrap_or(usize::MAX) > len_bp
        {
            continue;
        }
        let key = sanitize_feature_key(&feat.feature_key);
        let label = sanitize_gb_qualifier(&feat.label, 96);
        let _ = writeln!(out, "     {key:<15} {}..{}", feat.start_bp1, feat.end_bp1);
        let _ = writeln!(out, "                     /label=\"{label}\"");
        if let Some(note) = feat.note.as_deref() {
            let safe_note = sanitize_gb_qualifier(note, 180);
            let _ = writeln!(out, "                     /note=\"{safe_note}\"");
        }
    }

    out.push_str("ORIGIN\n");
    let lower_dna: Vec<u8> = rec.dna.bytes().map(|b| b.to_ascii_lowercase()).collect();
    for (line_idx, chunk60) in lower_dna.chunks(60).enumerate() {
        let base_num = line_idx * 60 + 1;
        let _ = write!(out, "{base_num:>9}");
        for block10 in chunk60.chunks(10) {
            out.push(' ');
            if let Ok(s) = core::str::from_utf8(block10) {
                out.push_str(s);
            }
        }
        out.push('\n');
    }
    out.push_str("//\n");
    out
}

/// Formats one or more DNA records as a gene-synthesis order-ready CSV table (`.csv`).
#[must_use]
pub fn format_dna_order_csv(records: &[DnaExportRecord<'_>]) -> String {
    let mut out = String::from("Name,Sequence,Length_bp,Host,CAI,GC_pct,Synthesis_Ready\n");
    for rec in records {
        let _ = writeln!(
            out,
            "{},{},{},{},{:.3},{:.1},{}",
            escape_csv_cell_safe(rec.name),
            escape_csv_cell_safe(rec.dna),
            rec.dna.len(),
            escape_csv_cell_safe(rec.host.as_str()),
            rec.cai,
            rec.gc_pct,
            if rec.synthesis_ready { "true" } else { "false" }
        );
    }
    out
}

fn sanitize_feature_key(raw: &str) -> &str {
    match raw.trim() {
        "CDS" | "sig_peptide" | "mat_peptide" | "misc_feature" | "primer_bind" | "variation" => {
            raw.trim()
        }
        _ => "misc_feature",
    }
}

fn sanitize_gb_translation(raw: &str) -> String {
    raw.chars()
        .filter(|&c| c.is_ascii_graphic() && c != '"')
        .collect()
}

fn write_wrapped_gb_qualifier(out: &mut String, key: &str, value: &str) {
    let prefix = format!("                     /{key}=\"");
    let first_room = 80usize.saturating_sub(prefix.len());
    let chars: Vec<char> = value.chars().collect();
    if chars.len() <= first_room.saturating_sub(1) {
        let _ = writeln!(out, "{prefix}{value}\"");
        return;
    }
    let split = first_room.min(chars.len().saturating_sub(1));
    let head: String = chars[..split].iter().collect();
    let _ = writeln!(out, "{prefix}{head}");
    let mut offset = split;
    while offset < chars.len() {
        let end = (offset + 58).min(chars.len());
        let chunk: String = chars[offset..end].iter().collect();
        if end == chars.len() {
            let _ = writeln!(out, "                     {chunk}\"");
        } else {
            let _ = writeln!(out, "                     {chunk}");
        }
        offset = end;
    }
}
