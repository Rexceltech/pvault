//! CLI subcommand handler for `pvault score-variants` (`RM-181`, `INV-PVVEP05-LANDSCAPE-API-1`).
//!
//! Supports missense substitutions, unbounded multi-mutants (exact Potts `(h_i, J_ij)` + Hopfield),
//! in-frame deletions/insertions, nonsense truncations (`Q150*`), and `L > 2048` giant chains across
//! CSV, TSV, JSON, fail-closed HGVS-only protein VCF, and inline variant lists.

use super::{open_companion_p3d, open_vault_service_with_models};
use crate::{CliModelOverrides, CliScoreVariantsFormat, ScoreVariantsArgs};
use pvault_audit::vep_landscape::{
    VepDriverContext, VepLandscapeDriver, VepScoreVariantsResponseDto, VepScoredVariantDto,
    VepTargetInput,
};
use pvault_query::service::{
    MappedPvvepModel, PVAULT_VEP_MODEL_ENV, TopoLoadPolicy, VepLoadPolicy,
    canonical_vep_probe_paths, resolve_vep_bundle_with_env_and_probe_paths,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(crate) fn cmd_score_variants(
    args: &ScoreVariantsArgs,
    overrides: CliModelOverrides<'_>,
) -> anyhow::Result<()> {
    let report = run_score_variants_cli(args, overrides)?;
    let rendered = format_score_variants_output(&report, args.format)?;
    if let Some(ref out_path) = args.output {
        std::fs::write(out_path, rendered.as_bytes())?;
    } else {
        print!("{rendered}");
    }
    Ok(())
}

pub(crate) fn run_score_variants_cli(
    args: &ScoreVariantsArgs,
    overrides: CliModelOverrides<'_>,
) -> anyhow::Result<VepScoreVariantsResponseDto> {
    let variants = load_cli_variants(&args.variants)?;
    let eff_p3d = args.p3d.as_deref().or(overrides.p3d);
    let eff_vep = args.vep_model.as_deref().or(overrides.vep_model);
    let eff_overrides = CliModelOverrides {
        p3d: eff_p3d,
        vep_model: eff_vep,
        topo_model: overrides.topo_model,
    };

    let target_buf = load_cli_target_buffer(&args.target)?;
    let target = target_buf.as_input(args.pdb_chain.as_deref());

    if let Some(ref vault_path) = args.vault {
        let service = open_vault_service_with_models(
            vault_path,
            eff_overrides,
            VepLoadPolicy::FailClosed,
            TopoLoadPolicy::AllowMissingByFlag,
        )?;
        let ctx = VepDriverContext::from_service(&service)?;
        return VepLandscapeDriver::score_variants_batch(&ctx, target, &variants, None);
    }

    let vep_model = load_standalone_vep_model(eff_vep, eff_p3d, "score-variants")?;
    let p3d_reader = if let Some(p3d_path) = eff_p3d {
        let storage = LocalP3dMmapStorage::open(p3d_path)?;
        Some(Arc::new(StructureVaultReader::open(storage)?))
    } else {
        open_companion_p3d(Path::new("."), None)?
    };
    let ctx = VepDriverContext::<LocalMmapStorage>::standalone(vep_model.as_ref(), p3d_reader);
    VepLandscapeDriver::score_variants_batch(&ctx, target, &variants, None)
}

pub(super) fn load_standalone_vep_model(
    explicit_vep: Option<&Path>,
    p3d_path: Option<&Path>,
    command_name: &str,
) -> anyhow::Result<Arc<MappedPvvepModel>> {
    if let Some(path) = explicit_vep {
        return Ok(Arc::new(MappedPvvepModel::open(path)?));
    }
    let env_val = std::env::var(PVAULT_VEP_MODEL_ENV).ok();
    let mut probe_dirs: Vec<PathBuf> = vec![PathBuf::from(".")];
    if let Some(parent) = p3d_path.and_then(Path::parent)
        && !parent.as_os_str().is_empty()
    {
        probe_dirs.push(parent.to_path_buf());
    }
    let probe_paths = canonical_vep_probe_paths(&probe_dirs);
    let env_path = env_val.as_deref().map(Path::new);
    let bundle = resolve_vep_bundle_with_env_and_probe_paths(
        None,
        env_path,
        VepLoadPolicy::FailClosed,
        &probe_paths,
    )?;
    bundle.model.ok_or_else(|| {
        anyhow::anyhow!(
            "{command_name} requires a validated PVVEP08 model; pass --vep-model or set {PVAULT_VEP_MODEL_ENV}"
        )
    })
}

pub(super) enum OwnedCliTarget {
    Accession(String),
    SequenceOrFasta(String),
    InlineStructure(String),
}

impl OwnedCliTarget {
    pub(super) fn as_input<'a>(&'a self, pdb_chain: Option<&'a str>) -> VepTargetInput<'a> {
        match self {
            Self::Accession(s) => VepTargetInput::Accession(s),
            Self::SequenceOrFasta(s) => VepTargetInput::SequenceOrFasta(s),
            Self::InlineStructure(s) => VepTargetInput::InlineStructure {
                text: s,
                chain: pdb_chain,
            },
        }
    }
}

pub(super) fn load_cli_target_buffer(
    target: &crate::CliScoreVariantsTarget,
) -> anyhow::Result<OwnedCliTarget> {
    if let Some(ref acc) = target.accession {
        return Ok(OwnedCliTarget::Accession(acc.trim().to_owned()));
    }
    if let Some(ref seq) = target.seq {
        return Ok(OwnedCliTarget::SequenceOrFasta(seq.clone()));
    }
    if let Some(ref fasta_path) = target.fasta {
        let text = std::fs::read_to_string(fasta_path)?;
        return Ok(OwnedCliTarget::SequenceOrFasta(text));
    }
    if let Some(ref pdb_path) = target.pdb {
        let loaded = pvault_query::service::read_local_structure_file_bounded(
            &pdb_path.display().to_string(),
        )?;
        return Ok(OwnedCliTarget::InlineStructure(loaded.text));
    }
    anyhow::bail!("Specify one of --accession, --seq, --fasta, or --pdb")
}

// =============================================================================
// Variant Input Loader (Inline, CSV, TSV, JSON, Fail-Closed HGVS-Only VCF)
// =============================================================================

/// Loads variant specifications from a file path (`.json`, `.vcf`, `.csv`, `.tsv`, or plain text)
/// or an inline comma/semicolon/newline-delimited string.
pub(crate) fn load_cli_variants(raw: &str) -> anyhow::Result<Vec<String>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("--variants must not be empty");
    }
    let as_path = Path::new(trimmed);
    if as_path.is_file() {
        let text = std::fs::read_to_string(as_path)?;
        let ext = as_path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        return match ext.as_deref() {
            Some("json") => parse_json_variants(&text),
            Some("vcf") => parse_hgvs_only_vcf_variants(&text),
            Some("tsv") => parse_delimited_variants(&text, '\t'),
            Some("csv") => parse_delimited_variants(&text, ','),
            _ => parse_plain_or_delimited_variants(&text),
        };
    }
    parse_inline_variants(trimmed)
}

fn parse_inline_variants(raw: &str) -> anyhow::Result<Vec<String>> {
    let out: Vec<String> = raw
        .split([',', ';', '\n', '\r'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if out.is_empty() {
        anyhow::bail!("No variant specifications found in --variants '{raw}'");
    }
    Ok(out)
}

fn parse_json_variants(text: &str) -> anyhow::Result<Vec<String>> {
    let val: serde_json::Value = serde_json::from_str(text)?;
    let arr = if let Some(a) = val.as_array() {
        a
    } else if let Some(a) = val.get("variants").and_then(serde_json::Value::as_array) {
        a
    } else {
        anyhow::bail!(
            "JSON variants file must be a JSON array of strings/objects or an object with a 'variants' array"
        );
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        if let Some(s) = item.as_str() {
            let t = s.trim();
            if !t.is_empty() {
                out.push(t.to_owned());
            }
        } else if let Some(obj) = item.as_object() {
            let spec = obj
                .get("variant")
                .or_else(|| obj.get("mutant"))
                .or_else(|| obj.get("spec"))
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "JSON variant object at index {idx} is missing a non-empty 'variant'/'mutant'/'spec' string"
                    )
                })?;
            let label = obj
                .get("label")
                .or_else(|| obj.get("id"))
                .or_else(|| obj.get("name"))
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if let Some(lbl) = label {
                out.push(format!("{lbl}={spec}"));
            } else {
                out.push(spec.to_owned());
            }
        } else {
            anyhow::bail!("Unsupported JSON variant entry at index {idx}");
        }
    }
    if out.is_empty() {
        anyhow::bail!("JSON variants file contains zero variants");
    }
    Ok(out)
}

fn parse_plain_or_delimited_variants(text: &str) -> anyhow::Result<Vec<String>> {
    let first_data = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'));
    if let Some(line) = first_data {
        if line.contains('\t') {
            return parse_delimited_variants(text, '\t');
        }
        if line.contains(',') {
            return parse_delimited_variants(text, ',');
        }
    }
    let out: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_owned)
        .collect();
    if out.is_empty() {
        anyhow::bail!("Variants file contains zero variants");
    }
    Ok(out)
}

fn split_delimited_row(line: &str, delim: char) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"' && cur.is_empty() {
            in_quotes = true;
        } else if ch == delim {
            fields.push(cur.trim().to_owned());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    fields.push(cur.trim().to_owned());
    fields
}

fn parse_delimited_variants(text: &str, delim: char) -> anyhow::Result<Vec<String>> {
    let mut lines = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .peekable();
    let Some(first) = lines.peek().copied() else {
        anyhow::bail!("Delimited variants file is empty");
    };
    let header_cols = split_delimited_row(first, delim);
    let spec_col_named = header_cols.iter().position(|c| {
        let lc = c.to_ascii_lowercase();
        matches!(
            lc.as_str(),
            "variant" | "mutant" | "mutation" | "spec" | "hgvsp"
        )
    });
    let label_col_named = header_cols.iter().position(|c| {
        let lc = c.to_ascii_lowercase();
        matches!(lc.as_str(), "label" | "id" | "name")
    });
    let (spec_idx, label_idx) = if let Some(sc) = spec_col_named {
        let _ = lines.next();
        (sc, label_col_named.filter(|&l| l != sc))
    } else {
        (0, None)
    };

    let mut out = Vec::new();
    for line in lines {
        let cols = split_delimited_row(line, delim);
        let Some(raw_spec) = cols.get(spec_idx).map(String::as_str).map(str::trim) else {
            continue;
        };
        if raw_spec.is_empty() {
            continue;
        }
        let spec = if raw_spec.starts_with("p.") {
            hgvsp_to_canonical_spec(raw_spec)?
        } else {
            raw_spec.to_owned()
        };
        if let Some(lbl_i) = label_idx
            && let Some(lbl) = cols
                .get(lbl_i)
                .map(String::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            out.push(format!("{lbl}={spec}"));
        } else {
            out.push(spec);
        }
    }
    if out.is_empty() {
        anyhow::bail!("No variants found in delimited variants file");
    }
    Ok(out)
}

/// Fail-closed HGVS-only protein VCF parser: extracts protein variants strictly from `INFO`
/// `HGVSp=`, Ensembl VEP `CSQ=` (`p.*`), or `SnpEff` `ANN=` (`p.*`). Strictly rejects unannotated
/// genomic DNA VCF rows so raw genomic `POS`/`REF`/`ALT` bases (`A/C/G/T`) never silently alias
/// protein amino acids (`Ala/Cys/Gly/Thr`).
pub(crate) fn parse_hgvs_only_vcf_variants(text: &str) -> anyhow::Result<Vec<String>> {
    let mut out = Vec::new();
    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 8 {
            anyhow::bail!(
                "VCF line {} has {} columns (< 8 required); supply a valid VCF with INFO HGVSp/CSQ/ANN protein annotations",
                line_no + 1,
                cols.len()
            );
        }
        let id_col = cols[2].trim();
        let info_col = cols[7].trim();
        let Some(hgvsp) = extract_hgvsp_from_vcf_info(info_col) else {
            anyhow::bail!(
                "VCF line {} lacks protein-level HGVS annotation in INFO (expected HGVSp=, VEP CSQ= with 'p.', or SnpEff ANN= with 'p.'); refusing to interpret raw genomic DNA POS/REF/ALT ({}:{}>{}) as protein amino acids",
                line_no + 1,
                cols[1],
                cols[3],
                cols[4]
            );
        };
        let canonical = hgvsp_to_canonical_spec(&hgvsp).map_err(|e| {
            anyhow::anyhow!(
                "VCF line {} invalid protein HGVS '{}' in INFO: {e}",
                line_no + 1,
                hgvsp
            )
        })?;
        if !id_col.is_empty() && id_col != "." {
            out.push(format!("{id_col}={canonical}"));
        } else {
            out.push(canonical);
        }
    }
    if out.is_empty() {
        anyhow::bail!("VCF file contains zero variant records");
    }
    Ok(out)
}

fn extract_hgvsp_from_vcf_info(info: &str) -> Option<String> {
    for field in info.split(';') {
        if let Some(val) = field.strip_prefix("HGVSp=") {
            for candidate in val.split(',') {
                if let Some(p_tok) = extract_p_token(candidate) {
                    return Some(p_tok);
                }
            }
        }
        if let Some(val) = field
            .strip_prefix("CSQ=")
            .or_else(|| field.strip_prefix("ANN="))
        {
            for transcript in val.split(',') {
                for sub in transcript.split('|') {
                    if let Some(p_tok) = extract_p_token(sub) {
                        return Some(p_tok);
                    }
                }
            }
        }
    }
    None
}

fn extract_p_token(raw: &str) -> Option<String> {
    let cleaned = raw.trim().replace("%3D", "=").replace("%2A", "*");
    if let Some(idx) = cleaned.find("p.") {
        let token = cleaned[idx..].trim();
        if token.len() > 2 {
            return Some(token.to_owned());
        }
    }
    None
}

fn aa3_to_aa1(code: &str) -> Option<char> {
    match code {
        "Ala" | "ALA" => Some('A'),
        "Cys" | "CYS" => Some('C'),
        "Asp" | "ASP" => Some('D'),
        "Glu" | "GLU" => Some('E'),
        "Phe" | "PHE" => Some('F'),
        "Gly" | "GLY" => Some('G'),
        "His" | "HIS" => Some('H'),
        "Ile" | "ILE" => Some('I'),
        "Lys" | "LYS" => Some('K'),
        "Leu" | "LEU" => Some('L'),
        "Met" | "MET" => Some('M'),
        "Asn" | "ASN" => Some('N'),
        "Pro" | "PRO" => Some('P'),
        "Gln" | "GLN" => Some('Q'),
        "Arg" | "ARG" => Some('R'),
        "Ser" | "SER" => Some('S'),
        "Thr" | "THR" => Some('T'),
        "Val" | "VAL" => Some('V'),
        "Trp" | "TRP" => Some('W'),
        "Tyr" | "TYR" => Some('Y'),
        "Ter" | "TER" => Some('*'),
        _ => None,
    }
}

fn parse_hgvs_aa_and_pos(s: &str) -> anyhow::Result<(char, u16)> {
    if !s.is_ascii() {
        anyhow::bail!("Malformed non-ASCII HGVS protein residue coordinate '{s}'");
    }
    let bytes = s.as_bytes();
    if bytes.len() >= 4
        && let Some(aa1) = aa3_to_aa1(&s[..3])
        && let Ok(pos) = s[3..].parse::<u16>()
        && pos > 0
    {
        return Ok((aa1, pos));
    }
    if bytes.len() >= 2
        && bytes[0].is_ascii_alphabetic()
        && let Ok(pos) = s[1..].parse::<u16>()
        && pos > 0
    {
        return Ok(((bytes[0] as char).to_ascii_uppercase(), pos));
    }
    anyhow::bail!("Malformed HGVS protein residue coordinate '{s}'")
}

fn parse_hgvs_aa_seq(s: &str) -> anyhow::Result<String> {
    if s.is_empty() {
        anyhow::bail!("Empty HGVS inserted amino-acid sequence");
    }
    if s.len().is_multiple_of(3) {
        let mut decoded = String::with_capacity(s.len() / 3);
        let mut all_aa3 = true;
        for chunk in s.as_bytes().as_chunks::<3>().0 {
            let chunk_str = std::str::from_utf8(chunk).unwrap_or("");
            if let Some(c) = aa3_to_aa1(chunk_str)
                && c != '*'
            {
                decoded.push(c);
            } else {
                all_aa3 = false;
                break;
            }
        }
        if all_aa3 {
            return Ok(decoded);
        }
    }
    if s.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Ok(s.to_ascii_uppercase());
    }
    anyhow::bail!("Malformed HGVS amino-acid sequence '{s}'")
}

/// Converts a protein-level HGVS string (`p.Arg175His`, `p.Gln150Ter`, `p.Gln150*`,
/// `p.Phe508del`, `p.Glu54_Gly56del`, `p.Ser54_Gly55insGlyGly`) into canonical `mutation_spec`.
pub(crate) fn hgvsp_to_canonical_spec(raw: &str) -> anyhow::Result<String> {
    if !raw.is_ascii() {
        anyhow::bail!("HGVS protein annotation '{raw}' contains non-ASCII characters");
    }
    let body = raw
        .trim()
        .strip_prefix("p.")
        .ok_or_else(|| anyhow::anyhow!("HGVS protein annotation must start with 'p.'"))?
        .trim_matches(|c| c == '(' || c == ')');

    if let Some(stem) = body.strip_suffix("del") {
        if let Some((left, right)) = stem.split_once('_') {
            let (_, s1) = parse_hgvs_aa_and_pos(left)?;
            let (_, e1) = parse_hgvs_aa_and_pos(right)?;
            return Ok(format!("del{s1}-{e1}"));
        }
        let (_, pos) = parse_hgvs_aa_and_pos(stem)?;
        return Ok(format!("del{pos}-{pos}"));
    }

    if let Some((coords, ins_raw)) = body.split_once("ins")
        && !coords.contains("del")
    {
        let (left, _) = coords.split_once('_').ok_or_else(|| {
            anyhow::anyhow!("HGVS insertion '{raw}' requires flanking positions 'X1_Y2ins...'")
        })?;
        let (_, s1) = parse_hgvs_aa_and_pos(left)?;
        let ins_aa = parse_hgvs_aa_seq(ins_raw)?;
        return Ok(format!("ins{s1}_{ins_aa}"));
    }

    // Substitution or nonsense truncation (`p.Arg175His`, `p.R175H`, `p.Gln150Ter`, `p.Gln150*`).
    if let Some(stem) = body.strip_suffix('*') {
        let (wt, pos) = parse_hgvs_aa_and_pos(stem)?;
        return Ok(format!("{wt}{pos}*"));
    }
    if body.len() >= 7
        && let Some(alt) = aa3_to_aa1(&body[body.len() - 3..])
    {
        let (wt, pos) = parse_hgvs_aa_and_pos(&body[..body.len() - 3])?;
        if alt == '*' {
            return Ok(format!("{wt}{pos}*"));
        }
        return Ok(format!("{wt}{pos}{alt}"));
    }
    if body.len() >= 3
        && let Some(last) = body.chars().last()
        && last.is_ascii_alphabetic()
    {
        let (wt, pos) = parse_hgvs_aa_and_pos(&body[..body.len() - 1])?;
        return Ok(format!("{wt}{pos}{}", last.to_ascii_uppercase()));
    }
    anyhow::bail!("Unsupported protein HGVS annotation '{raw}'")
}

// =============================================================================
// Output Rendering (Table, JSON, CSV)
// =============================================================================

pub(crate) fn format_score_variants_output(
    report: &VepScoreVariantsResponseDto,
    fmt: CliScoreVariantsFormat,
) -> anyhow::Result<String> {
    match fmt {
        CliScoreVariantsFormat::Json => Ok(format!("{}\n", serde_json::to_string_pretty(report)?)),
        CliScoreVariantsFormat::Csv => Ok(render_csv(report)),
        CliScoreVariantsFormat::Table => Ok(render_table(report)),
    }
}

fn fmt_opt_f32(v: Option<f32>) -> String {
    v.map_or_else(String::new, |x| format!("{x:.4}"))
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_owned()
    }
}

fn format_lock_hits_compact(v: &VepScoredVariantDto) -> String {
    v.lock_hits
        .iter()
        .map(|h| {
            if h.start == h.end {
                format!("{}{}", h.wt_aa.unwrap_or('X'), h.start)
            } else {
                format!("{}..={}", h.start, h.end)
            }
        })
        .collect::<Vec<_>>()
        .join(";")
}

fn render_csv(report: &VepScoreVariantsResponseDto) -> String {
    let mut out = String::from(
        "index,label,raw_spec,variant_kind,status,total_delta_e,additive_delta_e,epistatic_delta_e,struct3d_delta_e,evo_delta_e,lock_hits,error\n",
    );
    for v in &report.variants {
        let kind = serde_json::to_value(v.variant_kind)
            .ok()
            .and_then(|j| j.as_str().map(str::to_owned))
            .unwrap_or_else(|| format!("{:?}", v.variant_kind));
        let status = serde_json::to_value(v.status)
            .ok()
            .and_then(|j| j.as_str().map(str::to_owned))
            .unwrap_or_else(|| format!("{:?}", v.status));
        let locks = format_lock_hits_compact(v);
        let err = v.error.as_deref().unwrap_or("");
        let _ = writeln!(
            out,
            "{},{},{},{},{},{},{},{},{},{},{},{}",
            v.index,
            csv_escape(&v.label),
            csv_escape(&v.raw_spec),
            kind,
            status,
            fmt_opt_f32(v.total_delta_e),
            fmt_opt_f32(v.additive_delta_e),
            fmt_opt_f32(v.epistatic_delta_e),
            fmt_opt_f32(v.struct3d_delta_e),
            fmt_opt_f32(v.evo_delta_e),
            csv_escape(&locks),
            csv_escape(err),
        );
    }
    out
}

fn render_table(report: &VepScoreVariantsResponseDto) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Target: {} ({} aa) | Regime: {:?} | Unit: {} | Scored: {}/{} | Giant-Windowed: {}",
        report.target_label,
        report.seq_len,
        report.regime,
        report.score_unit,
        report.scored_count,
        report.variants.len(),
        report.windowed_giant_chain
    );
    let _ = writeln!(
        out,
        "{:<16} {:<15} {:<18} {:>10} {:>10} {:>10} {:>10} {:>10}  LOCKS / NOTE",
        "LABEL", "KIND", "STATUS", "TOTAL", "ADDITIVE", "EPISTATIC", "3D", "EVO"
    );
    for v in &report.variants {
        let locks = format_lock_hits_compact(v);
        let note = match (locks.is_empty(), v.error.as_deref()) {
            (false, Some(e)) => format!("locks=[{locks}] {e}"),
            (false, None) => format!("locks=[{locks}]"),
            (true, Some(e)) => e.to_owned(),
            (true, None) => "-".to_owned(),
        };
        let _ = writeln!(
            out,
            "{:<16} {:<15} {:<18} {:>10} {:>10} {:>10} {:>10} {:>10}  {note}",
            v.label,
            format!("{:?}", v.variant_kind),
            format!("{:?}", v.status),
            v.total_delta_e
                .map_or_else(|| "-".to_owned(), |x| format!("{x:+.4}")),
            v.additive_delta_e
                .map_or_else(|| "-".to_owned(), |x| format!("{x:+.4}")),
            v.epistatic_delta_e
                .map_or_else(|| "-".to_owned(), |x| format!("{x:+.4}")),
            v.struct3d_delta_e
                .map_or_else(|| "-".to_owned(), |x| format!("{x:+.4}")),
            v.evo_delta_e
                .map_or_else(|| "-".to_owned(), |x| format!("{x:+.4}")),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vcf_parser_extracts_hgvsp_and_fails_closed_on_unannotated_genomic_dna() {
        let annotated = "\
##fileformat=VCFv4.2
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO
chr17\t7675088\trs28934576\tC\tT\t.\tPASS\tHGVSp=p.Arg175His
chr17\t7675100\t.\tG\tA\t.\tPASS\tCSQ=A|stop_gained|HIGH|TP53|ENSG00000141510|Transcript|ENST00000269305|protein_coding|5/11||c.448C>T|p.Gln150Ter
chr7\t117559590\tCFTR_DEL\tATCT\tA\t.\tPASS\tANN=A|inframe_deletion|MODERATE|CFTR|ENSG00000001626|transcript|ENST00000003084|protein_coding|11/27|c.1521_1523delCTT|p.Phe508del
chr7\t117559600\tINS1\tA\tAGGGGGG\t.\tPASS\tHGVSp=p.Ser54_Gly55insGlyGly
";
        let parsed = parse_hgvs_only_vcf_variants(annotated).expect("annotated VCF");
        assert_eq!(
            parsed,
            vec![
                "rs28934576=R175H",
                "Q150*",
                "CFTR_DEL=del508-508",
                "INS1=ins54_GG",
            ]
        );

        let unannotated_dna = "\
##fileformat=VCFv4.2
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO
chr17\t7675088\trs28934576\tA\tG\t.\tPASS\tDP=50;AF=0.01
";
        let err = parse_hgvs_only_vcf_variants(unannotated_dna)
            .expect_err("unannotated genomic DNA VCF must fail closed");
        let msg = err.to_string();
        assert!(
            msg.contains("HGVSp") && msg.contains("genomic DNA"),
            "msg={msg}"
        );
    }

    #[test]
    fn csv_tsv_json_and_inline_variant_loaders_parse_cleanly() {
        assert_eq!(
            parse_inline_variants("A45V, A45V:K112E; del54-56").expect("inline"),
            vec!["A45V", "A45V:K112E", "del54-56"]
        );
        let csv = "label,variant\nV1,A45V\nV2,p.Arg175His\n";
        assert_eq!(
            parse_delimited_variants(csv, ',').expect("csv"),
            vec!["V1=A45V", "V2=R175H"]
        );
        let tsv = "id\tmutant\nM1\tins54_GG\nM2\tQ150*\n";
        assert_eq!(
            parse_delimited_variants(tsv, '\t').expect("tsv"),
            vec!["M1=ins54_GG", "M2=Q150*"]
        );
        let json = r#"[{"label": "J1", "variant": "A45V"}, "del10-12"]"#;
        assert_eq!(
            parse_json_variants(json).expect("json"),
            vec!["J1=A45V", "del10-12"]
        );
    }

    #[test]
    fn hgvsp_rejects_non_ascii_utf8_without_panicking() {
        for bad in ["p.Arg175–His", "p.Å175H", "p.Arg175Hisé", "p.Phe508–del"] {
            assert!(
                hgvsp_to_canonical_spec(bad).is_err(),
                "expected Err for non-ASCII HGVS input '{bad}'"
            );
        }
    }
}
