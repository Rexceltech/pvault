//! Standalone `pvault topo` Drop-In 4-in-1 `PVTOPO05` CLI (`SignalP 6` + `TargetP 2` +
//! `DeepTMHMM` + `DeepLoc 2.1`, `RM-199`, `INV-TOPO-STANDALONE-SURFACE-1`).
//!
//! Supports 100% vault-free 1D inference, automatic `1D+MSA` / `1D+3D` / `1D+MSA+3D` upgrades when
//! `--vault` and/or `--p3d` are provided, bounded $O(\text{chunk\_size})$ streaming over arbitrary
//! FASTA files or `stdin` (`-`), Rayon multi-core batch parallelism with deterministic input-order
//! output, atomic sibling-temp `--output` writes, and clean `BrokenPipe` stdout handling.

use crate::{CliModelOverrides, CliTopoFormat, CliTopoLineage, CliTopoMode, TopoArgs};
use anyhow::Context as _;
use pvault_query::service::{
    CLI_TOPO_CHUNK_MAX_RESIDUES, CLI_TOPO_CHUNK_MAX_SEQS, MappedPvTopoModel, TopoFastaChunkReader,
    TopoInferenceMode, TopoInputRecord, TopoLineageInput, TopoLoadPolicy, TopoModelDescriptor,
    TopoPredictContext, TopoRecordPredictionDto, TopoRecordStatusDto, TopoSpanDto,
    TopoVaultSearchPolicy, predict_pvtopo_records, resolve_topo_bundle_for_base_dirs,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use pvault_storage::taxonomy::TaxPvtaxView;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Cursor, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

const TSV_HEADER: &str = "id\tseq_len\tstatus\teffective_regime\teffective_lineage\tprimary_class\tclass_confidence\tsorting_signal\tcleavage_end\talpha_tm_count\talpha_tm_spans\tbeta_omp_count\tbeta_omp_spans\ttop_compartments\tmembrane_association\tmembrane_association_prob\n";

/// RAII sibling temporary file guard ensuring `--output <path>` is never left truncated or corrupt
/// on mid-stream validation or I/O errors (`INV-4`).
struct AtomicOutputGuard {
    temp_path: PathBuf,
    target_path: PathBuf,
    committed: bool,
}

impl AtomicOutputGuard {
    fn create(target: &Path) -> anyhow::Result<(Self, File)> {
        let parent = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if !parent.exists() {
            fs::create_dir_all(parent).with_context(|| {
                format!("Failed to create parent directory '{}'", parent.display())
            })?;
        }
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let file_name = format!(".pvault-topo-{pid}-{nanos}.tmp");
        let temp_path = parent.join(file_name);
        let file = File::create(&temp_path).with_context(|| {
            format!(
                "Failed to create temporary output file '{}'",
                temp_path.display()
            )
        })?;
        Ok((
            Self {
                temp_path,
                target_path: target.to_path_buf(),
                committed: false,
            },
            file,
        ))
    }

    fn commit(mut self) -> anyhow::Result<()> {
        fs::rename(&self.temp_path, &self.target_path).with_context(|| {
            format!(
                "Failed to atomically rename '{}' -> '{}'",
                self.temp_path.display(),
                self.target_path.display()
            )
        })?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for AtomicOutputGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.temp_path);
        }
    }
}

fn is_broken_pipe(err: &io::Error) -> bool {
    err.kind() == ErrorKind::BrokenPipe
}

fn write_all_or_pipe<W: Write>(
    w: &mut W,
    bytes: &[u8],
    allow_broken_pipe: bool,
) -> io::Result<bool> {
    match w.write_all(bytes) {
        Ok(()) => Ok(false),
        Err(e) if allow_broken_pipe && is_broken_pipe(&e) => Ok(true),
        Err(e) => Err(e),
    }
}

fn format_spans_tsv(spans: &[TopoSpanDto]) -> String {
    if spans.is_empty() {
        return "-".to_owned();
    }
    let mut out = String::new();
    for (idx, s) in spans.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let dir = match s.orientation {
            pvault_query::service::TopoCrossingOrientationDto::InToOut => "in->out",
            pvault_query::service::TopoCrossingOrientationDto::OutToIn => "out->in",
        };
        let _ = write!(out, "{}-{}({dir})", s.start_1based, s.end_1based);
    }
    out
}

fn format_tsv_row(rec: &TopoRecordPredictionDto) -> String {
    let mut line = String::with_capacity(192);
    let regime = rec.effective_regime.map_or("-", |r| r.as_str());
    let lineage = rec.effective_lineage.as_str();
    let pclass = rec.primary_class.map_or("-", |c| c.display_label());
    let conf = rec
        .class_confidence
        .map_or_else(|| "-".to_owned(), |v| format!("{v:.3}"));
    let (sig_kind, sig_cs) = match rec.sorting_signal {
        Some(s) => (s.kind.display_label(), s.cleavage_end.to_string()),
        None => ("-", "-".to_owned()),
    };
    let alpha_spans = format_spans_tsv(&rec.alpha_tm_spans);
    let beta_spans = format_spans_tsv(&rec.beta_omp_spans);
    let (top_locs, mem_kind, mem_prob) = match rec.subcellular_localization {
        Some(ref loc) => {
            let mut comps = String::new();
            for (idx, c) in loc.top_compartments.iter().enumerate() {
                if idx > 0 {
                    comps.push(',');
                }
                let _ = write!(comps, "{}:{:.3}", c.compartment.as_str(), c.probability);
            }
            if comps.is_empty() {
                comps.push('-');
            }
            (
                comps,
                loc.primary_membrane_association.as_str(),
                format!("{:.3}", loc.primary_membrane_association_probability),
            )
        }
        None => ("-".to_owned(), "-", "-".to_owned()),
    };
    let _ = writeln!(
        line,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        rec.id,
        rec.seq_len,
        rec.status.as_str(),
        regime,
        lineage,
        pclass,
        conf,
        sig_kind,
        sig_cs,
        rec.alpha_tm_spans.len(),
        alpha_spans,
        rec.beta_omp_spans.len(),
        beta_spans,
        top_locs,
        mem_kind,
        mem_prob,
    );
    line
}

fn format_3line_record(input: &TopoInputRecord, rec: &TopoRecordPredictionDto) -> String {
    let mut out = String::with_capacity(input.sequence.len() * 2 + rec.id.len() + 32);
    let class_tag = match rec.status {
        TopoRecordStatusDto::Ok => rec.primary_class.map_or("Unknown", |c| c.display_label()),
        TopoRecordStatusDto::SkippedTooShort => "skipped_too_short",
    };
    let _ = writeln!(out, ">{} | {class_tag}", rec.id);
    let _ = writeln!(out, "{}", input.sequence);
    if let Some(ref topo) = rec.topology_3line {
        let _ = writeln!(out, "{topo}");
    } else {
        for _ in 0..input.sequence.len() {
            out.push('-');
        }
        out.push('\n');
    }
    out
}

/// Streaming writer supporting `tsv`, `3line`, and $O(\text{chunk\_size})$ streaming `json`
/// emitting a valid [`pvault_query::service::TopoPredictResponseDto`] JSON envelope.
struct StreamingTopoWriter<W: Write> {
    writer: BufWriter<W>,
    format: CliTopoFormat,
    allow_broken_pipe: bool,
    emitted_records: usize,
    predicted_records: usize,
    skipped_records: usize,
    pipe_closed: bool,
}

impl<W: Write> StreamingTopoWriter<W> {
    fn start(
        inner: W,
        format: CliTopoFormat,
        allow_broken_pipe: bool,
        model_desc: &TopoModelDescriptor,
        requested_mode: TopoInferenceMode,
        requested_lineage: TopoLineageInput,
    ) -> anyhow::Result<Self> {
        let mut s = Self {
            writer: BufWriter::with_capacity(64 * 1024, inner),
            format,
            allow_broken_pipe,
            emitted_records: 0,
            predicted_records: 0,
            skipped_records: 0,
            pipe_closed: false,
        };
        match format {
            CliTopoFormat::Tsv => {
                if write_all_or_pipe(&mut s.writer, TSV_HEADER.as_bytes(), allow_broken_pipe)? {
                    s.pipe_closed = true;
                }
            }
            CliTopoFormat::ThreeLine => {}
            CliTopoFormat::Json => {
                let model_json = serde_json::to_string(model_desc)?;
                let mode_json = serde_json::to_string(&requested_mode)?;
                let lin_json = serde_json::to_string(&requested_lineage)?;
                let prefix = format!(
                    "{{\"model\":{model_json},\"requested_mode\":{mode_json},\"requested_lineage\":{lin_json},\"records\":["
                );
                if write_all_or_pipe(&mut s.writer, prefix.as_bytes(), allow_broken_pipe)? {
                    s.pipe_closed = true;
                }
            }
        }
        Ok(s)
    }

    fn write_chunk(
        &mut self,
        inputs: &[TopoInputRecord],
        preds: &[TopoRecordPredictionDto],
    ) -> anyhow::Result<bool> {
        if self.pipe_closed {
            return Ok(true);
        }
        for (inp, rec) in inputs.iter().zip(preds.iter()) {
            match rec.status {
                TopoRecordStatusDto::Ok => self.predicted_records += 1,
                TopoRecordStatusDto::SkippedTooShort => self.skipped_records += 1,
            }
            let closed = match self.format {
                CliTopoFormat::Tsv => {
                    let row = format_tsv_row(rec);
                    write_all_or_pipe(&mut self.writer, row.as_bytes(), self.allow_broken_pipe)?
                }
                CliTopoFormat::ThreeLine => {
                    let block = format_3line_record(inp, rec);
                    write_all_or_pipe(&mut self.writer, block.as_bytes(), self.allow_broken_pipe)?
                }
                CliTopoFormat::Json => {
                    let sep = if self.emitted_records > 0 { "," } else { "" };
                    let rec_json = serde_json::to_string(rec)?;
                    let chunk_str = format!("{sep}{rec_json}");
                    write_all_or_pipe(
                        &mut self.writer,
                        chunk_str.as_bytes(),
                        self.allow_broken_pipe,
                    )?
                }
            };
            self.emitted_records += 1;
            if closed {
                self.pipe_closed = true;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn finish(mut self) -> anyhow::Result<()> {
        if !self.pipe_closed && self.format == CliTopoFormat::Json {
            let suffix = format!(
                "],\"total_records\":{},\"predicted_records\":{},\"skipped_records\":{}}}\n",
                self.emitted_records, self.predicted_records, self.skipped_records
            );
            if write_all_or_pipe(&mut self.writer, suffix.as_bytes(), self.allow_broken_pipe)? {
                self.pipe_closed = true;
            }
        }
        if !self.pipe_closed {
            match self.writer.flush() {
                Ok(()) => {}
                Err(e) if self.allow_broken_pipe && is_broken_pipe(&e) => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }
}

fn collect_topo_probe_base_dirs(
    vault_path: Option<&Path>,
    p3d_path: Option<&Path>,
    tax_path: Option<&Path>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_parent = |p: Option<&Path>| {
        if let Some(path) = p
            && let Some(parent) = path.parent().filter(|d| !d.as_os_str().is_empty())
        {
            dirs.push(parent.to_path_buf());
        }
    };
    push_parent(vault_path);
    push_parent(p3d_path);
    push_parent(tax_path);
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.clone());
        dirs.push(cwd.join("data"));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        dirs.push(exe_dir.to_path_buf());
        if let Some(root) = exe_dir.parent() {
            dirs.push(root.join("data"));
        }
    }
    if dirs.is_empty() {
        dirs.push(PathBuf::from("."));
    }
    dirs
}

fn resolve_cli_topo_model(
    explicit_topo_model: Option<&Path>,
    vault_path: Option<&Path>,
    p3d_path: Option<&Path>,
    tax_path: Option<&Path>,
) -> anyhow::Result<Arc<MappedPvTopoModel>> {
    let base_dirs = collect_topo_probe_base_dirs(vault_path, p3d_path, tax_path);
    let bundle = resolve_topo_bundle_for_base_dirs(
        &base_dirs,
        explicit_topo_model,
        TopoLoadPolicy::FailClosed,
    )?;
    bundle.model.ok_or_else(|| {
        anyhow::anyhow!(
            "PVTOPO05 model is required for `pvault topo` (status: {:?})",
            bundle.status
        )
    })
}

fn open_topo_input_reader(args: &TopoArgs) -> anyhow::Result<Box<dyn BufRead>> {
    let source_count = usize::from(args.input.is_some())
        + usize::from(args.fasta.is_some())
        + usize::from(args.seq.is_some());
    if source_count > 1 {
        anyhow::bail!(
            "Specify only one sequence source among positional <INPUT>, --fasta <PATH>, and --seq <AA>"
        );
    }
    if let Some(ref seq) = args.seq {
        let trimmed = seq.trim();
        if trimmed.is_empty() {
            anyhow::bail!("--seq must not be empty");
        }
        let fasta_payload = if trimmed.starts_with('>') {
            format!("{trimmed}\n")
        } else {
            format!(">query_1\n{trimmed}\n")
        };
        return Ok(Box::new(Cursor::new(fasta_payload.into_bytes())));
    }
    let path_opt = args.fasta.as_deref().or(args.input.as_deref());
    match path_opt {
        Some(p) if p.as_os_str() == "-" => {
            Ok(Box::new(BufReader::with_capacity(64 * 1024, io::stdin())))
        }
        Some(p) => {
            let file = File::open(p)
                .with_context(|| format!("Failed to open FASTA input '{}'", p.display()))?;
            Ok(Box::new(BufReader::with_capacity(64 * 1024, file)))
        }
        None => Ok(Box::new(BufReader::with_capacity(64 * 1024, io::stdin()))),
    }
}

fn resolve_effective_format(args: &TopoArgs) -> CliTopoFormat {
    if args.json {
        CliTopoFormat::Json
    } else {
        args.format
    }
}

fn map_cli_mode(mode: CliTopoMode) -> TopoInferenceMode {
    match mode {
        CliTopoMode::Auto => TopoInferenceMode::Auto,
        CliTopoMode::Seq1d => TopoInferenceMode::Seq1d,
        CliTopoMode::Msa => TopoInferenceMode::Msa,
        CliTopoMode::Trimodal => TopoInferenceMode::Trimodal,
    }
}

fn map_cli_lineage(lineage: CliTopoLineage) -> TopoLineageInput {
    match lineage {
        CliTopoLineage::Auto => TopoLineageInput::Auto,
        CliTopoLineage::Unknown => TopoLineageInput::Unknown,
        CliTopoLineage::Euk => TopoLineageInput::EukNonPlastid,
        CliTopoLineage::Plant => TopoLineageInput::EukPlastid,
        CliTopoLineage::GramNeg => TopoLineageInput::BacGramNeg,
        CliTopoLineage::GramPos => TopoLineageInput::BacGramPos,
        CliTopoLineage::Archaea => TopoLineageInput::Arc,
    }
}

fn stream_predict_into_writer<R: BufRead, W: Write>(
    reader: R,
    writer: W,
    allow_broken_pipe: bool,
    format: CliTopoFormat,
    ctx: &TopoPredictContext<'_, LocalMmapStorage>,
) -> anyhow::Result<usize> {
    ctx.validate_modality()?;
    let mut chunk_reader =
        TopoFastaChunkReader::new(reader, CLI_TOPO_CHUNK_MAX_SEQS, CLI_TOPO_CHUNK_MAX_RESIDUES);
    let first_chunk = chunk_reader.next_chunk()?;
    if first_chunk.is_empty() {
        anyhow::bail!("Input contains zero amino-acid sequences");
    }

    let model_desc = ctx.model.descriptor();
    let mut out = StreamingTopoWriter::start(
        writer,
        format,
        allow_broken_pipe,
        &model_desc,
        ctx.mode,
        ctx.lineage,
    )?;

    let mut total_emitted = 0usize;
    let mut current_chunk = first_chunk;
    while !current_chunk.is_empty() {
        let preds = predict_pvtopo_records(ctx, &current_chunk)?;
        total_emitted += preds.len();
        let pipe_closed = out.write_chunk(&current_chunk, &preds)?;
        if pipe_closed {
            break;
        }
        current_chunk = chunk_reader.next_chunk()?;
    }
    out.finish()?;
    Ok(total_emitted)
}

/// Executes `pvault topo` (`INV-TOPO-STANDALONE-SURFACE-1`).
pub(crate) fn cmd_topo(
    args: &TopoArgs,
    model_overrides: CliModelOverrides<'_>,
) -> anyhow::Result<()> {
    let mode = map_cli_mode(args.mode);
    let lineage = map_cli_lineage(args.lineage);
    let format = resolve_effective_format(args);

    let vault_reader = match args.vault.as_deref() {
        Some(vp) => {
            let storage = LocalMmapStorage::open(vp)
                .with_context(|| format!("Failed to open .pvault '{}'", vp.display()))?;
            let r = VaultReader::open(storage)
                .with_context(|| format!("Failed to parse .pvault '{}'", vp.display()))?;
            Some(r)
        }
        None => None,
    };

    let p3d_reader = match model_overrides.p3d {
        Some(pp) => {
            let storage = LocalP3dMmapStorage::open(pp)
                .with_context(|| format!("Failed to open .p3d '{}'", pp.display()))?;
            let r = StructureVaultReader::open(storage)
                .with_context(|| format!("Failed to parse .p3d '{}'", pp.display()))?;
            Some(r)
        }
        None => None,
    };

    let tax_view = match args.tax.as_deref() {
        Some(tp) => {
            let tv = TaxPvtaxView::open(
                tp,
                pvault_storage::format::IntegrityPolicy::HeaderOnlyFastOpen,
            )
            .with_context(|| format!("Failed to open tax.pvtax '{}'", tp.display()))?;
            Some(tv)
        }
        None => None,
    };

    let model = resolve_cli_topo_model(
        model_overrides.topo_model,
        args.vault.as_deref(),
        model_overrides.p3d,
        args.tax.as_deref(),
    )?;

    let ctx = TopoPredictContext {
        model: model.as_ref(),
        reader: vault_reader.as_ref(),
        p3d: p3d_reader.as_ref(),
        tax_view: tax_view.as_ref(),
        universe_mask: None,
        mode,
        vault_search_policy: TopoVaultSearchPolicy::AllowFullVaultSearch,
        lineage,
        include_3line: true,
    };
    ctx.validate_modality()?;

    let input_reader = open_topo_input_reader(args)?;

    if let Some(ref output_path) = args.output {
        let (guard, file) = AtomicOutputGuard::create(output_path)?;
        stream_predict_into_writer(input_reader, file, false, format, &ctx)?;
        guard.commit()?;
    } else {
        let stdout = io::stdout();
        let locked = stdout.lock();
        stream_predict_into_writer(input_reader, locked, true, format, &ctx)?;
    }

    Ok(())
}

/// In-memory helper exercised by unit tests verifying TSV, `.3line`, and streaming JSON outputs.
#[cfg(test)]
pub(crate) fn run_topo_in_memory(
    fasta: &str,
    model: &MappedPvTopoModel,
    format: CliTopoFormat,
    mode: TopoInferenceMode,
    lineage: TopoLineageInput,
) -> anyhow::Result<String> {
    let _parsed = pvault_query::service::parse_topo_fasta_records(fasta)?;
    let ctx: TopoPredictContext<'_, LocalMmapStorage> = TopoPredictContext {
        model,
        reader: None,
        p3d: None,
        tax_view: None,
        universe_mask: None,
        mode,
        vault_search_policy: TopoVaultSearchPolicy::AllowFullVaultSearch,
        lineage,
        include_3line: true,
    };
    let mut buf = Vec::new();
    stream_predict_into_writer(Cursor::new(fasta.as_bytes()), &mut buf, false, format, &ctx)?;
    Ok(String::from_utf8(buf)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::biophysics::pvtopo::build_synthetic_pvtopo05_buf;
    use pvault_query::service::TopoPredictResponseDto;

    fn make_synthetic_model(dir: &Path) -> MappedPvTopoModel {
        let path = dir.join("pvtopo05_5fold.pvtopo");
        let buf = build_synthetic_pvtopo05_buf(2, 32, 2, &[1, 2], [1.0; 4])
            .expect("build synthetic pvtopo");
        fs::write(&path, buf.as_bytes()).expect("write synthetic pvtopo");
        MappedPvTopoModel::open(&path).expect("open synthetic pvtopo")
    }

    #[test]
    fn topo_cli_formats_tsv_3line_and_streaming_json_roundtrip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = make_synthetic_model(dir.path());
        let fasta = "\
>short_one
MKTLLLTLVV
>long_one OX=9606
MKTLLLTLVVVTIVCLDLGYADEFGHIJKLMNPQRSTVWYADEFGHIJKLMNPQRSTVWY
";

        let tsv = run_topo_in_memory(
            fasta,
            &model,
            CliTopoFormat::Tsv,
            TopoInferenceMode::Auto,
            TopoLineageInput::Auto,
        )
        .expect("tsv");
        let lines: Vec<&str> = tsv.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with("id\tseq_len\tstatus\t"));
        assert!(lines[1].starts_with("short_one\t10\tskipped_too_short\t"));
        assert!(
            lines[2].starts_with("long_one\t60\tok\t1d\t"),
            "unexpected row: {}",
            lines[2]
        );

        let three = run_topo_in_memory(
            fasta,
            &model,
            CliTopoFormat::ThreeLine,
            TopoInferenceMode::Seq1d,
            TopoLineageInput::EukNonPlastid,
        )
        .expect("3line");
        let tlines: Vec<&str> = three.lines().collect();
        assert_eq!(tlines.len(), 6);
        assert_eq!(tlines[0], ">short_one | skipped_too_short");
        assert_eq!(tlines[2], "----------");
        assert!(tlines[3].starts_with(">long_one | "));
        assert_eq!(tlines[4].len(), tlines[5].len());

        let json_str = run_topo_in_memory(
            fasta,
            &model,
            CliTopoFormat::Json,
            TopoInferenceMode::Auto,
            TopoLineageInput::Auto,
        )
        .expect("json");
        let decoded: TopoPredictResponseDto = serde_json::from_str(&json_str)
            .expect("streaming json parses into TopoPredictResponseDto");
        assert_eq!(decoded.total_records, 2);
        assert_eq!(decoded.predicted_records, 1);
        assert_eq!(decoded.skipped_records, 1);
        assert_eq!(decoded.records[0].id, "short_one");
        assert_eq!(decoded.records[1].id, "long_one");
    }

    #[test]
    fn topo_cli_atomic_output_rolls_back_on_midstream_parse_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = make_synthetic_model(dir.path());
        let out_path = dir.path().join("results.tsv");

        let bad_fasta = "\
>ok_seq
MKTLLLTLVVVTIVCLDLGYADEFGHIJKLMNPQRSTVWY
>bad_seq
MKTLL12345INVALID
";
        let ctx: TopoPredictContext<'_, LocalMmapStorage> = TopoPredictContext::vault_free(&model);
        let (guard, file) = AtomicOutputGuard::create(&out_path).expect("create temp");
        let temp_path = guard.temp_path.clone();
        let res = stream_predict_into_writer(
            Cursor::new(bad_fasta.as_bytes()),
            file,
            false,
            CliTopoFormat::Tsv,
            &ctx,
        );
        assert!(res.is_err(), "mid-stream invalid AA must fail closed");
        drop(guard);
        assert!(
            !out_path.exists(),
            "target output file must never be created on error"
        );
        assert!(
            !temp_path.exists(),
            "temp sibling file must be cleaned up on drop"
        );
    }
}
