//! Declarative `pvault query` CLI Subcommand Handler (`commands/query.rs`).
//!
//! Executes `FROM <vault|v1 UNION v2|structures> [WHERE ...] [GROUP BY cluster] [ORDER BY ...]
//! [LIMIT ...] [OFFSET ...] [PRECISION QUANTIZED|EXACT] [SELECT ...]` across JSON, TSV, and FASTA
//! outputs, supporting opt-in `--histograms`, single-pass summary-free bounded exports (`<= 5,000`
//! default / up to `u16::MAX` ordinal or `MAX_SORT_WINDOW` ranked), and true chunked `--all`
//! streaming with atomic `.tmp_<filename>.<pid>` + `rename` staging and clean stdout `BrokenPipe`
//! handling.

use super::open_vault_service;
use crate::{CliOutputFormat, QueryArgs};
use pvault_core::types::{P3dChainId, SeqId};
use pvault_query::dsl::{
    DEFAULT_FILTER_PAGE_LIMIT, ExplainExecutionMode, FilterBiophysicsMode, FilterDescriptionPolicy,
    FilterFloatPrecision, FilterHistogramPolicy, FilterPageRequest, FilterRecordProjection,
    FilterSortOrder, FilteredClusterRecordDto, FilteredSeqRecordDto, MAX_EXPORT_ROWS,
    MAX_FILTER_PAGE_LIMIT, MAX_SORT_WINDOW, QueryFromTarget, QuerySelectSpec, QueryStatement,
    SelectColumn,
};
use pvault_query::service::{
    ClusterPageMaterializeOpts, FederatedClusterFilterPageRequest, MetadataFilterReport,
    MetadataFilterSpec, QueryClustersReportDto, QueryStatementExecOptions, QueryStatementOutcome,
    QueryStructureChainDto, QueryStructuresReportDto, QueryVaultsReportDto,
    StructureChainHydration, TaxonCountDto, VaultCatalog, VaultGroup, VaultService,
    encode_cluster_centroid_fasta, eval_p3d_chain_filter_expr_with_precision,
    execute_structures_query_statement, format_projected_cluster_tsv_cell,
    format_projected_structure_tsv_cell, format_projected_vault_tsv_cell,
    materialize_structure_chain_dto_with_hydration, parse_select_columns, project_cluster_records,
    project_structure_chains, project_vault_records, select_sorted_p3d_chain_ids,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const CLI_STREAM_CHUNK_SIZE: u16 = 500;
const CLI_SINK_BUF_BYTES: usize = 256 * 1024;

#[inline]
const fn max_sort_window_u16() -> u16 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "MAX_SORT_WINDOW (50_000) fits in u16"
    )]
    {
        MAX_SORT_WINDOW as u16
    }
}

#[inline]
const fn max_export_default_u16() -> u16 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "MAX_EXPORT_ROWS (5_000) fits in u16"
    )]
    {
        MAX_EXPORT_ROWS as u16
    }
}

#[inline]
const fn is_export_format(format: CliOutputFormat) -> bool {
    matches!(
        format,
        CliOutputFormat::Tsv
            | CliOutputFormat::BlastM8
            | CliOutputFormat::Fasta
            | CliOutputFormat::A3m
    )
}

#[inline]
const fn is_tsv_format(format: CliOutputFormat) -> bool {
    matches!(format, CliOutputFormat::Tsv | CliOutputFormat::BlastM8)
}

#[inline]
fn description_policy_for_select(select: &QuerySelectSpec) -> FilterDescriptionPolicy {
    match select {
        QuerySelectSpec::All => FilterDescriptionPolicy::IncludeDescription,
        QuerySelectSpec::Columns(_) => {
            if select.needs_description() {
                FilterDescriptionPolicy::IncludeDescription
            } else {
                FilterDescriptionPolicy::SkipDescription
            }
        }
    }
}

#[inline]
fn select_cols_slice(select: &QuerySelectSpec) -> Option<&[SelectColumn]> {
    match select {
        QuerySelectSpec::All => None,
        QuerySelectSpec::Columns(cols) => Some(cols.as_slice()),
    }
}

/// Streaming output sink supporting both stdout (`BrokenPipe`-safe) and atomic same-directory
/// `.tmp_<filename>.<pid>` + `rename` staging with RAII cleanup on error.
enum CliQuerySink {
    Stdout(BufWriter<std::io::StdoutLock<'static>>),
    AtomicFile {
        writer: Option<BufWriter<File>>,
        tmp_path: PathBuf,
        final_path: PathBuf,
        committed: bool,
    },
}

impl CliQuerySink {
    fn open(output: Option<&Path>) -> anyhow::Result<Self> {
        let Some(path) = output else {
            return Ok(Self::Stdout(BufWriter::with_capacity(
                CLI_SINK_BUF_BYTES,
                std::io::stdout().lock(),
            )));
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("query.out");
        let tmp_path = path.with_file_name(format!(".tmp_{fname}.{}", std::process::id()));
        let file = File::create(&tmp_path)?;
        Ok(Self::AtomicFile {
            writer: Some(BufWriter::with_capacity(CLI_SINK_BUF_BYTES, file)),
            tmp_path,
            final_path: path.to_path_buf(),
            committed: false,
        })
    }

    /// Writes `bytes` to the sink. Returns `Ok(false)` when stdout hits `BrokenPipe`.
    fn write_bytes(&mut self, bytes: &[u8]) -> anyhow::Result<bool> {
        let res = match self {
            Self::Stdout(w) => w.write_all(bytes),
            Self::AtomicFile { writer, .. } => {
                if let Some(w) = writer.as_mut() {
                    w.write_all(bytes)
                } else {
                    Ok(())
                }
            }
        };
        match res {
            Ok(()) => Ok(true),
            Err(e)
                if matches!(self, Self::Stdout(_))
                    && e.kind() == std::io::ErrorKind::BrokenPipe =>
            {
                Ok(false)
            }
            Err(e) => Err(e.into()),
        }
    }

    fn write_str(&mut self, s: &str) -> anyhow::Result<bool> {
        self.write_bytes(s.as_bytes())
    }

    fn finish(mut self) -> anyhow::Result<()> {
        match &mut self {
            Self::Stdout(w) => match w.flush() {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
                Err(e) => Err(e.into()),
            },
            Self::AtomicFile {
                writer,
                tmp_path,
                final_path,
                committed,
            } => {
                if let Some(mut w) = writer.take() {
                    w.flush()?;
                }
                std::fs::rename(&*tmp_path, &*final_path)?;
                *committed = true;
                Ok(())
            }
        }
    }
}

impl Drop for CliQuerySink {
    fn drop(&mut self) {
        if let Self::AtomicFile {
            writer,
            tmp_path,
            committed,
            ..
        } = self
            && !*committed
        {
            let _ = writer.take();
            let _ = std::fs::remove_file(&*tmp_path);
        }
    }
}

pub(crate) fn validate_ranked_all_window(
    matched_count: u64,
    sort_label: &str,
    entity_plural: &str,
) -> anyhow::Result<()> {
    if matched_count > MAX_SORT_WINDOW {
        anyhow::bail!(
            "--all with ranked ORDER BY '{sort_label}' matched {matched_count} {entity_plural}, exceeding MAX_SORT_WINDOW ({MAX_SORT_WINDOW}); refine your WHERE predicate, add LIMIT, or use an ordinal sort (seq_id_asc / seq_id_desc / cluster_id_asc) for unbounded streaming"
        );
    }
    Ok(())
}

fn collect_cli_query_vault_paths(args: &QueryArgs) -> anyhow::Result<Vec<PathBuf>> {
    let mut paths = args.vault.clone();
    if let Some(ref dir) = args.data_dir {
        let mut discovered: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_file()
                && path.extension().and_then(|e| e.to_str()) == Some("pvault")
                && !paths.contains(&path)
            {
                discovered.push(path);
            }
        }
        discovered.sort();
        paths.extend(discovered);
    }
    Ok(paths)
}

fn resolve_cli_query_p3d(
    args: &QueryArgs,
    vault_paths: &[PathBuf],
    explicit_p3d: Option<&Path>,
) -> anyhow::Result<Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>> {
    if let Some(p) = explicit_p3d {
        return Ok(Some(Arc::new(StructureVaultReader::open_path(p)?)));
    }
    if let Some(ref dir) = args.data_dir {
        let cand = dir.join("structures.p3d");
        if cand.is_file() {
            return Ok(Some(Arc::new(StructureVaultReader::open_path(&cand)?)));
        }
    }
    for vp in vault_paths {
        if let Some(parent) = vp.parent() {
            let cand = parent.join("structures.p3d");
            if cand.is_file() {
                return Ok(Some(Arc::new(StructureVaultReader::open_path(&cand)?)));
            }
        }
    }
    Ok(None)
}

fn build_cli_catalog(
    vault_paths: &[PathBuf],
    explicit_p3d: Option<&Path>,
) -> anyhow::Result<VaultCatalog<LocalMmapStorage>> {
    let first_stem = vault_paths[0]
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("default")
        .to_owned();
    let first_svc = open_vault_service(&vault_paths[0], explicit_p3d)?;
    let mut catalog = VaultCatalog::new(first_stem.clone(), first_svc.clone());
    catalog.insert_named_vault(first_stem, first_svc);
    for vp in &vault_paths[1..] {
        let stem = vp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("vault")
            .to_owned();
        let svc = open_vault_service(vp, explicit_p3d)?;
        catalog.insert_named_vault(stem, svc);
    }
    Ok(catalog)
}

fn write_explain_json(
    output: Option<&Path>,
    target: &str,
    statement: &str,
    plan: &pvault_query::dsl::QueryExplainPlanDto,
) -> anyhow::Result<()> {
    let mut bytes = serde_json::to_vec_pretty(&serde_json::json!({
        "kind": "explain",
        "target": target,
        "query": statement,
        "explain": true,
        "plan": plan,
    }))?;
    bytes.push(b'\n');
    let mut sink = CliQuerySink::open(output)?;
    let _ = sink.write_bytes(&bytes)?;
    sink.finish()
}

fn write_structure_tsv_header(
    sink: &mut CliQuerySink,
    cols: Option<&[SelectColumn]>,
) -> anyhow::Result<bool> {
    if let Some(cols) = cols {
        let header: Vec<&str> = cols.iter().map(|c| c.as_str()).collect();
        sink.write_str(&format!("{}\n", header.join("\t")))
    } else {
        sink.write_str("chain_id\taccession\tsource\tlicense\ttax_id\tspan_len\tconf_count\tmean_plddt\tmean_b_factor\tresolution_angstroms\tdescription\n")
    }
}

fn write_structure_tsv_row(
    sink: &mut CliQuerySink,
    ch: &QueryStructureChainDto,
    cols: Option<&[SelectColumn]>,
    seq: Option<&str>,
) -> anyhow::Result<bool> {
    if let Some(cols) = cols {
        let row: Vec<String> = cols
            .iter()
            .map(|&c| format_projected_structure_tsv_cell(ch, c, seq))
            .collect();
        return sink.write_str(&format!("{}\n", row.join("\t")));
    }
    let line = format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
        ch.chain_id,
        ch.accession,
        ch.source,
        ch.license,
        ch.tax_id.map_or_else(String::new, |v| v.to_string()),
        ch.span_len,
        ch.conf_count,
        ch.mean_plddt.map_or_else(String::new, |v| v.to_string()),
        ch.mean_b_factor
            .map_or_else(String::new, |v| format!("{v:.2}")),
        ch.resolution_angstroms
            .map_or_else(String::new, |v| format!("{v:.2}")),
        ch.description.replace(['\t', '\n', '\r'], " "),
    );
    sink.write_str(&line)
}

fn decode_p3d_chain_seq(p3d: &StructureVaultReader<LocalP3dMmapStorage>, chain_id: u32) -> String {
    SeqId::new(chain_id)
        .and_then(|sid| p3d.companion_p1d().decode_sequence(sid).ok())
        .map(|rs| {
            rs.into_iter()
                .map(|r| char::from(r.to_ascii_upper()))
                .collect()
        })
        .unwrap_or_default()
}

fn write_structure_fasta_row(
    sink: &mut CliQuerySink,
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    ch: &QueryStructureChainDto,
) -> anyhow::Result<bool> {
    let seq = decode_p3d_chain_seq(p3d, ch.chain_id);
    sink.write_str(&format!(
        ">{} {} chain_id={} source={} len={}\n{seq}\n",
        ch.accession, ch.description, ch.chain_id, ch.source, ch.span_len
    ))
}

fn write_bounded_structures_report(
    args: &QueryArgs,
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    rep: &QueryStructuresReportDto,
) -> anyhow::Result<()> {
    let parsed_cols = rep
        .selected_columns
        .as_deref()
        .map(parse_select_columns)
        .transpose()?;
    let mut sink = CliQuerySink::open(args.output.as_deref())?;
    match args.format {
        CliOutputFormat::Json => {
            let chains_val = if let Some(ref cols) = parsed_cols {
                serde_json::to_value(project_structure_chains(
                    &rep.chains,
                    cols,
                    rep.sequences.as_deref(),
                    None,
                ))?
            } else {
                serde_json::to_value(&rep.chains)?
            };
            let mut val = serde_json::json!({
                "kind": "structures",
                "target": rep.target,
                "query": args.statement.trim(),
                "matched_chain_count": rep.matched_chain_count,
                "offset": rep.offset,
                "limit": rep.limit,
                "returned_count": rep.chains.len(),
                "sort": rep.sort,
                "float_precision": rep.float_precision.as_str(),
                "has_more": rep.has_more,
                "chains": chains_val,
            });
            if let Some(ref cols) = rep.selected_columns {
                val["selected_columns"] = serde_json::json!(cols);
            }
            let mut bytes = serde_json::to_vec_pretty(&val)?;
            bytes.push(b'\n');
            let _ = sink.write_bytes(&bytes)?;
        }
        CliOutputFormat::Tsv | CliOutputFormat::BlastM8 => {
            if !write_structure_tsv_header(&mut sink, parsed_cols.as_deref())? {
                return sink.finish();
            }
            for (i, ch) in rep.chains.iter().enumerate() {
                let seq = rep
                    .sequences
                    .as_deref()
                    .and_then(|s| s.get(i))
                    .map(String::as_str);
                if !write_structure_tsv_row(&mut sink, ch, parsed_cols.as_deref(), seq)? {
                    break;
                }
            }
        }
        CliOutputFormat::Fasta | CliOutputFormat::A3m => {
            for ch in &rep.chains {
                if !write_structure_fasta_row(&mut sink, p3d, ch)? {
                    break;
                }
            }
        }
    }
    sink.finish()
}

fn write_streamed_structure_chunk(
    sink: &mut CliQuerySink,
    format: CliOutputFormat,
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    dtos: &[QueryStructureChainDto],
    cols: Option<&[SelectColumn]>,
    seqs: Option<&[String]>,
    first: &mut bool,
) -> anyhow::Result<bool> {
    match format {
        CliOutputFormat::Json => {
            let items: Vec<serde_json::Value> = if let Some(c) = cols {
                project_structure_chains(dtos, c, seqs, None)
                    .into_iter()
                    .map(serde_json::to_value)
                    .collect::<Result<_, _>>()?
            } else {
                dtos.iter()
                    .map(serde_json::to_value)
                    .collect::<Result<_, _>>()?
            };
            for item in items {
                if !*first && !sink.write_str(",")? {
                    return Ok(false);
                }
                *first = false;
                if !sink.write_str(&serde_json::to_string(&item)?)? {
                    return Ok(false);
                }
            }
        }
        CliOutputFormat::Tsv | CliOutputFormat::BlastM8 => {
            for (i, ch) in dtos.iter().enumerate() {
                let seq = seqs.and_then(|s| s.get(i)).map(String::as_str);
                if !write_structure_tsv_row(sink, ch, cols, seq)? {
                    return Ok(false);
                }
            }
        }
        CliOutputFormat::Fasta | CliOutputFormat::A3m => {
            for ch in dtos {
                if !write_structure_fasta_row(sink, p3d, ch)? {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

fn stream_all_structures_query(
    args: &QueryArgs,
    stmt: &QueryStatement,
    p3d: &Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    rel_refs: &[&VaultService<LocalMmapStorage>],
) -> anyhow::Result<()> {
    let fp = stmt.float_precision.unwrap_or_default();
    let offset = stmt.offset.unwrap_or(0);
    let sort_chain = stmt.sequence_sort_chain();
    let chain_bm = eval_p3d_chain_filter_expr_with_precision(p3d, rel_refs, &stmt.where_expr, fp)?;
    let matched = chain_bm.len();
    let is_ordinal = stmt.is_ordinal_sort();
    if !is_ordinal {
        validate_ranked_all_window(matched, &sort_chain.format_wire(), "chains")?;
    }

    let ordered_ids: Vec<u32> = if is_ordinal {
        let skip = usize::try_from(offset).unwrap_or(usize::MAX);
        if sort_chain.primary() == FilterSortOrder::SeqIdDesc {
            chain_bm.iter().rev().skip(skip).collect()
        } else {
            chain_bm.iter().skip(skip).collect()
        }
    } else {
        let remaining = matched.saturating_sub(offset);
        let lim = u16::try_from(remaining.min(MAX_SORT_WINDOW)).unwrap_or(max_sort_window_u16());
        let page = FilterPageRequest::new(offset, lim, sort_chain.primary())
            .with_sort_chain(sort_chain)
            .with_histograms(FilterHistogramPolicy::SkipHistograms)
            .with_float_precision(fp);
        select_sorted_p3d_chain_ids(p3d, &chain_bm, page, sort_chain)?
    };

    let cols = select_cols_slice(&stmt.select);
    let hydration = StructureChainHydration::from_query(&stmt.select, sort_chain);
    let mut sink = CliQuerySink::open(args.output.as_deref())?;

    if matches!(args.format, CliOutputFormat::Json) {
        let prefix = format!(
            "{{\"kind\":\"structures\",\"target\":\"structures\",\"query\":{},\"matched_chain_count\":{matched},\"offset\":{offset},\"limit\":null,\"all\":true,\"returned_count\":{},\"sort\":{},\"float_precision\":{},\"has_more\":false,\"chains\":[",
            serde_json::to_string(args.statement.trim())?,
            ordered_ids.len(),
            serde_json::to_string(&sort_chain.format_wire())?,
            serde_json::to_string(fp.as_str())?,
        );
        if !sink.write_str(&prefix)? {
            return sink.finish();
        }
    } else if is_tsv_format(args.format) && !write_structure_tsv_header(&mut sink, cols)? {
        return sink.finish();
    }

    let mut first = true;
    for chunk in ordered_ids.chunks(CLI_STREAM_CHUNK_SIZE as usize) {
        let mut dtos = Vec::with_capacity(chunk.len());
        for &raw_cid in chunk {
            if let Some(cid) = P3dChainId::new(raw_cid)
                && let Some(dto) = materialize_structure_chain_dto_with_hydration(
                    p3d,
                    cid,
                    stmt.projection,
                    hydration,
                    fp,
                )
            {
                dtos.push(dto);
            }
        }
        let seqs: Option<Vec<String>> = stmt.select.needs_sequence().then(|| {
            dtos.iter()
                .map(|c| decode_p3d_chain_seq(p3d, c.chain_id))
                .collect()
        });
        if !write_streamed_structure_chunk(
            &mut sink,
            args.format,
            p3d,
            &dtos,
            cols,
            seqs.as_deref(),
            &mut first,
        )? {
            return sink.finish();
        }
    }

    if matches!(args.format, CliOutputFormat::Json) {
        let _ = sink.write_str("]}\n")?;
    }
    sink.finish()
}

fn build_explain_exec_opts(args: &QueryArgs, stmt: &QueryStatement) -> QueryStatementExecOptions {
    let is_summary_free = !args.all && is_export_format(args.format);
    QueryStatementExecOptions {
        explain: true,
        default_limit: if is_summary_free {
            max_export_default_u16()
        } else {
            DEFAULT_FILTER_PAGE_LIMIT
        },
        max_limit: if is_summary_free {
            if stmt.is_ordinal_sort() {
                u16::MAX
            } else {
                max_sort_window_u16()
            }
        } else {
            MAX_FILTER_PAGE_LIMIT
        },
        histograms: FilterHistogramPolicy::SkipHistograms,
        explain_mode: if is_summary_free {
            ExplainExecutionMode::SummaryFreeExport
        } else {
            ExplainExecutionMode::SummaryWithCounts
        },
        default_description_policy: description_policy_for_select(&stmt.select),
    }
}

fn run_cli_query_structures(
    args: &QueryArgs,
    stmt: &QueryStatement,
    vault_paths: &[PathBuf],
    p3d_opt: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
    explicit_p3d: Option<&Path>,
) -> anyhow::Result<()> {
    let Some(p3d) = p3d_opt else {
        anyhow::bail!(
            "FROM structures requires an attached .p3d structure vault (pass --p3d <structures.p3d> or --data-dir <dir>)"
        );
    };
    let mut rel_svcs = Vec::with_capacity(vault_paths.len());
    for vp in vault_paths {
        rel_svcs.push(open_vault_service(vp, explicit_p3d)?);
    }
    let rel_refs: Vec<&VaultService<LocalMmapStorage>> = rel_svcs.iter().collect();

    if args.explain {
        let opts = build_explain_exec_opts(args, stmt);
        let QueryStatementOutcome::Explain {
            target,
            statement,
            plan,
        } = execute_structures_query_statement(&p3d, &rel_refs, stmt, &args.statement, opts)?
        else {
            unreachable!("explain=true always yields Explain");
        };
        return write_explain_json(args.output.as_deref(), &target, &statement, &plan);
    }

    if args.all {
        return stream_all_structures_query(args, stmt, &p3d, &rel_refs);
    }

    let is_exp = is_export_format(args.format);
    let max_limit = if is_exp {
        if stmt.is_ordinal_sort() {
            u16::MAX
        } else {
            max_sort_window_u16()
        }
    } else {
        MAX_FILTER_PAGE_LIMIT
    };
    let opts = QueryStatementExecOptions {
        explain: false,
        default_limit: if is_exp {
            max_export_default_u16()
        } else {
            DEFAULT_FILTER_PAGE_LIMIT
        },
        max_limit,
        histograms: FilterHistogramPolicy::SkipHistograms,
        explain_mode: if is_exp {
            ExplainExecutionMode::SummaryFreeExport
        } else {
            ExplainExecutionMode::SummaryWithCounts
        },
        default_description_policy: description_policy_for_select(&stmt.select),
    };
    let QueryStatementOutcome::Structures(rep) =
        execute_structures_query_statement(&p3d, &rel_refs, stmt, &args.statement, opts)?
    else {
        unreachable!("FROM structures never yields non-Structures outcome");
    };
    write_bounded_structures_report(args, &p3d, &rep)
}

fn write_vault_tsv_header(
    sink: &mut CliQuerySink,
    cols: Option<&[SelectColumn]>,
) -> anyhow::Result<bool> {
    if let Some(cols) = cols {
        let header: Vec<&str> = cols.iter().map(|c| c.as_str()).collect();
        sink.write_str(&format!("{}\n", header.join("\t")))
    } else {
        sink.write_str(
            "vault\tseq_id\tcluster_id\taccession\tseq_len\ttax_id\tgravy\tpi\tdescription\n",
        )
    }
}

fn write_vault_tsv_row(
    sink: &mut CliQuerySink,
    rec: &FilteredSeqRecordDto,
    default_target: &str,
    cols: Option<&[SelectColumn]>,
    seq: Option<&str>,
) -> anyhow::Result<bool> {
    if let Some(cols) = cols {
        let row: Vec<String> = cols
            .iter()
            .map(|&c| format_projected_vault_tsv_cell(rec, c, seq))
            .collect();
        return sink.write_str(&format!("{}\n", row.join("\t")));
    }
    let line = format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{}\n",
        rec.vault.as_deref().unwrap_or(default_target),
        rec.seq_id,
        rec.cluster_id,
        rec.accession,
        rec.seq_len,
        rec.tax_id.map_or_else(String::new, |v| v.to_string()),
        rec.biophysics.gravy,
        rec.biophysics.pi,
        rec.description.replace(['\t', '\n', '\r'], " "),
    );
    sink.write_str(&line)
}

fn write_cluster_tsv_header(
    sink: &mut CliQuerySink,
    cols: Option<&[SelectColumn]>,
) -> anyhow::Result<bool> {
    if let Some(cols) = cols {
        let header: Vec<&str> = cols.iter().map(|c| c.as_str()).collect();
        sink.write_str(&format!("{}\n", header.join("\t")))
    } else {
        sink.write_str("vault\tcluster_id\tfamily_name\tcentroid_seq_id\tcentroid_accession\tcentroid_len\tmember_count\tmatched_member_count\tcentroid_description\n")
    }
}

fn write_cluster_tsv_row(
    sink: &mut CliQuerySink,
    c: &FilteredClusterRecordDto,
    default_target: &str,
    cols: Option<&[SelectColumn]>,
) -> anyhow::Result<bool> {
    if let Some(cols) = cols {
        let row: Vec<String> = cols
            .iter()
            .map(|&col| format_projected_cluster_tsv_cell(c, col))
            .collect();
        return sink.write_str(&format!("{}\n", row.join("\t")));
    }
    let line = format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
        c.vault.as_deref().unwrap_or(default_target),
        c.cluster_id,
        c.family_name.as_deref().unwrap_or(""),
        c.centroid_seq_id,
        c.centroid_accession,
        c.centroid_len,
        c.member_count,
        c.matched_member_count,
        c.centroid_description.replace(['\t', '\n', '\r'], " "),
    );
    sink.write_str(&line)
}

fn decode_vault_record_seq(
    group: &VaultGroup<LocalMmapStorage>,
    rec: &FilteredSeqRecordDto,
) -> String {
    let svc = rec
        .vault
        .as_deref()
        .and_then(|vn| group.targets.iter().find(|(n, _)| n == vn).map(|(_, s)| s))
        .or_else(|| group.targets.first().map(|(_, s)| s));
    svc.and_then(|s| SeqId::new(rec.seq_id).and_then(|sid| s.reader().decode_sequence(sid).ok()))
        .map(|rs| {
            rs.into_iter()
                .map(|r| char::from(r.to_ascii_upper()))
                .collect()
        })
        .unwrap_or_default()
}

fn write_bounded_vaults_json(args: &QueryArgs, rep: &QueryVaultsReportDto) -> anyhow::Result<()> {
    let parsed_cols = rep
        .selected_columns
        .as_deref()
        .map(parse_select_columns)
        .transpose()?;
    let records_val = if let Some(ref cols) = parsed_cols {
        serde_json::to_value(project_vault_records(
            &rep.summary.records,
            cols,
            rep.sequences.as_deref(),
            None,
        ))?
    } else {
        serde_json::to_value(&rep.summary.records)?
    };
    let mut val = serde_json::json!({
        "kind": "vaults",
        "target": rep.target,
        "query": args.statement.trim(),
        "matched_seq_count": rep.summary.matched_seq_count,
        "matched_cluster_count": rep.summary.matched_cluster_count,
        "offset": rep.summary.offset,
        "limit": rep.summary.limit,
        "returned_count": rep.summary.records.len(),
        "sort": rep.sort_chain,
        "float_precision": rep.float_precision.as_str(),
        "has_more": rep.summary.has_more,
        "records": records_val,
    });
    if rep.histograms_included {
        val["length_bucket_histogram"] = serde_json::json!(rep.summary.length_bucket_histogram);
        val["top_tax_ids"] = serde_json::json!(rep.summary.top_tax_ids);
        val["top_superkingdoms"] = serde_json::json!(rep.summary.top_superkingdoms);
    }
    if let Some(ref cols) = rep.selected_columns {
        val["selected_columns"] = serde_json::json!(cols);
    }
    let mut bytes = serde_json::to_vec_pretty(&val)?;
    bytes.push(b'\n');
    let mut sink = CliQuerySink::open(args.output.as_deref())?;
    let _ = sink.write_bytes(&bytes)?;
    sink.finish()
}

fn write_bounded_clusters_json(
    args: &QueryArgs,
    rep: &QueryClustersReportDto,
) -> anyhow::Result<()> {
    let parsed_cols = rep
        .selected_columns
        .as_deref()
        .map(parse_select_columns)
        .transpose()?;
    let clusters_val = if let Some(ref cols) = parsed_cols {
        serde_json::to_value(project_cluster_records(&rep.clusters, cols))?
    } else {
        serde_json::to_value(&rep.clusters)?
    };
    let mut val = serde_json::json!({
        "kind": "clusters",
        "target": rep.target,
        "query": args.statement.trim(),
        "matched_seq_count": rep.summary.matched_seq_count,
        "matched_cluster_count": rep.summary.matched_cluster_count,
        "offset": rep.summary.offset,
        "limit": rep.summary.limit,
        "returned_count": rep.clusters.len(),
        "sort": rep.sort,
        "float_precision": rep.float_precision.as_str(),
        "has_more": rep.summary.has_more,
        "clusters": clusters_val,
    });
    if rep.histograms_included {
        val["length_bucket_histogram"] = serde_json::json!(rep.summary.length_bucket_histogram);
        val["top_tax_ids"] = serde_json::json!(rep.summary.top_tax_ids);
        val["top_superkingdoms"] = serde_json::json!(rep.summary.top_superkingdoms);
    }
    if let Some(ref cols) = rep.selected_columns {
        val["selected_columns"] = serde_json::json!(cols);
    }
    let mut bytes = serde_json::to_vec_pretty(&val)?;
    bytes.push(b'\n');
    let mut sink = CliQuerySink::open(args.output.as_deref())?;
    let _ = sink.write_bytes(&bytes)?;
    sink.finish()
}

fn run_bounded_vaults_export(
    args: &QueryArgs,
    stmt: &QueryStatement,
    group: &VaultGroup<LocalMmapStorage>,
) -> anyhow::Result<()> {
    let fp = stmt.float_precision.unwrap_or_default();
    let offset = stmt.offset.unwrap_or(0);
    let desc_policy = description_policy_for_select(&stmt.select);
    let cols = select_cols_slice(&stmt.select);
    let max_export = if stmt.is_ordinal_sort() {
        u16::MAX
    } else {
        max_sort_window_u16()
    };
    let eff_limit = stmt.limit.unwrap_or_else(max_export_default_u16);
    if !stmt.is_ordinal_sort() && offset.saturating_add(u64::from(eff_limit)) > MAX_SORT_WINDOW {
        anyhow::bail!(
            "Sorted export window (offset {offset} + limit {eff_limit} = {}) exceeds MAX_SORT_WINDOW ({MAX_SORT_WINDOW}); reduce LIMIT/OFFSET or use an ordinal sort",
            offset.saturating_add(u64::from(eff_limit))
        );
    }

    if stmt.is_grouped_by_cluster() {
        let cluster_page = FederatedClusterFilterPageRequest::new_bounded_export(
            offset,
            eff_limit,
            max_export,
            stmt.cluster_sort_order(),
            desc_policy,
        );
        let spec = MetadataFilterSpec::new(stmt.where_expr.clone()).with_float_precision(fp);
        let clusters = group.materialize_filtered_cluster_page(&spec, cluster_page)?;
        let mut sink = CliQuerySink::open(args.output.as_deref())?;
        if is_tsv_format(args.format) {
            if write_cluster_tsv_header(&mut sink, cols)? {
                for c in &clusters {
                    if !write_cluster_tsv_row(&mut sink, c, &group.target_label, cols)? {
                        break;
                    }
                }
            }
        } else {
            let target_refs: Vec<(&str, &VaultService<LocalMmapStorage>)> =
                group.targets.iter().map(|(n, s)| (n.as_str(), s)).collect();
            let fasta_buf = encode_cluster_centroid_fasta(&target_refs, &clusters);
            let _ = sink.write_bytes(&fasta_buf)?;
        }
        return sink.finish();
    }

    let sort_chain = stmt.sequence_sort_chain();
    let bio_mode = if fp.is_exact() {
        FilterBiophysicsMode::ExactResidueDecode
    } else {
        FilterBiophysicsMode::SoaQuantizedFast
    };
    let export_page = FilterPageRequest::new(offset, eff_limit, sort_chain.primary())
        .with_sort_chain(sort_chain)
        .with_histograms(FilterHistogramPolicy::SkipHistograms)
        .with_float_precision(fp)
        .with_projection(FilterRecordProjection::new(desc_policy, bio_mode));
    let spec = MetadataFilterSpec::new(stmt.where_expr.clone()).with_page(export_page);
    if !is_tsv_format(args.format) {
        let fasta = group.export_filtered_fasta(&spec, export_page)?;
        let mut sink = CliQuerySink::open(args.output.as_deref())?;
        let _ = sink.write_bytes(&fasta)?;
        return sink.finish();
    }
    let records = group.materialize_filtered_seq_page(&spec, export_page)?;
    let mut sink = CliQuerySink::open(args.output.as_deref())?;
    if write_vault_tsv_header(&mut sink, cols)? {
        for rec in &records {
            let seq_owned = stmt
                .select
                .needs_sequence()
                .then(|| decode_vault_record_seq(group, rec));
            if !write_vault_tsv_row(
                &mut sink,
                rec,
                &group.target_label,
                cols,
                seq_owned.as_deref(),
            )? {
                break;
            }
        }
    }
    sink.finish()
}

struct EvaluatedGroupBitmaps {
    per_vault: Vec<(String, VaultService<LocalMmapStorage>, MetadataFilterReport)>,
    matched_seq_count: u64,
    matched_cluster_count: u64,
    histograms: Option<(Vec<u64>, Vec<TaxonCountDto>, Vec<TaxonCountDto>)>,
}

fn evaluate_group_bitmaps_once(
    group: &VaultGroup<LocalMmapStorage>,
    stmt: &QueryStatement,
    include_histograms: bool,
) -> anyhow::Result<EvaluatedGroupBitmaps> {
    let fp = stmt.float_precision.unwrap_or_default();
    let summary_page = FilterPageRequest::summary_only()
        .with_float_precision(fp)
        .with_histograms(if include_histograms {
            FilterHistogramPolicy::IncludeHistograms
        } else {
            FilterHistogramPolicy::SkipHistograms
        });
    let spec = MetadataFilterSpec::new(stmt.where_expr.clone()).with_page(summary_page);

    let mut per_vault = Vec::with_capacity(group.targets.len());
    let mut matched_seq_count = 0u64;
    let mut matched_cluster_count = 0u64;
    let mut merged_len_hist: Vec<u64> = Vec::new();
    let mut merged_tax: std::collections::BTreeMap<u32, (u64, String)> =
        std::collections::BTreeMap::new();
    let mut merged_sk: std::collections::BTreeMap<u32, (u64, String)> =
        std::collections::BTreeMap::new();

    for (vname, svc) in &group.targets {
        let report = svc.filter_metadata_with_summary(&spec)?;
        matched_seq_count = matched_seq_count.saturating_add(report.summary.matched_seq_count);
        matched_cluster_count =
            matched_cluster_count.saturating_add(report.summary.matched_cluster_count);
        if include_histograms {
            if merged_len_hist.len() < report.summary.length_bucket_histogram.len() {
                merged_len_hist.resize(report.summary.length_bucket_histogram.len(), 0);
            }
            for (dst, &src) in merged_len_hist
                .iter_mut()
                .zip(&report.summary.length_bucket_histogram)
            {
                *dst = dst.saturating_add(u64::from(src));
            }
            for tc in &report.summary.top_tax_ids {
                let e = merged_tax
                    .entry(tc.tax_id)
                    .or_insert_with(|| (0, tc.taxon_label.clone()));
                e.0 = e.0.saturating_add(tc.count);
            }
            for tc in &report.summary.top_superkingdoms {
                let e = merged_sk
                    .entry(tc.tax_id)
                    .or_insert_with(|| (0, tc.taxon_label.clone()));
                e.0 = e.0.saturating_add(tc.count);
            }
        }
        per_vault.push((vname.clone(), svc.clone(), report));
    }

    let histograms = include_histograms.then(|| {
        let mut top_tax: Vec<_> = merged_tax
            .into_iter()
            .map(|(tax_id, (count, taxon_label))| TaxonCountDto {
                tax_id,
                taxon_label,
                count,
            })
            .collect();
        top_tax.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.tax_id.cmp(&b.tax_id)));
        top_tax.truncate(20);
        let mut top_sk: Vec<_> = merged_sk
            .into_iter()
            .map(|(tax_id, (count, taxon_label))| TaxonCountDto {
                tax_id,
                taxon_label,
                count,
            })
            .collect();
        top_sk.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.tax_id.cmp(&b.tax_id)));
        top_sk.truncate(10);
        (merged_len_hist, top_tax, top_sk)
    });

    Ok(EvaluatedGroupBitmaps {
        per_vault,
        matched_seq_count,
        matched_cluster_count,
        histograms,
    })
}

struct StreamingJsonHeader<'a> {
    kind: &'a str,
    array_key: &'a str,
    target: &'a str,
    raw_stmt: &'a str,
    sort_wire: &'a str,
    fp: FilterFloatPrecision,
    offset: u64,
}

fn write_streaming_json_prefix(
    sink: &mut CliQuerySink,
    hdr: &StreamingJsonHeader<'_>,
    eval: &EvaluatedGroupBitmaps,
) -> anyhow::Result<bool> {
    use std::fmt::Write as _;
    let mut prefix = format!(
        "{{\"kind\":{},\"target\":{},\"query\":{},\"matched_seq_count\":{},\"matched_cluster_count\":{},\"offset\":{},\"limit\":null,\"all\":true,\"sort\":{},\"float_precision\":{},\"has_more\":false",
        serde_json::to_string(hdr.kind)?,
        serde_json::to_string(hdr.target)?,
        serde_json::to_string(hdr.raw_stmt.trim())?,
        eval.matched_seq_count,
        eval.matched_cluster_count,
        hdr.offset,
        serde_json::to_string(hdr.sort_wire)?,
        serde_json::to_string(hdr.fp.as_str())?,
    );
    if let Some((ref len_h, ref top_t, ref top_s)) = eval.histograms {
        let _ = write!(
            prefix,
            ",\"length_bucket_histogram\":{},\"top_tax_ids\":{},\"top_superkingdoms\":{}",
            serde_json::to_string(len_h)?,
            serde_json::to_string(top_t)?,
            serde_json::to_string(top_s)?,
        );
    }
    let _ = write!(prefix, ",\"{}\":[", hdr.array_key);
    sink.write_str(&prefix)
}

fn write_streamed_cluster_chunk(
    sink: &mut CliQuerySink,
    args: &QueryArgs,
    group: &VaultGroup<LocalMmapStorage>,
    chunk: &[FilteredClusterRecordDto],
    cols: Option<&[SelectColumn]>,
    first: &mut bool,
) -> anyhow::Result<bool> {
    match args.format {
        CliOutputFormat::Json => {
            let items: Vec<serde_json::Value> = if let Some(c) = cols {
                project_cluster_records(chunk, c)
                    .into_iter()
                    .map(serde_json::to_value)
                    .collect::<Result<_, _>>()?
            } else {
                chunk
                    .iter()
                    .map(serde_json::to_value)
                    .collect::<Result<_, _>>()?
            };
            for item in items {
                if !*first && !sink.write_str(",")? {
                    return Ok(false);
                }
                *first = false;
                if !sink.write_str(&serde_json::to_string(&item)?)? {
                    return Ok(false);
                }
            }
        }
        CliOutputFormat::Tsv | CliOutputFormat::BlastM8 => {
            for c in chunk {
                if !write_cluster_tsv_row(sink, c, &group.target_label, cols)? {
                    return Ok(false);
                }
            }
        }
        CliOutputFormat::Fasta | CliOutputFormat::A3m => {
            let target_refs: Vec<(&str, &VaultService<LocalMmapStorage>)> =
                group.targets.iter().map(|(n, s)| (n.as_str(), s)).collect();
            let fasta_buf = encode_cluster_centroid_fasta(&target_refs, chunk);
            if !sink.write_bytes(&fasta_buf)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn materialize_ranked_all_clusters(
    stmt: &QueryStatement,
    group: &VaultGroup<LocalMmapStorage>,
    eval: &EvaluatedGroupBitmaps,
    desc_policy: FilterDescriptionPolicy,
) -> anyhow::Result<Vec<FilteredClusterRecordDto>> {
    let offset = stmt.offset.unwrap_or(0);
    let fp = stmt.float_precision.unwrap_or_default();
    let cluster_sort = stmt.cluster_sort_order();
    let remaining = eval.matched_cluster_count.saturating_sub(offset);
    let lim = u16::try_from(remaining.min(MAX_SORT_WINDOW)).unwrap_or(max_sort_window_u16());
    if eval.per_vault.len() == 1 {
        return Ok(eval.per_vault[0]
            .1
            .materialize_filtered_cluster_page_with_opts(
                &eval.per_vault[0].2.bitmap,
                ClusterPageMaterializeOpts::bounded_export(
                    offset,
                    lim,
                    max_sort_window_u16(),
                    cluster_sort,
                    desc_policy,
                ),
            )
            .0);
    }
    let spec = MetadataFilterSpec::new(stmt.where_expr.clone()).with_float_precision(fp);
    group.materialize_filtered_cluster_page(
        &spec,
        FederatedClusterFilterPageRequest::new_bounded_export(
            offset,
            lim,
            max_sort_window_u16(),
            cluster_sort,
            desc_policy,
        ),
    )
}

fn stream_all_grouped_clusters(
    args: &QueryArgs,
    stmt: &QueryStatement,
    group: &VaultGroup<LocalMmapStorage>,
) -> anyhow::Result<()> {
    let fp = stmt.float_precision.unwrap_or_default();
    let offset = stmt.offset.unwrap_or(0);
    let cluster_sort = stmt.cluster_sort_order();
    let include_hist = args.histograms && matches!(args.format, CliOutputFormat::Json);
    let eval = evaluate_group_bitmaps_once(group, stmt, include_hist)?;
    if !stmt.is_ordinal_sort() {
        validate_ranked_all_window(
            eval.matched_cluster_count,
            cluster_sort.as_str(),
            "clusters",
        )?;
    }

    let desc_policy = description_policy_for_select(&stmt.select);
    let cols = select_cols_slice(&stmt.select);
    let tag_vault = group.targets.len() > 1;
    let mut sink = CliQuerySink::open(args.output.as_deref())?;

    if matches!(args.format, CliOutputFormat::Json) {
        let hdr = StreamingJsonHeader {
            kind: "clusters",
            array_key: "clusters",
            target: &group.target_label,
            raw_stmt: &args.statement,
            sort_wire: cluster_sort.as_str(),
            fp,
            offset,
        };
        if !write_streaming_json_prefix(&mut sink, &hdr, &eval)? {
            return sink.finish();
        }
    } else if is_tsv_format(args.format) && !write_cluster_tsv_header(&mut sink, cols)? {
        return sink.finish();
    }

    let mut first = true;
    if stmt.is_ordinal_sort() {
        let mut remaining_skip = offset;
        let mut broken = false;
        for (vname, svc, report) in &eval.per_vault {
            if broken {
                break;
            }
            let vault_clusters = report.summary.matched_cluster_count;
            if remaining_skip >= vault_clusters {
                remaining_skip = remaining_skip.saturating_sub(vault_clusters);
                continue;
            }
            let local_skip = remaining_skip;
            remaining_skip = 0;
            svc.for_each_matched_cluster_chunk(
                &report.bitmap,
                local_skip,
                CLI_STREAM_CHUNK_SIZE as usize,
                desc_policy,
                |mut chunk| {
                    if tag_vault {
                        for c in &mut chunk {
                            c.vault = Some(vname.clone());
                        }
                    }
                    if !write_streamed_cluster_chunk(
                        &mut sink, args, group, &chunk, cols, &mut first,
                    )? {
                        broken = true;
                    }
                    Ok(())
                },
            )?;
        }
    } else {
        let clusters = materialize_ranked_all_clusters(stmt, group, &eval, desc_policy)?;
        for chunk in clusters.chunks(CLI_STREAM_CHUNK_SIZE as usize) {
            if !write_streamed_cluster_chunk(&mut sink, args, group, chunk, cols, &mut first)? {
                break;
            }
        }
    }

    if matches!(args.format, CliOutputFormat::Json) {
        let _ = sink.write_str("]}\n")?;
    }
    sink.finish()
}

fn write_streamed_seq_chunk(
    sink: &mut CliQuerySink,
    args: &QueryArgs,
    stmt: &QueryStatement,
    group: &VaultGroup<LocalMmapStorage>,
    chunk: &[FilteredSeqRecordDto],
    cols: Option<&[SelectColumn]>,
    first: &mut bool,
) -> anyhow::Result<bool> {
    let seqs: Option<Vec<String>> = (stmt.select.needs_sequence()
        || !matches!(args.format, CliOutputFormat::Json) && !is_tsv_format(args.format))
    .then(|| {
        chunk
            .iter()
            .map(|r| decode_vault_record_seq(group, r))
            .collect()
    });
    match args.format {
        CliOutputFormat::Json => {
            let items: Vec<serde_json::Value> = if let Some(c) = cols {
                project_vault_records(chunk, c, seqs.as_deref(), None)
                    .into_iter()
                    .map(serde_json::to_value)
                    .collect::<Result<_, _>>()?
            } else {
                chunk
                    .iter()
                    .map(serde_json::to_value)
                    .collect::<Result<_, _>>()?
            };
            for item in items {
                if !*first && !sink.write_str(",")? {
                    return Ok(false);
                }
                *first = false;
                if !sink.write_str(&serde_json::to_string(&item)?)? {
                    return Ok(false);
                }
            }
        }
        CliOutputFormat::Tsv | CliOutputFormat::BlastM8 => {
            for (i, rec) in chunk.iter().enumerate() {
                let seq = seqs.as_deref().and_then(|s| s.get(i)).map(String::as_str);
                if !write_vault_tsv_row(sink, rec, &group.target_label, cols, seq)? {
                    return Ok(false);
                }
            }
        }
        CliOutputFormat::Fasta | CliOutputFormat::A3m => {
            for (i, rec) in chunk.iter().enumerate() {
                let seq = seqs
                    .as_deref()
                    .and_then(|s| s.get(i))
                    .map_or("", String::as_str);
                if !sink.write_str(&format!(
                    ">{} {} seq_id={} cluster_id={} len={}\n{seq}\n",
                    rec.accession, rec.description, rec.seq_id, rec.cluster_id, rec.seq_len
                ))? {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

fn materialize_ranked_all_sequences(
    stmt: &QueryStatement,
    group: &VaultGroup<LocalMmapStorage>,
    eval: &EvaluatedGroupBitmaps,
    projection: FilterRecordProjection,
) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
    let offset = stmt.offset.unwrap_or(0);
    let fp = stmt.float_precision.unwrap_or_default();
    let sort_chain = stmt.sequence_sort_chain();
    let remaining = eval.matched_seq_count.saturating_sub(offset);
    let lim = u16::try_from(remaining.min(MAX_SORT_WINDOW)).unwrap_or(max_sort_window_u16());
    let page = FilterPageRequest::new(offset, lim, sort_chain.primary())
        .with_sort_chain(sort_chain)
        .with_histograms(FilterHistogramPolicy::SkipHistograms)
        .with_float_precision(fp)
        .with_projection(projection);
    if eval.per_vault.len() == 1 {
        return eval.per_vault[0].1.materialize_filter_page_with_expr(
            &eval.per_vault[0].2.bitmap,
            page,
            Some(&stmt.where_expr),
        );
    }
    let spec = MetadataFilterSpec::new(stmt.where_expr.clone()).with_page(page);
    group.materialize_filtered_seq_page(&spec, page)
}

fn stream_all_vault_sequences(
    args: &QueryArgs,
    stmt: &QueryStatement,
    group: &VaultGroup<LocalMmapStorage>,
) -> anyhow::Result<()> {
    let fp = stmt.float_precision.unwrap_or_default();
    let offset = stmt.offset.unwrap_or(0);
    let sort_chain = stmt.sequence_sort_chain();
    let include_hist = args.histograms && matches!(args.format, CliOutputFormat::Json);
    let eval = evaluate_group_bitmaps_once(group, stmt, include_hist)?;
    if !stmt.is_ordinal_sort() {
        validate_ranked_all_window(
            eval.matched_seq_count,
            &sort_chain.format_wire(),
            "sequences",
        )?;
    }

    let desc_policy = description_policy_for_select(&stmt.select);
    let bio_mode = if fp.is_exact() {
        FilterBiophysicsMode::ExactResidueDecode
    } else {
        FilterBiophysicsMode::SoaQuantizedFast
    };
    let projection = FilterRecordProjection::new(desc_policy, bio_mode);
    let cols = select_cols_slice(&stmt.select);
    let tag_vault = group.targets.len() > 1;
    let mut sink = CliQuerySink::open(args.output.as_deref())?;

    if matches!(args.format, CliOutputFormat::Json) {
        let sort_wire = sort_chain.format_wire();
        let hdr = StreamingJsonHeader {
            kind: "vaults",
            array_key: "records",
            target: &group.target_label,
            raw_stmt: &args.statement,
            sort_wire: &sort_wire,
            fp,
            offset,
        };
        if !write_streaming_json_prefix(&mut sink, &hdr, &eval)? {
            return sink.finish();
        }
    } else if is_tsv_format(args.format) && !write_vault_tsv_header(&mut sink, cols)? {
        return sink.finish();
    }

    let mut first = true;
    if stmt.is_ordinal_sort() {
        let mut remaining_skip = offset;
        'vault_loop: for (vname, svc, report) in &eval.per_vault {
            let v_len = report.bitmap.len();
            if remaining_skip >= v_len {
                remaining_skip = remaining_skip.saturating_sub(v_len);
                continue;
            }
            let mut cur_off = remaining_skip;
            remaining_skip = 0;
            while cur_off < v_len {
                let step_page =
                    FilterPageRequest::new(cur_off, CLI_STREAM_CHUNK_SIZE, sort_chain.primary())
                        .with_histograms(FilterHistogramPolicy::SkipHistograms)
                        .with_float_precision(fp)
                        .with_projection(projection);
                let mut chunk = svc.materialize_filter_page_with_expr(
                    &report.bitmap,
                    step_page,
                    Some(&stmt.where_expr),
                )?;
                if chunk.is_empty() {
                    break;
                }
                if tag_vault {
                    for r in &mut chunk {
                        r.vault = Some(vname.clone());
                    }
                }
                cur_off = cur_off.saturating_add(u64::try_from(chunk.len()).unwrap_or(0));
                if !write_streamed_seq_chunk(
                    &mut sink, args, stmt, group, &chunk, cols, &mut first,
                )? {
                    break 'vault_loop;
                }
            }
        }
    } else {
        let records = materialize_ranked_all_sequences(stmt, group, &eval, projection)?;
        for chunk in records.chunks(CLI_STREAM_CHUNK_SIZE as usize) {
            if !write_streamed_seq_chunk(&mut sink, args, stmt, group, chunk, cols, &mut first)? {
                break;
            }
        }
    }

    if matches!(args.format, CliOutputFormat::Json) {
        let _ = sink.write_str("]}\n")?;
    }
    sink.finish()
}

fn run_cli_query_vaults(
    args: &QueryArgs,
    stmt: &QueryStatement,
    vaults: &[String],
    vault_paths: &[PathBuf],
    explicit_p3d: Option<&Path>,
) -> anyhow::Result<()> {
    if vault_paths.is_empty() {
        anyhow::bail!(
            "Provide at least one --vault <path.pvault> or --data-dir <dir> for '{}'",
            args.statement.trim()
        );
    }
    let catalog = build_cli_catalog(vault_paths, explicit_p3d)?;

    if args.explain {
        let opts = build_explain_exec_opts(args, stmt);
        let QueryStatementOutcome::Explain {
            target,
            statement,
            plan,
        } = catalog.execute_query_statement(&args.statement, opts)?
        else {
            unreachable!("explain=true always yields Explain");
        };
        return write_explain_json(args.output.as_deref(), &target, &statement, &plan);
    }

    if args.all {
        let group = catalog.resolve_query_vault_targets(vaults)?;
        return if stmt.is_grouped_by_cluster() {
            stream_all_grouped_clusters(args, stmt, &group)
        } else {
            stream_all_vault_sequences(args, stmt, &group)
        };
    }

    if is_export_format(args.format) {
        let group = catalog.resolve_query_vault_targets(vaults)?;
        return run_bounded_vaults_export(args, stmt, &group);
    }

    let opts = QueryStatementExecOptions {
        explain: false,
        default_limit: DEFAULT_FILTER_PAGE_LIMIT,
        max_limit: MAX_FILTER_PAGE_LIMIT,
        histograms: if args.histograms {
            FilterHistogramPolicy::IncludeHistograms
        } else {
            FilterHistogramPolicy::SkipHistograms
        },
        explain_mode: ExplainExecutionMode::SummaryWithCounts,
        default_description_policy: description_policy_for_select(&stmt.select),
    };
    match catalog.execute_query_statement(&args.statement, opts)? {
        QueryStatementOutcome::Vaults(rep) => write_bounded_vaults_json(args, &rep),
        QueryStatementOutcome::Clusters(rep) => write_bounded_clusters_json(args, &rep),
        QueryStatementOutcome::Explain { .. } | QueryStatementOutcome::Structures(_) => {
            unreachable!("FROM vaults non-explain never yields Explain or Structures")
        }
    }
}

pub(crate) fn cmd_query(args: &QueryArgs, explicit_p3d: Option<&Path>) -> anyhow::Result<()> {
    let stmt = QueryStatement::parse(&args.statement)?;
    if args.all && stmt.limit.is_some() {
        anyhow::bail!("Cannot combine --all with explicit LIMIT in query statement");
    }
    let vault_paths = collect_cli_query_vault_paths(args)?;
    let p3d_opt = resolve_cli_query_p3d(args, &vault_paths, explicit_p3d)?;
    match &stmt.from {
        QueryFromTarget::Structures => {
            run_cli_query_structures(args, &stmt, &vault_paths, p3d_opt, explicit_p3d)
        }
        QueryFromTarget::Vaults(vaults) => {
            run_cli_query_vaults(args, &stmt, vaults, &vault_paths, explicit_p3d)
        }
    }
}
