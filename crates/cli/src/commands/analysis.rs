//! Lookup, Metadata Filter, Ancestral Sequence Reconstruction, and MSA Export CLI Handlers.

use super::{open_vault_group, open_vault_service};
use crate::{
    AsrArgs, CliLookupFormat, CliOutputFormat, FilterArgs, LookupArgs, MsaArgs, QueryArgs,
};
use pvault_core::types::{
    CanonicalSpan0, CentroidCol, Percentage, PercentageRange, QueryCol, Residue, SeqId, Span0,
};
use pvault_query::dsl::{
    FilterFloatPrecision, FilterHistogramPolicy, FilterPageRequest, FilterSortChain,
    FilterSortOrder, QueryFromTarget, QueryStatement,
};
use pvault_query::reader::{
    AsrSubstitutionModel, ClusterFacetFilter, ColumnConstraint, LookupQuery, MsaExportQuery,
    MsaProjectionMode, MsaSubsamplingMode, TreeAlgorithm, TreeLeafLimit, TreeNodeId,
    VaultExportExt,
};
use pvault_query::service::{
    FederatedDedupMode, MetadataFilterSpec, QueryStatementExecOptions, QueryStatementOutcome,
    QueryStructureChainDto, QueryStructuresReportDto, QueryVaultsReportDto,
    SequenceLookupRecordDto, VaultCatalog, VaultGroup, VaultService,
    execute_structures_query_statement, format_projected_structure_tsv_cell,
    format_projected_vault_tsv_cell, parse_select_columns, project_structure_chains,
    project_vault_records,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn run_lookup_domain_architecture(
    group: &VaultGroup<LocalMmapStorage>,
    dom_stem: &str,
    format: CliLookupFormat,
    out: &mut impl Write,
) -> anyhow::Result<()> {
    let arch = group.resolve_domain_architecture(
        dom_stem,
        FederatedDedupMode::DeduplicateByAccessionAndLength,
    )?;
    match format {
        CliLookupFormat::Json => {
            writeln!(out, "{}", serde_json::to_string_pretty(&arch)?)?;
        }
        CliLookupFormat::Tsv | CliLookupFormat::Fasta => {
            writeln!(
                out,
                "# uniprot_stem={}\torganism={}\ttax_id={}",
                arch.uniprot_stem,
                arch.organism.as_deref().unwrap_or("-"),
                arch.tax_id
                    .map_or_else(|| "-".to_string(), |t| t.get().to_string())
            )?;
            for b in &arch.bricks {
                let vault_suffix = b
                    .vault
                    .as_deref()
                    .map_or_else(String::new, |v| format!("\tvault={v}"));
                writeln!(
                    out,
                    "{}\t{}-{}\t{}\t{}\tcluster_id={}\tseq_id={}{vault_suffix}",
                    b.accession,
                    b.residue_span.map_or(1, CanonicalSpan0::start_1based),
                    b.residue_span.map_or(b.seq_len, CanonicalSpan0::end_1based),
                    b.family_id.get(),
                    b.family_name,
                    b.cluster_id.get(),
                    b.seq_id.get(),
                )?;
            }
        }
    }
    Ok(())
}

fn write_lookup_records(
    records: &[SequenceLookupRecordDto],
    format: CliLookupFormat,
    out: &mut impl Write,
) -> anyhow::Result<()> {
    match format {
        CliLookupFormat::Fasta => {
            for rec in records {
                let fam_str = rec.family_name.as_deref().unwrap_or("-");
                let tax_str = rec.taxon_label.as_deref().map_or_else(
                    || {
                        rec.tax_id
                            .map_or_else(|| "-".to_string(), |t| t.to_string())
                    },
                    ToOwned::to_owned,
                );
                let span_str = rec.aligned_span.map_or_else(
                    || "-".to_string(),
                    |s| format!("{}-{}", s.start_1based(), s.end_1based()),
                );
                let desc_suffix = if rec.description.is_empty() {
                    String::new()
                } else {
                    format!(" {}", rec.description)
                };
                if let Err(e) = writeln!(
                    out,
                    ">{} seq_id={} cluster_id={} family={} tax={} pct_id={}% cov={}% intact_n_term={} intact_c_term={} aligned_span={}{}\n{}",
                    rec.accession,
                    rec.seq_id,
                    rec.cluster_id,
                    fam_str,
                    tax_str,
                    rec.pct_id_to_centroid,
                    rec.cov_to_centroid,
                    rec.has_intact_n_term(),
                    rec.has_intact_c_term(),
                    span_str,
                    desc_suffix,
                    rec.sequence
                ) {
                    if e.kind() == std::io::ErrorKind::BrokenPipe {
                        return Ok(());
                    }
                    return Err(e.into());
                }
            }
        }
        CliLookupFormat::Tsv => {
            for rec in records {
                let span_str = rec.aligned_span.map_or_else(
                    || "-".to_string(),
                    |s| format!("{}-{}", s.start_1based(), s.end_1based()),
                );
                writeln!(
                    out,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    rec.seq_id,
                    rec.cluster_id,
                    rec.accession,
                    rec.seq_len,
                    rec.has_intact_n_term(),
                    rec.has_intact_c_term(),
                    span_str,
                    rec.tax_id.unwrap_or(0),
                    rec.family_name.as_deref().unwrap_or("-"),
                    rec.description
                )?;
            }
        }
        CliLookupFormat::Json => {
            let rendered = serde_json::to_string_pretty(records)?;
            if let Err(e) = writeln!(out, "{rendered}")
                && e.kind() != std::io::ErrorKind::BrokenPipe
            {
                return Err(e.into());
            }
        }
    }
    Ok(())
}

pub(crate) fn cmd_lookup(
    args: &LookupArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let group = open_vault_group(&args.vault, explicit_p3d)?;
    let mut out = std::io::stdout().lock();

    if let Some(ref dom_stem) = args.target.domains {
        return run_lookup_domain_architecture(&group, dom_stem, args.format, &mut out);
    }

    let residues_buf: Vec<Residue>;
    let query = if let Some(ref acc) = args.target.accession {
        LookupQuery::ExactAccession(acc)
    } else if let Some(ref prefix) = args.target.prefix {
        LookupQuery::AccessionPrefix {
            prefix,
            limit: args.limit,
        }
    } else if let Some(ref stem) = args.target.stem {
        LookupQuery::AccessionStem {
            stem,
            limit: args.limit,
        }
    } else if let Some(raw_id) = args.target.seq_id {
        if group.len() > 1 {
            anyhow::bail!("--seq-id lookup requires a single concrete --vault path");
        }
        let seq_id = SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
        LookupQuery::BySeqId(seq_id)
    } else if let Some(ref exact_seq) = args.target.seq_exact {
        residues_buf = exact_seq.bytes().filter_map(Residue::from_ascii).collect();
        LookupQuery::BySequenceHash {
            residues: &residues_buf,
            limit: args.limit,
        }
    } else {
        anyhow::bail!(
            "One of --accession, --prefix, --stem, --seq-id, --seq-exact, or --domains is required"
        );
    };

    let records = group.lookup(query, FederatedDedupMode::DeduplicateByAccessionAndLength)?;

    write_lookup_records(&records, args.format, &mut out)
}

fn parse_cli_sort_chain(raw_sort: Option<&str>) -> anyhow::Result<Option<FilterSortChain>> {
    let Some(raw) = raw_sort else {
        return Ok(None);
    };
    let chain = FilterSortChain::parse_str(raw).ok_or_else(|| {
        anyhow::anyhow!(
            "Invalid --sort '{raw}' (expected wire token like 'plddt_desc,len_asc' or SQL-style 'gravy ASC, len ASC')"
        )
    })?;
    Ok(Some(chain))
}

fn build_cli_filter_pages(
    args: &FilterArgs,
    sort_chain: Option<pvault_query::dsl::FilterSortChain>,
) -> (FilterPageRequest, FilterPageRequest, FilterPageRequest) {
    let fp: FilterFloatPrecision = args.float_precision.into();
    let page_limit = u16::try_from(args.limit).unwrap_or(u16::MAX);
    let mut interactive_page =
        FilterPageRequest::new_interactive(args.offset, Some(page_limit)).with_float_precision(fp);
    if let Some(chain) = sort_chain {
        interactive_page = interactive_page.with_sort_chain(chain);
    }
    let export_limit = if args.all || args.limit > u32::from(u16::MAX) {
        u16::MAX
    } else {
        page_limit
    };
    let mut export_page = FilterPageRequest::new(args.offset, export_limit, interactive_page.sort)
        .with_histograms(FilterHistogramPolicy::SkipHistograms)
        .with_float_precision(fp);
    if let Some(chain) = sort_chain {
        export_page = export_page.with_sort_chain(chain);
    }
    let explain_page = if matches!(args.format, CliOutputFormat::Json) && !args.all {
        interactive_page
    } else {
        export_page
    };
    (interactive_page, export_page, explain_page)
}

fn cmd_filter_federated(
    args: &FilterArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let group = open_vault_group(&args.vault, explicit_p3d)?;
    let sort_chain = parse_cli_sort_chain(args.sort.as_deref())?;
    let (interactive_page, export_page, explain_page) = build_cli_filter_pages(args, sort_chain);
    if args.explain {
        let explain_spec =
            MetadataFilterSpec::parse_where(args.where_clause.as_deref())?.with_page(explain_page);
        let plan = group.explain_filter_metadata(&explain_spec, args.where_clause.as_deref())?;
        let mut out = std::io::stdout().lock();
        writeln!(out, "{}", serde_json::to_string_pretty(&plan)?)?;
        return Ok(());
    }
    let spec =
        MetadataFilterSpec::parse_where(args.where_clause.as_deref())?.with_page(interactive_page);
    let mut out = std::io::stdout().lock();

    match args.format {
        CliOutputFormat::Json => {
            let mut summary = group.filter_metadata_with_summary(&spec)?;
            if args.all {
                let all_records = group.materialize_filtered_seq_page(&spec, export_page)?;
                summary.offset = args.offset;
                summary.limit = u16::try_from(all_records.len()).unwrap_or(u16::MAX);
                summary.has_more = false;
                summary.records = all_records;
            }
            writeln!(out, "{}", serde_json::to_string_pretty(&summary)?)?;
        }
        CliOutputFormat::Tsv | CliOutputFormat::BlastM8 => {
            let records = group.materialize_filtered_seq_page(&spec, export_page)?;
            for rec in records {
                writeln!(
                    out,
                    "{}\t{}\t{}\t{}\t{}",
                    rec.seq_id,
                    rec.accession,
                    rec.has_intact_n_term(),
                    rec.has_intact_c_term(),
                    rec.description
                )?;
            }
        }
        CliOutputFormat::Fasta | CliOutputFormat::A3m => {
            let fasta = group.export_filtered_fasta(&spec, export_page)?;
            out.write_all(&fasta)?;
        }
    }
    Ok(())
}

fn emit_cli_tsv_for_raw_ids<S: pvault_storage::backend::VaultStorage>(
    out: &mut impl std::io::Write,
    service: &pvault_query::service::VaultService<S>,
    raw_ids: impl Iterator<Item = u32>,
) -> anyhow::Result<()> {
    let reader = service.reader();
    let meta = reader.metadata();
    for raw_id in raw_ids {
        if let Some(sid) = SeqId::new(raw_id)
            && let Ok((acc, desc)) = meta.get_header(sid)
        {
            let t = reader.seq_termini_at(sid);
            writeln!(
                out,
                "{raw_id}\t{acc}\t{}\t{}\t{desc}",
                t.has_intact_n_term(),
                t.has_intact_c_term()
            )?;
        }
    }
    Ok(())
}

fn emit_cli_fasta_for_raw_ids<S: pvault_storage::backend::VaultStorage>(
    out: &mut impl std::io::Write,
    service: &pvault_query::service::VaultService<S>,
    raw_ids: impl Iterator<Item = u32>,
) -> anyhow::Result<()> {
    let reader = service.reader();
    let meta = reader.metadata();
    let mut cluster_cache = None;
    let mut seq_scratch = Vec::new();
    for raw_id in raw_ids {
        if let Some(sid) = SeqId::new(raw_id)
            && let Ok((acc, desc)) = meta.get_header(sid)
            && reader
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut seq_scratch)
                .is_ok()
        {
            let seq_str: String = seq_scratch
                .iter()
                .map(|r| char::from(r.to_ascii_upper()))
                .collect();
            writeln!(out, ">{acc} {desc}\n{seq_str}")?;
        }
    }
    Ok(())
}

fn emit_cli_single_vault_non_json<S: pvault_storage::backend::VaultStorage>(
    args: &FilterArgs,
    service: &pvault_query::service::VaultService<S>,
    spec: &MetadataFilterSpec,
    export_page: FilterPageRequest,
    is_ordinal_sort: bool,
    out: &mut impl std::io::Write,
) -> anyhow::Result<()> {
    let effective_chain = export_page.effective_sort_chain();
    let start_rank = usize::try_from(args.offset).unwrap_or(usize::MAX);
    let max_take = if args.all {
        usize::MAX
    } else {
        args.limit as usize
    };
    let is_tsv = matches!(args.format, CliOutputFormat::Tsv | CliOutputFormat::BlastM8);
    if is_ordinal_sort {
        let bitmap = service.filter_metadata(spec)?;
        if effective_chain.primary() == FilterSortOrder::SeqIdDesc {
            let iter = bitmap.iter().rev().skip(start_rank).take(max_take);
            if is_tsv {
                emit_cli_tsv_for_raw_ids(out, service, iter)?;
            } else {
                emit_cli_fasta_for_raw_ids(out, service, iter)?;
            }
        } else {
            let iter = bitmap.iter().skip(start_rank).take(max_take);
            if is_tsv {
                emit_cli_tsv_for_raw_ids(out, service, iter)?;
            } else {
                emit_cli_fasta_for_raw_ids(out, service, iter)?;
            }
        }
        return Ok(());
    }
    let raw_ids = service.select_refined_sorted_page_raw_ids_for_expr(
        &spec.expr,
        service.universe_mask(),
        export_page,
    )?;
    if is_tsv {
        emit_cli_tsv_for_raw_ids(out, service, raw_ids.into_iter())
    } else {
        emit_cli_fasta_for_raw_ids(out, service, raw_ids.into_iter())
    }
}

pub(crate) fn cmd_filter(
    args: &FilterArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    if args.vault.len() > 1 {
        return cmd_filter_federated(args, explicit_p3d);
    }
    let Some(first_vault) = args.vault.first() else {
        anyhow::bail!("At least one --vault path is required");
    };
    let service = open_vault_service(first_vault, explicit_p3d)?;
    let sort_chain = parse_cli_sort_chain(args.sort.as_deref())?;
    let (interactive_page, export_page, explain_page) = build_cli_filter_pages(args, sort_chain);

    if args.explain {
        let explain_spec =
            MetadataFilterSpec::parse_where(args.where_clause.as_deref())?.with_page(explain_page);
        let label = first_vault.file_stem().and_then(|s| s.to_str());
        let plan =
            service.explain_filter_metadata(&explain_spec, label, args.where_clause.as_deref());
        let mut out = std::io::stdout().lock();
        writeln!(out, "{}", serde_json::to_string_pretty(&plan)?)?;
        return Ok(());
    }

    let fp: FilterFloatPrecision = args.float_precision.into();
    let page = if matches!(args.format, CliOutputFormat::Json) && !args.all {
        interactive_page
    } else {
        let mut summary_page = FilterPageRequest::summary_only().with_float_precision(fp);
        if let Some(chain) = sort_chain {
            summary_page = summary_page.with_sort_chain(chain);
        }
        summary_page
    };
    let spec = MetadataFilterSpec::parse_where(args.where_clause.as_deref())?.with_page(page);
    let effective_chain = export_page.effective_sort_chain();
    let is_ordinal_sort = effective_chain.len() == 1
        && matches!(
            effective_chain.primary(),
            FilterSortOrder::SeqIdAsc | FilterSortOrder::SeqIdDesc
        );

    let mut out = std::io::stdout().lock();
    match args.format {
        CliOutputFormat::Json => {
            let mut report = service.filter_metadata_with_summary(&spec)?;
            if args.all {
                let all_records = if is_ordinal_sort {
                    let mut all_recs = Vec::new();
                    let mut cur_off = args.offset;
                    while cur_off < report.bitmap.len() {
                        let step_page = FilterPageRequest::new_interactive(cur_off, Some(500))
                            .with_sort(effective_chain.primary())
                            .with_float_precision(fp);
                        let chunk = service.materialize_filter_page(&report.bitmap, step_page)?;
                        if chunk.is_empty() {
                            break;
                        }
                        cur_off = cur_off.saturating_add(chunk.len() as u64);
                        all_recs.extend(chunk);
                    }
                    all_recs
                } else {
                    service.materialize_filter_page_with_expr(
                        &report.bitmap,
                        export_page,
                        Some(&spec.expr),
                    )?
                };
                report.summary.offset = args.offset;
                report.summary.limit = u16::try_from(all_records.len()).unwrap_or(u16::MAX);
                report.summary.has_more = false;
                report.summary.records = all_records;
            }
            writeln!(out, "{}", serde_json::to_string_pretty(&report.summary)?)?;
        }
        CliOutputFormat::Tsv
        | CliOutputFormat::BlastM8
        | CliOutputFormat::Fasta
        | CliOutputFormat::A3m => {
            emit_cli_single_vault_non_json(
                args,
                &service,
                &spec,
                export_page,
                is_ordinal_sort,
                &mut out,
            )?;
        }
    }
    Ok(())
}

pub(crate) fn cmd_asr(
    args: &AsrArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let model = AsrSubstitutionModel::try_parse(&args.model)?;
    let service = open_vault_service(&args.vault, explicit_p3d)?;
    let selector = args.target.to_selector()?;
    let algorithm = TreeAlgorithm::parse(Some(&args.algorithm));
    let node_id = args.node.and_then(TreeNodeId::new);
    let max_leaves = TreeLeafLimit::new_clamped(args.max_leaves);

    let asr = service
        .reconstruct_ancestral_node(selector, None, node_id, algorithm, max_leaves, model)?;

    if args.json {
        let val = serde_json::json!({
            "node_id": asr.node_id.get(),
            "model": asr.model.as_str(),
            "mean_posterior_prob": asr.mean_posterior_prob,
            "ambiguous_column_count": asr.ambiguous_column_count,
            "ancestral_fasta_sequence": asr.ancestral_fasta_sequence,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
    } else {
        println!(
            ">ancestral_node_{} model={} mean_posterior={:.3} ambiguous_cols={}\n{}",
            asr.node_id.get(),
            asr.model.as_str(),
            asr.mean_posterior_prob,
            asr.ambiguous_column_count,
            asr.ancestral_fasta_sequence
        );
    }
    Ok(())
}

fn parse_column_span<S>(spec: &str) -> anyhow::Result<Span0<S>> {
    if let Some((start_str, end_str)) = spec.split_once("..") {
        let start: u16 = start_str
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid column start in '{spec}'"))?;
        let end: u16 = end_str
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid column end in '{spec}'"))?;
        let len = end
            .checked_sub(start)
            .ok_or_else(|| anyhow::anyhow!("Column end must be > start in '{spec}'"))?;
        Span0::from_raw(start, len)
            .ok_or_else(|| anyhow::anyhow!("Column window length must be > 0 in '{spec}'"))
    } else if let Some((start_str, len_str)) = spec.split_once(':') {
        let start: u16 = start_str
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid column start in '{spec}'"))?;
        let len: u16 = len_str
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid column length in '{spec}'"))?;
        if len == 0 {
            anyhow::bail!("Column window length must be > 0 in '{spec}'");
        }
        if start == u16::MAX {
            anyhow::bail!("Column start out of bounds in '{spec}'");
        }
        Span0::from_raw(start, len.min(u16::MAX - start))
            .ok_or_else(|| anyhow::anyhow!("Invalid column window in '{spec}'"))
    } else {
        anyhow::bail!("Invalid --cols '{spec}'; expected START..END or START:LEN")
    }
}

pub(crate) fn cmd_msa(
    args: &MsaArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let service = open_vault_service(&args.vault, explicit_p3d)?;
    let reader = service.reader();

    let selector = args.target.to_selector()?;
    let cluster_id = reader.resolve_cluster(selector)?;

    let min_pct = Percentage::new(args.min_pct_id)
        .ok_or_else(|| anyhow::anyhow!("--min-pct-id must be in 0..=100"))?;
    let min_cov_pct = Percentage::new(args.min_cov)
        .ok_or_else(|| anyhow::anyhow!("--min-cov must be in 0..=100"))?;
    let where_spec = MetadataFilterSpec::parse_where(args.where_clause.as_deref())?;
    let candidate_bm = service.resolve_candidate_bitmap(&where_spec)?;
    let q_res: Vec<Residue> = args
        .query
        .as_deref()
        .map(|q| q.bytes().filter_map(Residue::from_ascii).collect())
        .unwrap_or_default();
    let mode = if q_res.is_empty() {
        let cols = args
            .cols
            .as_deref()
            .map(parse_column_span::<CentroidCol>)
            .transpose()?;
        MsaProjectionMode::CentroidAnchored { cols }
    } else {
        let cols = args
            .cols
            .as_deref()
            .map(parse_column_span::<QueryCol>)
            .transpose()?;
        MsaProjectionMode::QueryProjected {
            query: &q_res,
            cols,
        }
    };
    let subsampling = args
        .subsample
        .as_deref()
        .map_or(Ok(MsaSubsamplingMode::TopIdentity), |s| {
            MsaSubsamplingMode::parse_spec(s, 128)
        })?;

    let sdp_rules = match args.sdp.as_deref() {
        Some(sdp_spec) => ColumnConstraint::parse_rule_list(sdp_spec)?,
        None => Vec::new(),
    };
    let export_query = MsaExportQuery {
        cluster_id,
        mode,
        filter: ClusterFacetFilter {
            pct_id: PercentageRange::new(min_pct, Percentage::FULL).unwrap_or(PercentageRange::ALL),
            coverage: PercentageRange::new(min_cov_pct, Percentage::FULL)
                .unwrap_or(PercentageRange::ALL),
            candidate_seqs: candidate_bm.as_ref(),
            ..Default::default()
        },
        prosite_pattern: None,
        sdp_constraints: &sdp_rules,
        max_rows: args.max_seqs,
        header_format: args.headers.into(),
    };

    let slab = reader.export_cluster_a3m_subsampled_slab(&export_query, subsampling)?;

    let out_file = File::create(&args.output)?;
    let mut writer = BufWriter::with_capacity(256 * 1024, out_file);
    writer.write_all(&pvault_query::reader::format_exported_a3m_slab_bytes(
        &slab, None,
    ))?;
    writer.flush()?;

    println!(
        "Wrote {} aligned sequences (cluster_id={}) to {}",
        slab.len(),
        cluster_id.get(),
        args.output.display()
    );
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

fn write_cli_query_bytes(output: Option<&Path>, bytes: &[u8]) -> anyhow::Result<()> {
    if let Some(path) = output {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        writer.write_all(bytes)?;
        writer.flush()?;
    } else {
        let mut out = std::io::stdout().lock();
        out.write_all(bytes)?;
        out.flush()?;
    }
    Ok(())
}

fn format_cli_query_structures_output(
    format: CliOutputFormat,
    raw_stmt: &str,
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    rep: &QueryStructuresReportDto,
) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::new();
    let parsed_cols = rep
        .selected_columns
        .as_deref()
        .map(parse_select_columns)
        .transpose()?;
    match format {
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
                "query": raw_stmt.trim(),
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
            writeln!(buf, "{}", serde_json::to_string_pretty(&val)?)?;
        }
        CliOutputFormat::Tsv | CliOutputFormat::BlastM8 => {
            if let Some(ref cols) = parsed_cols {
                let header: Vec<&str> = cols.iter().map(|c| c.as_str()).collect();
                writeln!(buf, "{}", header.join("\t"))?;
                for (i, ch) in rep.chains.iter().enumerate() {
                    let seq = rep
                        .sequences
                        .as_deref()
                        .and_then(|s| s.get(i))
                        .map(String::as_str);
                    let row: Vec<String> = cols
                        .iter()
                        .map(|&c| format_projected_structure_tsv_cell(ch, c, seq))
                        .collect();
                    writeln!(buf, "{}", row.join("\t"))?;
                }
            } else {
                writeln!(
                    buf,
                    "chain_id\taccession\tsource\tlicense\ttax_id\tspan_len\tconf_count\tmean_plddt\tmean_b_factor\tresolution_angstroms\tdescription"
                )?;
                for ch in &rep.chains {
                    write_cli_structure_tsv_row(&mut buf, ch)?;
                }
            }
        }
        CliOutputFormat::Fasta | CliOutputFormat::A3m => {
            let p1d = p3d.companion_p1d();
            for ch in &rep.chains {
                let seq: String = SeqId::new(ch.chain_id)
                    .and_then(|sid| p1d.decode_sequence(sid).ok())
                    .map(|rs| {
                        rs.into_iter()
                            .map(|r| char::from(r.to_ascii_upper()))
                            .collect()
                    })
                    .unwrap_or_default();
                writeln!(
                    buf,
                    ">{} {} chain_id={} source={} len={}",
                    ch.accession, ch.description, ch.chain_id, ch.source, ch.span_len
                )?;
                writeln!(buf, "{seq}")?;
            }
        }
    }
    Ok(buf)
}

fn write_cli_structure_tsv_row(
    buf: &mut Vec<u8>,
    ch: &QueryStructureChainDto,
) -> anyhow::Result<()> {
    writeln!(
        buf,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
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
    )?;
    Ok(())
}

fn write_cli_query_vaults_tsv(
    buf: &mut Vec<u8>,
    rep: &QueryVaultsReportDto,
    parsed_cols: Option<&[pvault_query::dsl::SelectColumn]>,
) -> anyhow::Result<()> {
    if let Some(cols) = parsed_cols {
        let header: Vec<&str> = cols.iter().map(|c| c.as_str()).collect();
        writeln!(buf, "{}", header.join("\t"))?;
        for (i, rec) in rep.summary.records.iter().enumerate() {
            let seq = rep
                .sequences
                .as_deref()
                .and_then(|s| s.get(i))
                .map(String::as_str);
            let row: Vec<String> = cols
                .iter()
                .map(|&c| format_projected_vault_tsv_cell(rec, c, seq))
                .collect();
            writeln!(buf, "{}", row.join("\t"))?;
        }
        return Ok(());
    }
    writeln!(
        buf,
        "vault\tseq_id\tcluster_id\taccession\tseq_len\ttax_id\tgravy\tpi\tdescription"
    )?;
    for rec in &rep.summary.records {
        writeln!(
            buf,
            "{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{}",
            rec.vault.as_deref().unwrap_or(&rep.target),
            rec.seq_id,
            rec.cluster_id,
            rec.accession,
            rec.seq_len,
            rec.tax_id.map_or_else(String::new, |v| v.to_string()),
            rec.biophysics.gravy,
            rec.biophysics.pi,
            rec.description.replace(['\t', '\n', '\r'], " "),
        )?;
    }
    Ok(())
}

fn format_cli_query_vaults_output(
    format: CliOutputFormat,
    raw_stmt: &str,
    rep: &QueryVaultsReportDto,
    catalog: &VaultCatalog<LocalMmapStorage>,
) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::new();
    let parsed_cols = rep
        .selected_columns
        .as_deref()
        .map(parse_select_columns)
        .transpose()?;
    match format {
        CliOutputFormat::Json => {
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
                "query": raw_stmt.trim(),
                "matched_seq_count": rep.summary.matched_seq_count,
                "matched_cluster_count": rep.summary.matched_cluster_count,
                "offset": rep.summary.offset,
                "limit": rep.summary.limit,
                "returned_count": rep.summary.records.len(),
                "sort": rep.sort_chain,
                "float_precision": rep.float_precision.as_str(),
                "has_more": rep.summary.has_more,
                "length_bucket_histogram": rep.summary.length_bucket_histogram,
                "top_tax_ids": rep.summary.top_tax_ids,
                "top_superkingdoms": rep.summary.top_superkingdoms,
                "records": records_val,
            });
            if let Some(ref cols) = rep.selected_columns {
                val["selected_columns"] = serde_json::json!(cols);
            }
            writeln!(buf, "{}", serde_json::to_string_pretty(&val)?)?;
        }
        CliOutputFormat::Tsv | CliOutputFormat::BlastM8 => {
            write_cli_query_vaults_tsv(&mut buf, rep, parsed_cols.as_deref())?;
        }
        CliOutputFormat::Fasta | CliOutputFormat::A3m => {
            for rec in &rep.summary.records {
                let v_key = rec.vault.as_deref().unwrap_or(&rep.target);
                let seq: String = catalog
                    .resolve_single_named_vault(v_key)
                    .and_then(|(_, svc)| {
                        SeqId::new(rec.seq_id)
                            .and_then(|sid| svc.reader().decode_sequence(sid).ok())
                    })
                    .map(|rs| {
                        rs.into_iter()
                            .map(|r| char::from(r.to_ascii_upper()))
                            .collect()
                    })
                    .unwrap_or_default();
                writeln!(
                    buf,
                    ">{} {} seq_id={} cluster_id={} len={}",
                    rec.accession, rec.description, rec.seq_id, rec.cluster_id, rec.seq_len
                )?;
                writeln!(buf, "{seq}")?;
            }
        }
    }
    Ok(buf)
}

pub(crate) fn cmd_query(args: &QueryArgs, explicit_p3d: Option<&Path>) -> anyhow::Result<()> {
    let stmt = QueryStatement::parse(&args.statement)?;
    let vault_paths = collect_cli_query_vault_paths(args)?;
    let p3d_opt = resolve_cli_query_p3d(args, &vault_paths, explicit_p3d)?;
    let histograms = if matches!(args.format, CliOutputFormat::Json) {
        FilterHistogramPolicy::IncludeHistograms
    } else {
        FilterHistogramPolicy::SkipHistograms
    };
    let opts = QueryStatementExecOptions {
        explain: args.explain,
        default_limit: pvault_query::dsl::DEFAULT_FILTER_PAGE_LIMIT,
        max_limit: pvault_query::dsl::MAX_FILTER_PAGE_LIMIT,
        histograms,
        float_precision: args.float_precision.map(Into::into),
    };

    if matches!(stmt.from, QueryFromTarget::Structures) {
        let Some(p3d) = p3d_opt else {
            anyhow::bail!(
                "FROM structures requires an attached .p3d structure vault (pass --p3d <structures.p3d> or --data-dir <dir>)"
            );
        };
        let mut rel_svcs: Vec<VaultService<LocalMmapStorage>> =
            Vec::with_capacity(vault_paths.len());
        for vp in &vault_paths {
            rel_svcs.push(open_vault_service(vp, explicit_p3d)?);
        }
        let rel_refs: Vec<&VaultService<LocalMmapStorage>> = rel_svcs.iter().collect();
        let outcome =
            execute_structures_query_statement(&p3d, &rel_refs, &stmt, &args.statement, opts)?;
        let bytes = match outcome {
            QueryStatementOutcome::Explain {
                target,
                statement,
                plan,
            } => {
                let mut out = serde_json::to_vec_pretty(&serde_json::json!({
                    "kind": "explain",
                    "target": target,
                    "query": statement,
                    "explain": true,
                    "plan": plan,
                }))?;
                out.push(b'\n');
                out
            }
            QueryStatementOutcome::Structures(rep) => {
                format_cli_query_structures_output(args.format, &args.statement, &p3d, &rep)?
            }
            QueryStatementOutcome::Vaults(_) => unreachable!("FROM structures never yields Vaults"),
        };
        return write_cli_query_bytes(args.output.as_deref(), &bytes);
    }

    if vault_paths.is_empty() {
        anyhow::bail!(
            "Provide at least one --vault <path.pvault> or --data-dir <dir> for '{}'",
            args.statement.trim()
        );
    }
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
    let outcome = catalog.execute_query_statement(&args.statement, opts)?;
    let bytes = match outcome {
        QueryStatementOutcome::Explain {
            target,
            statement,
            plan,
        } => {
            let mut out = serde_json::to_vec_pretty(&serde_json::json!({
                "kind": "explain",
                "target": target,
                "query": statement,
                "explain": true,
                "plan": plan,
            }))?;
            out.push(b'\n');
            out
        }
        QueryStatementOutcome::Vaults(rep) => {
            format_cli_query_vaults_output(args.format, &args.statement, &rep, &catalog)?
        }
        QueryStatementOutcome::Structures(_) => unreachable!("FROM vaults never yields Structures"),
    };
    write_cli_query_bytes(args.output.as_deref(), &bytes)
}
