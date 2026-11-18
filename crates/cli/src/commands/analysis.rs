//! Lookup, Metadata Filter, Ancestral Sequence Reconstruction, and MSA Export CLI Handlers.

use super::{open_vault_group, open_vault_service};
use crate::{AsrArgs, CliLookupFormat, CliOutputFormat, FilterArgs, LookupArgs, MsaArgs};
use pvault_core::types::{
    CanonicalSpan0, CentroidCol, Percentage, PercentageRange, QueryCol, Residue, SeqId, Span0,
};
use pvault_query::dsl::{FilterPageRequest, FilterSortChain, FilterSortOrder};
use pvault_query::reader::{
    AsrSubstitutionModel, ClusterFacetFilter, ColumnConstraint, LookupQuery, MsaExportQuery,
    MsaProjectionMode, MsaSubsamplingMode, TreeAlgorithm, TreeLeafLimit, TreeNodeId,
    VaultExportExt,
};
use pvault_query::service::{
    FederatedDedupMode, MetadataFilterSpec, SequenceLookupRecordDto, VaultGroup,
};
use pvault_storage::backend::LocalMmapStorage;
use std::fs::File;
use std::io::{BufWriter, Write};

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
    let page_limit = u16::try_from(args.limit).unwrap_or(u16::MAX);
    let mut interactive_page = FilterPageRequest::new_interactive(args.offset, Some(page_limit));
    if let Some(chain) = sort_chain {
        interactive_page = interactive_page.with_sort_chain(chain);
    }
    let export_limit = if args.all || args.limit > u32::from(u16::MAX) {
        u16::MAX
    } else {
        page_limit
    };
    let mut export_page = FilterPageRequest::new(args.offset, export_limit, interactive_page.sort);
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

    let page = if matches!(args.format, CliOutputFormat::Json) && !args.all {
        interactive_page
    } else {
        let mut summary_page = FilterPageRequest::summary_only();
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
                            .with_sort(effective_chain.primary());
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
