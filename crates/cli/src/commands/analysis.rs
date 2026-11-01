//! Lookup, Metadata Filter, Ancestral Sequence Reconstruction, and MSA Export CLI Handlers.

use super::{open_vault_service, open_vault_services};
use crate::{AsrArgs, CliLookupFormat, CliOutputFormat, FilterArgs, LookupArgs, MsaArgs};
use pvault_core::types::{CentroidPos, ColumnWindow, Percentage, PercentageRange, Residue, SeqId};
use pvault_query::dsl::FilterPageRequest;
use pvault_query::reader::{
    AsrSubstitutionModel, ClusterFacetFilter, ClusterSelector, ColumnConstraint, LookupQuery,
    MsaExportQuery, MsaProjectionMode, MsaSubsamplingMode, TreeAlgorithm, TreeLeafLimit,
    TreeNodeId, VaultExportExt,
};
use pvault_query::service::{
    FederatedDedupMode, MetadataFilterSpec, SequenceLookupRecordDto, VaultService,
    federated_export_filtered_fasta, federated_filter_metadata_with_summary, federated_lookup,
    federated_materialize_filtered_seq_page, federated_resolve_domain_architecture,
};
use pvault_storage::backend::LocalMmapStorage;
use std::fs::File;
use std::io::{BufWriter, Write};

fn run_lookup_domain_architecture(
    services: &[(String, VaultService<LocalMmapStorage>)],
    dom_stem: &str,
    format: CliLookupFormat,
    out: &mut impl Write,
) -> anyhow::Result<()> {
    let arch = if services.len() == 1 {
        services[0].1.resolve_domain_architecture(dom_stem)?
    } else {
        let refs: Vec<(&str, VaultService<LocalMmapStorage>)> = services
            .iter()
            .map(|(n, s)| (n.as_str(), s.clone()))
            .collect();
        federated_resolve_domain_architecture(
            &refs,
            dom_stem,
            FederatedDedupMode::DeduplicateByAccessionAndLength,
        )?
    };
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
                    b.residue_span.map_or(1, |s| s.start.0 + 1),
                    b.residue_span
                        .map_or(b.seq_len, pvault_core::types::ResidueSpan::end_exclusive),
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
                let desc_suffix = if rec.description.is_empty() {
                    String::new()
                } else {
                    format!(" {}", rec.description)
                };
                if let Err(e) = writeln!(
                    out,
                    ">{} seq_id={} cluster_id={} family={} tax={} pct_id={}% cov={}%{}\n{}",
                    rec.accession,
                    rec.seq_id,
                    rec.cluster_id,
                    fam_str,
                    tax_str,
                    rec.pct_id_to_centroid,
                    rec.cov_to_centroid,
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
                writeln!(
                    out,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    rec.seq_id,
                    rec.cluster_id,
                    rec.accession,
                    rec.seq_len,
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
    let services = open_vault_services(&args.vault, explicit_p3d)?;
    let mut out = std::io::stdout().lock();

    if let Some(ref dom_stem) = args.target.domains {
        return run_lookup_domain_architecture(&services, dom_stem, args.format, &mut out);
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
        if services.len() > 1 {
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

    let records = if services.len() == 1 {
        services[0].1.lookup(query)?
    } else {
        let refs: Vec<(&str, VaultService<LocalMmapStorage>)> = services
            .iter()
            .map(|(n, s)| (n.as_str(), s.clone()))
            .collect();
        federated_lookup(
            &refs,
            query,
            FederatedDedupMode::DeduplicateByAccessionAndLength,
        )?
    };

    write_lookup_records(&records, args.format, &mut out)
}

fn cmd_filter_federated(
    args: &FilterArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let services = open_vault_services(&args.vault, explicit_p3d)?;
    let refs: Vec<(&str, VaultService<LocalMmapStorage>)> = services
        .iter()
        .map(|(n, s)| (n.as_str(), s.clone()))
        .collect();
    let page_limit = u16::try_from(args.limit).unwrap_or(u16::MAX);
    let page = FilterPageRequest::new_interactive(args.offset, Some(page_limit));
    let spec = MetadataFilterSpec::parse_where(args.where_clause.as_deref())?.with_page(page);
    let export_limit = if args.all { u16::MAX } else { page_limit };
    let export_page = FilterPageRequest {
        offset: args.offset,
        limit: export_limit,
        sort: spec.page.sort,
    };
    let mut out = std::io::stdout().lock();

    match args.format {
        CliOutputFormat::Json => {
            let mut summary = federated_filter_metadata_with_summary(&refs, &spec)?;
            if args.all {
                let all_records =
                    federated_materialize_filtered_seq_page(&refs, &spec, export_page)?;
                summary.offset = args.offset;
                summary.limit = u16::try_from(all_records.len()).unwrap_or(u16::MAX);
                summary.has_more = false;
                summary.records = all_records;
            }
            writeln!(out, "{}", serde_json::to_string_pretty(&summary)?)?;
        }
        CliOutputFormat::Tsv | CliOutputFormat::BlastM8 => {
            let records = federated_materialize_filtered_seq_page(&refs, &spec, export_page)?;
            for rec in records {
                writeln!(
                    out,
                    "{}\t{}\t{}",
                    rec.seq_id, rec.accession, rec.description
                )?;
            }
        }
        CliOutputFormat::Fasta | CliOutputFormat::A3m => {
            let fasta = federated_export_filtered_fasta(&refs, &spec, export_page)?;
            out.write_all(&fasta)?;
        }
    }
    Ok(())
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
    let page_limit = u16::try_from(args.limit).unwrap_or(u16::MAX);
    let page = if matches!(args.format, CliOutputFormat::Json) && !args.all {
        FilterPageRequest::new_interactive(args.offset, Some(page_limit))
    } else {
        FilterPageRequest::summary_only()
    };

    let spec = MetadataFilterSpec::parse_where(args.where_clause.as_deref())?.with_page(page);

    let mut out = std::io::stdout().lock();

    let start_rank = usize::try_from(args.offset).unwrap_or(usize::MAX);
    let max_take = if args.all {
        usize::MAX
    } else {
        args.limit as usize
    };

    match args.format {
        CliOutputFormat::Json => {
            let mut report = service.filter_metadata_with_summary(&spec)?;
            if args.all {
                let mut all_records = Vec::new();
                let mut cur_off = args.offset;
                while cur_off < report.bitmap.len() {
                    let chunk = service.materialize_filter_page(
                        &report.bitmap,
                        FilterPageRequest::new_interactive(cur_off, Some(500)),
                    )?;
                    if chunk.is_empty() {
                        break;
                    }
                    cur_off = cur_off.saturating_add(chunk.len() as u64);
                    all_records.extend(chunk);
                }
                report.summary.offset = args.offset;
                report.summary.limit = u16::try_from(all_records.len()).unwrap_or(u16::MAX);
                report.summary.has_more = false;
                report.summary.records = all_records;
            }
            writeln!(out, "{}", serde_json::to_string_pretty(&report.summary)?)?;
        }
        CliOutputFormat::Tsv | CliOutputFormat::BlastM8 => {
            let bitmap = service.filter_metadata(&spec)?;
            for raw_id in bitmap.iter().skip(start_rank).take(max_take) {
                if let Some(sid) = SeqId::new(raw_id)
                    && let Ok((acc, desc)) = service.reader().metadata().get_header(sid)
                {
                    writeln!(out, "{raw_id}\t{acc}\t{desc}")?;
                }
            }
        }
        CliOutputFormat::Fasta | CliOutputFormat::A3m => {
            let bitmap = service.filter_metadata(&spec)?;
            let mut cluster_cache = None;
            let mut seq_scratch = Vec::new();
            for raw_id in bitmap.iter().skip(start_rank).take(max_take) {
                if let Some(sid) = SeqId::new(raw_id)
                    && let Ok((acc, desc)) = service.reader().metadata().get_header(sid)
                    && service
                        .reader()
                        .decode_sequence_with_cluster_cache(
                            sid,
                            &mut cluster_cache,
                            &mut seq_scratch,
                        )
                        .is_ok()
                {
                    let seq_str: String = seq_scratch
                        .iter()
                        .map(|r| char::from(r.to_ascii_upper()))
                        .collect();
                    writeln!(out, ">{acc} {desc}\n{seq_str}")?;
                }
            }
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

fn parse_column_window(spec: &str) -> anyhow::Result<ColumnWindow> {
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
        ColumnWindow::from_raw(CentroidPos(start), len)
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
        ColumnWindow::from_raw(CentroidPos(start), len)
            .ok_or_else(|| anyhow::anyhow!("Column window length must be > 0 in '{spec}'"))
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
    let cols = match args.cols.as_deref() {
        Some(s) => Some(parse_column_window(s)?),
        None => None,
    };
    let q_res: Vec<Residue> = args
        .query
        .as_deref()
        .map(|q| q.bytes().filter_map(Residue::from_ascii).collect())
        .unwrap_or_default();
    let mode = if q_res.is_empty() {
        MsaProjectionMode::CentroidAnchored
    } else {
        MsaProjectionMode::QueryProjected(&q_res)
    };
    let subsampling = args
        .subsample
        .as_deref()
        .map_or(Ok(MsaSubsamplingMode::TopIdentity), |s| {
            MsaSubsamplingMode::parse_spec(s, 128)
        })?;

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
        cols,
        max_rows: args.max_seqs,
        header_format: args.headers.into(),
    };

    let mut rows = reader.export_cluster_a3m_subsampled(&export_query, subsampling)?;
    if let Some(ref sdp_spec) = args.sdp {
        let rules = ColumnConstraint::parse_rule_list(sdp_spec)?;
        let matched = service.filter_cluster_by_column_constraints(
            ClusterSelector::ById(cluster_id),
            candidate_bm.as_ref(),
            &rules,
        )?;
        rows.retain(|r| r.seq_id.is_some_and(|sid| matched.contains(sid.get())));
    }

    let out_file = File::create(&args.output)?;
    let mut writer = BufWriter::with_capacity(256 * 1024, out_file);
    for row in &rows {
        writeln!(writer, ">{}", row.header)?;
        writeln!(writer, "{}", row.as_str())?;
    }
    writer.flush()?;

    println!(
        "Wrote {} aligned sequences (cluster_id={}) to {}",
        rows.len(),
        cluster_id.get(),
        args.output.display()
    );
    Ok(())
}
