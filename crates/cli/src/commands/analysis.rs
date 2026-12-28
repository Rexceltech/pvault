//! Lookup, Ancestral Sequence Reconstruction, and MSA Export CLI Handlers.

use super::{open_vault_group, open_vault_service};
use crate::{AsrArgs, CliLookupFormat, LookupArgs, MsaArgs};
use pvault_core::types::{CentroidCol, QueryCol, Residue, SeqId, Span0};
use pvault_query::reader::{
    AsrSubstitutionModel, ClusterFacetFilter, ColumnConstraint, EvolutionaryDistanceMetric,
    LookupQuery, MsaExportQuery, MsaProjectionMode, MsaSubsamplingMode, TreeAlgorithm,
    TreeLeafLimit, TreeNodeId, VaultExportExt,
};
use pvault_query::service::{
    AncestralNodeRequest, ClonePruneCeiling, CrossClusterInspectOptions, CrossClusterMsaOptions,
    CrossClusterQueryContext, FederatedDedupMode, LookupEnrichment, MetadataFilterSpec,
    QueryFrameMsaFilter, SequenceLookupRecordDto, SingleClusterQueryMsaRequest, VaultGroup,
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
                    b.canonical_span.map_or(1, |s| s.start().get()),
                    b.canonical_span.map_or(b.seq_len, |s| s.end().get()),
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

    let default_enrichment = match args.format {
        CliLookupFormat::Fasta | CliLookupFormat::Tsv => LookupEnrichment::FastSoa,
        CliLookupFormat::Json => LookupEnrichment::ExactBiophysics,
    };
    let enrichment = args
        .enrichment
        .map_or(default_enrichment, LookupEnrichment::from);
    let records = group.lookup(
        query,
        FederatedDedupMode::DeduplicateByAccessionAndLength,
        enrichment,
    )?;
    if let Some(ref acc) = args.target.accession
        && let Some(omission) = group.exact_fallback_domain_omission(acc, &records)
    {
        eprintln!(
            "Hint ({} additional domain(s) omitted): {}",
            omission.additional_domains_omitted,
            omission.format_hint(acc, true)
        );
    }

    write_lookup_records(&records, args.format, &mut out)
}

fn run_union_asr(
    service: &pvault_query::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    args: &AsrArgs,
    where_spec: &MetadataFilterSpec,
    algorithm: TreeAlgorithm,
    node_id: Option<TreeNodeId>,
    max_leaves: TreeLeafLimit,
    model: AsrSubstitutionModel,
) -> anyhow::Result<(
    pvault_query::reader::AncestralNodeReconstruction,
    &'static str,
    &'static str,
    Option<f32>,
)> {
    let mut cand_bm = service
        .resolve_candidate_bitmap(where_spec)?
        .ok_or_else(|| {
            anyhow::anyhow!("--where must narrow sequences for multi-cluster union ASR/phylogeny")
        })?;
    let og_spec =
        pvault_query::service::resolve_outgroup_spec(service, args.outgroup.as_deref(), None)?;
    if let Some(og_bm) = og_spec.as_ref().and_then(|o| o.matched_seq_ids.as_ref()) {
        cand_bm |= og_bm;
    }
    let explicit_anchor = args
        .anchor
        .as_deref()
        .map(|raw| {
            let sel = super::contrast::parse_target_selector(raw)?;
            service.reader().resolve_cluster(sel)
        })
        .transpose()?;
    let metric = args
        .metric
        .as_deref()
        .map_or(EvolutionaryDistanceMetric::LgGamma4Ml, |m| {
            EvolutionaryDistanceMetric::parse(Some(m))
        });
    let opts = CrossClusterInspectOptions {
        top_k_cols: 8,
        algorithm,
        metric,
        max_leaves,
        node_id,
        asr_model: Some(model),
        slice_subclade: true,
        outgroup: og_spec
            .as_ref()
            .map(pvault_query::reader::OwnedOutgroupSpec::as_borrowed),
        ..CrossClusterInspectOptions::default()
    };
    let outcome = service.inspect_union_clusters(
        &pvault_query::service::CrossClusterUnionAnchorSpec {
            candidate_seqs: &cand_bm,
            explicit_anchor,
        },
        &opts,
    )?;
    let asr = outcome
        .asr
        .ok_or_else(|| anyhow::anyhow!("Failed to reconstruct ancestral node"))?;
    Ok((
        asr,
        outcome.tree.alignment_basis.as_str(),
        outcome.tree.metric.as_str(),
        outcome.tree.saturated_pair_fraction,
    ))
}

fn run_query_asr(
    service: &pvault_query::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    args: &AsrArgs,
    query_seq: &str,
    where_spec: &MetadataFilterSpec,
    model: AsrSubstitutionModel,
) -> anyhow::Result<(
    pvault_query::reader::AncestralNodeReconstruction,
    &'static str,
    &'static str,
    Option<f32>,
)> {
    if args.target.cluster_id.is_some() || args.target.family.is_some() || args.anchor.is_some() {
        anyhow::bail!("Specify either --query or --cluster-id/--family/--anchor, not both");
    }
    let metric = args
        .metric
        .as_deref()
        .map_or(EvolutionaryDistanceMetric::LgGamma4Ml, |m| {
            EvolutionaryDistanceMetric::parse(Some(m))
        });
    let (residues, hits, mut cand_bm) =
        service.resolve_cross_cluster_search_context(query_seq, where_spec)?;
    let og_spec =
        pvault_query::service::resolve_outgroup_spec(service, args.outgroup.as_deref(), None)?;
    if let Some(og_bm) = og_spec.as_ref().and_then(|o| o.matched_seq_ids.as_ref()) {
        cand_bm |= og_bm;
    }
    let ctx =
        CrossClusterQueryContext::provenance_query(&residues, "query", &hits, Some(&cand_bm), None);
    let opts = CrossClusterInspectOptions {
        top_k_cols: 8,
        algorithm: TreeAlgorithm::parse(Some(&args.algorithm)),
        metric,
        max_leaves: TreeLeafLimit::new_clamped(args.max_leaves),
        node_id: args.node.and_then(TreeNodeId::new),
        asr_model: Some(model),
        slice_subclade: true,
        outgroup: og_spec
            .as_ref()
            .map(pvault_query::reader::OwnedOutgroupSpec::as_borrowed),
        ..CrossClusterInspectOptions::default()
    };
    let outcome = service.inspect_cross_cluster_query(&ctx, &opts)?;
    let asr = outcome
        .asr
        .ok_or_else(|| anyhow::anyhow!("Failed to reconstruct ancestral node"))?;
    Ok((
        asr,
        outcome.tree.alignment_basis.as_str(),
        outcome.tree.metric.as_str(),
        outcome.tree.saturated_pair_fraction,
    ))
}

pub(crate) fn cmd_asr(
    args: &AsrArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let model = AsrSubstitutionModel::try_parse(&args.model)?;
    let service = open_vault_service(&args.vault, explicit_p3d)?;
    let algorithm = TreeAlgorithm::parse(Some(&args.algorithm));
    let node_id = args.node.and_then(TreeNodeId::new);
    let max_leaves = TreeLeafLimit::new_clamped(args.max_leaves);
    let where_spec = MetadataFilterSpec::parse_where(args.where_clause.as_deref())?;

    let (asr, alignment_basis, metric, saturated_pair_fraction) = if let Some(ref query_seq) =
        args.query
    {
        run_query_asr(&service, args, query_seq, &where_spec, model)?
    } else if args.target.cluster_id.is_none()
        && args.target.family.is_none()
        && args
            .where_clause
            .as_deref()
            .is_some_and(|w| !w.trim().is_empty())
    {
        run_union_asr(
            &service,
            args,
            &where_spec,
            algorithm,
            node_id,
            max_leaves,
            model,
        )?
    } else {
        anyhow::ensure!(
            args.anchor.is_none(),
            "--anchor applies only to multi-cluster union --where ASR (omit --cluster-id/--family)"
        );
        let selector = args.target.to_selector()?;
        let cid = service.reader().resolve_cluster(selector)?;
        let candidate_bm = service.resolve_candidate_bitmap(&where_spec)?;
        let og_spec = pvault_query::service::resolve_outgroup_spec(
            &service,
            args.outgroup.as_deref(),
            Some(cid),
        )?;
        let metric = EvolutionaryDistanceMetric::parse(args.metric.as_deref());
        let asr = service.reconstruct_ancestral_node_with_spec(&AncestralNodeRequest {
            selector,
            filtered_seqs: candidate_bm.as_ref(),
            node_id,
            algorithm,
            metric,
            max_leaves,
            model,
            outgroup: og_spec
                .as_ref()
                .map(pvault_query::reader::OwnedOutgroupSpec::as_borrowed),
        })?;
        (
            asr,
            pvault_query::reader::TreeAlignmentBasis::SingleClusterMsa.as_str(),
            metric.as_str(),
            None,
        )
    };

    write_asr_output(
        &asr,
        alignment_basis,
        metric,
        saturated_pair_fraction,
        args.json,
    )
}

fn write_asr_output(
    asr: &pvault_query::reader::AncestralNodeReconstruction,
    alignment_basis: &str,
    metric: &str,
    saturated_pair_fraction: Option<f32>,
    as_json: bool,
) -> anyhow::Result<()> {
    if as_json {
        let ambiguous_columns = asr.ambiguous_columns();
        let mut val = serde_json::json!({
            "node_id": asr.node_id.get(),
            "model": asr.model.as_str(),
            "metric": metric,
            "alignment_basis": alignment_basis,
            "mean_posterior_prob": asr.mean_posterior_prob,
            "ambiguous_column_count": asr.ambiguous_column_count,
            "ancestral_fasta_sequence": asr.ancestral_fasta_sequence,
            "alt_all_fasta_sequence": asr.alt_all_fasta_sequence,
            "alt_all_substituted_count": asr.alt_all_substituted_count,
            "alt_all_criterion": asr.alt_all_criterion,
            "ambiguous_columns": ambiguous_columns,
        });
        if let Some(sat) = saturated_pair_fraction {
            val["saturated_pair_fraction"] = serde_json::Value::from(sat);
        }
        println!("{}", serde_json::to_string_pretty(&val)?);
    } else {
        println!(
            ">ancestral_node_{} model={} metric={} basis={} mean_posterior={:.3} ambiguous_cols={}\n{}",
            asr.node_id.get(),
            asr.model.as_str(),
            metric,
            alignment_basis,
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

fn cmd_msa_cross_cluster(
    service: &pvault_query::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    args: &MsaArgs,
    query_seq: &str,
    where_spec: &MetadataFilterSpec,
    subsampling: MsaSubsamplingMode,
    sdp_rules: &[ColumnConstraint],
    query_filter: QueryFrameMsaFilter,
) -> anyhow::Result<()> {
    let (residues, hits, cand_bm) =
        service.resolve_cross_cluster_search_context(query_seq, where_spec)?;
    let clone_prune_ceiling = match subsampling {
        MsaSubsamplingMode::TopIdentity => ClonePruneCeiling::Disabled,
        MsaSubsamplingMode::MaxDiversityHhfilter {
            max_seq_identity, ..
        } => ClonePruneCeiling::from_max_id(max_seq_identity.get()),
        MsaSubsamplingMode::SubCladeAfCluster { .. } => ClonePruneCeiling::Default90Within95Bucket,
    };
    let max_sequences = args
        .max_seqs
        .unwrap_or_else(|| std::num::NonZeroU32::new(512).unwrap_or(std::num::NonZeroU32::MIN));
    let outcome = service.materialize_cross_cluster_msa(
        &CrossClusterQueryContext::provenance_query(
            &residues,
            "query",
            &hits,
            Some(&cand_bm),
            None,
        ),
        &CrossClusterMsaOptions {
            max_sequences,
            subsampling,
            clone_prune_ceiling,
            header_format: args.headers.into(),
            sdp_constraints: sdp_rules,
            min_query_pct_id: query_filter
                .min_query_pct_id
                .map(pvault_core::types::Percentage::get),
            min_query_cov: query_filter
                .min_query_cov
                .map(pvault_core::types::Percentage::get),
        },
    )?;
    if !query_filter.is_active() && where_spec.expr.references_centroid_similarity() {
        eprintln!(
            "Note: --where pct_id/cov filters members relative to each cluster centroid, not --query. Pass --min-query-pct-id / --min-query-cov (0..=100) for query-frame filtering."
        );
    }
    let detail = if query_filter.is_active() || outcome.query_filter_dropped_count > 0 {
        format!(
            "{} clusters, {} dropped by query-frame filter",
            outcome.cluster_count, outcome.query_filter_dropped_count
        )
    } else {
        format!("{} clusters", outcome.cluster_count)
    };
    write_msa_slab_output(&args.output, &outcome.slab, &detail)
}

fn write_msa_slab_output(
    output_path: &std::path::Path,
    slab: &pvault_query::reader::export::ExportedA3mSlab,
    detail: &str,
) -> anyhow::Result<()> {
    let out_file = File::create(output_path)?;
    let mut writer = BufWriter::with_capacity(256 * 1024, out_file);
    writer.write_all(&pvault_query::reader::format_exported_a3m_slab_bytes(
        slab, None,
    ))?;
    writer.flush()?;
    println!(
        "Wrote {} aligned sequences ({detail}) to {}",
        slab.len(),
        output_path.display()
    );
    Ok(())
}

fn cmd_msa_single_cluster_query_filtered(
    service: &pvault_query::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    output_path: &std::path::Path,
    has_cols: bool,
    req: &SingleClusterQueryMsaRequest<'_>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        !req.query_residues.is_empty(),
        "--min-query-pct-id / --min-query-cov require --query <SEQ>; for centroid-anchored single-cluster exports use --where 'pct_id >= ... AND cov >= ...' instead"
    );
    anyhow::ensure!(
        !has_cols,
        "--min-query-pct-id / --min-query-cov require full-query projection and cannot be combined with --cols"
    );
    let (slab, dropped) = service.materialize_single_cluster_query_filtered_msa(req)?;
    write_msa_slab_output(
        output_path,
        &slab,
        &format!(
            "cluster_id={}, {dropped} dropped by query-frame filter",
            req.cluster_id.get()
        ),
    )
}

fn cmd_msa_union(
    service: &pvault_query::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    args: &MsaArgs,
    where_spec: &MetadataFilterSpec,
    subsampling: MsaSubsamplingMode,
    sdp_rules: &[ColumnConstraint],
    query_filter: QueryFrameMsaFilter,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        !query_filter.is_active(),
        "--min-query-pct-id / --min-query-cov require --query <SEQ>"
    );
    anyhow::ensure!(
        args.cols.is_none(),
        "--cols is not supported on multi-cluster union `pvault msa`"
    );
    let cand_bm = service
        .resolve_candidate_bitmap(where_spec)?
        .ok_or_else(|| {
            anyhow::anyhow!("--where must narrow sequences for multi-cluster union `pvault msa`")
        })?;
    let explicit_anchor = args
        .anchor
        .as_deref()
        .map(|raw| {
            let sel = super::contrast::parse_target_selector(raw)?;
            service.reader().resolve_cluster(sel)
        })
        .transpose()?;
    let clone_prune_ceiling = match subsampling {
        MsaSubsamplingMode::TopIdentity => ClonePruneCeiling::Disabled,
        MsaSubsamplingMode::MaxDiversityHhfilter {
            max_seq_identity, ..
        } => ClonePruneCeiling::from_max_id(max_seq_identity.get()),
        MsaSubsamplingMode::SubCladeAfCluster { .. } => ClonePruneCeiling::Default90Within95Bucket,
    };
    let max_sequences = args
        .max_seqs
        .unwrap_or_else(|| std::num::NonZeroU32::new(512).unwrap_or(std::num::NonZeroU32::MIN));
    let outcome = service.materialize_union_msa(
        &pvault_query::service::CrossClusterUnionAnchorSpec {
            candidate_seqs: &cand_bm,
            explicit_anchor,
        },
        &CrossClusterMsaOptions {
            max_sequences,
            subsampling,
            clone_prune_ceiling,
            header_format: args.headers.into(),
            sdp_constraints: sdp_rules,
            min_query_pct_id: None,
            min_query_cov: None,
        },
    )?;
    let abstained_note = outcome
        .abstained_clusters
        .as_ref()
        .map_or_else(String::new, |a| {
            format!(", {} abstained", a.total_abstained_clusters)
        });
    let detail = format!(
        "union anchor={}, {} clusters ({} evaluated{abstained_note})",
        outcome
            .anchor_cluster_id
            .map_or_else(|| "-".to_owned(), |c| c.to_string()),
        outcome.cluster_count,
        outcome.clusters_evaluated
    );
    write_msa_slab_output(&args.output, &outcome.slab, &detail)
}

pub(crate) fn cmd_msa(
    args: &MsaArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let query_filter =
        QueryFrameMsaFilter::try_from_raw(args.min_query_pct_id, args.min_query_cov)?;
    let service = open_vault_service(&args.vault, explicit_p3d)?;

    let where_spec = MetadataFilterSpec::parse_where(args.where_clause.as_deref())?;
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

    // Cross-cluster query-anchored MSA when `--query` is supplied without `--cluster-id`/`--family`.
    if args.target.cluster_id.is_none()
        && args.target.family.is_none()
        && let Some(ref query_seq) = args.query
    {
        anyhow::ensure!(
            args.anchor.is_none(),
            "--anchor cannot be combined with --query on `pvault msa`"
        );
        anyhow::ensure!(
            !(query_filter.is_active() && args.cols.is_some()),
            "--min-query-pct-id / --min-query-cov require full-query projection and cannot be combined with --cols"
        );
        return cmd_msa_cross_cluster(
            &service,
            args,
            query_seq,
            &where_spec,
            subsampling,
            &sdp_rules,
            query_filter,
        );
    }

    // Multi-cluster union MSA when `--where` is supplied without `--cluster-id`/`--family`/`--query`.
    if args.target.cluster_id.is_none()
        && args.target.family.is_none()
        && args.query.is_none()
        && args
            .where_clause
            .as_deref()
            .is_some_and(|w| !w.trim().is_empty())
    {
        return cmd_msa_union(
            &service,
            args,
            &where_spec,
            subsampling,
            &sdp_rules,
            query_filter,
        );
    }

    anyhow::ensure!(
        args.anchor.is_none(),
        "--anchor applies only to multi-cluster union --where `pvault msa` (omit --cluster-id/--family)"
    );
    cmd_msa_single_cluster(
        &service,
        args,
        &where_spec,
        subsampling,
        &sdp_rules,
        query_filter,
    )
}

fn cmd_msa_single_cluster(
    service: &pvault_query::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    args: &MsaArgs,
    where_spec: &MetadataFilterSpec,
    subsampling: MsaSubsamplingMode,
    sdp_rules: &[ColumnConstraint],
    query_filter: QueryFrameMsaFilter,
) -> anyhow::Result<()> {
    let reader = service.reader();
    let selector = args.target.to_selector()?;
    let cluster_id = reader.resolve_cluster(selector)?;
    let candidate_bm = service.resolve_candidate_bitmap(where_spec)?;
    let q_res: Vec<Residue> = args.query.as_deref().map_or_else(Vec::new, |q| {
        q.bytes().filter_map(Residue::from_ascii).collect()
    });
    if query_filter.is_active() {
        return cmd_msa_single_cluster_query_filtered(
            service,
            &args.output,
            args.cols.is_some(),
            &SingleClusterQueryMsaRequest {
                cluster_id,
                query_residues: &q_res,
                filter: ClusterFacetFilter {
                    candidate_seqs: candidate_bm.as_ref(),
                    ..Default::default()
                },
                sdp_constraints: sdp_rules,
                max_rows: args.max_seqs,
                header_format: args.headers.into(),
                subsampling,
                query_filter,
            },
        );
    }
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

    let export_query = MsaExportQuery {
        cluster_id,
        mode,
        filter: ClusterFacetFilter {
            candidate_seqs: candidate_bm.as_ref(),
            ..Default::default()
        },
        prosite_pattern: None,
        sdp_constraints: sdp_rules,
        max_rows: args.max_seqs,
        header_format: args.headers.into(),
    };

    let slab = reader.export_cluster_a3m_subsampled_slab(&export_query, subsampling)?;
    write_msa_slab_output(
        &args.output,
        &slab,
        &format!("cluster_id={}", cluster_id.get()),
    )
}
