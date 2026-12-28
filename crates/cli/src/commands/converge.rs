//! Analytical CTMC Convergence (`CSUBST`) & `DIVERGE v4` Site Rate-Shift CLI Subcommand (`pvault converge`).

use super::open_vault_service;
use crate::{CliContrastFormat, ConvergeArgs};
use pvault_query::reader::{
    EvolutionaryDistanceMetric, NewickInternalLabelMode, TreeAlgorithm, TreeLeafLimit,
};
use pvault_query::service::{
    ConvergenceRunOptions, CrossClusterQueryContext, MetadataFilterSpec, format_convergence_text,
    format_convergence_tsv, resolve_clade_or_outgroup_bitmap, resolve_outgroup_spec,
};
use std::io::Write;

fn base_run_options(args: &ConvergeArgs) -> ConvergenceRunOptions<'_> {
    let algorithm = TreeAlgorithm::parse(Some(&args.algorithm));
    let metric = args
        .metric
        .as_deref()
        .map_or(EvolutionaryDistanceMetric::LgGamma4Ml, |m| {
            EvolutionaryDistanceMetric::parse(Some(m))
        });
    let max_leaves = TreeLeafLimit::new_clamped(args.max_leaves);
    let newick_label_mode = if args.newick_support {
        NewickInternalLabelMode::Support
    } else {
        NewickInternalLabelMode::NodeId
    };
    ConvergenceRunOptions {
        algorithm,
        metric,
        max_leaves,
        top_k: args.top_k,
        newick_label_mode,
        outgroup: None,
        foreground_bm: None,
        background_bm: None,
        foreground_label: args.foreground.as_deref(),
        background_label: args.background.as_deref(),
    }
}

fn run_query_converge(
    service: &pvault_query::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    args: &ConvergeArgs,
    query_seq: &str,
    where_spec: &MetadataFilterSpec,
) -> anyhow::Result<pvault_query::reader::ConvergenceReportDto> {
    let (residues, hits, mut cand_bm) =
        service.resolve_cross_cluster_search_context(query_seq, where_spec)?;
    let fg_bm = args
        .foreground
        .as_deref()
        .map(|s| resolve_clade_or_outgroup_bitmap(service, s, None))
        .transpose()?;
    let bg_bm = args
        .background
        .as_deref()
        .map(|s| resolve_clade_or_outgroup_bitmap(service, s, None))
        .transpose()?;
    let og_spec = resolve_outgroup_spec(service, args.outgroup.as_deref(), None)?;
    if let Some(ref f) = fg_bm {
        cand_bm |= f;
    }
    if let Some(ref b) = bg_bm {
        cand_bm |= b;
    }
    if let Some(og_bm) = og_spec.as_ref().and_then(|o| o.matched_seq_ids.as_ref()) {
        cand_bm |= og_bm;
    }
    let ctx =
        CrossClusterQueryContext::provenance_query(&residues, "query", &hits, Some(&cand_bm), None);
    let mut opts = base_run_options(args);
    opts.outgroup = og_spec.as_ref();
    opts.foreground_bm = fg_bm.as_ref();
    opts.background_bm = bg_bm.as_ref();
    service.scan_cross_cluster_convergence(&ctx, &opts)
}

pub(crate) fn cmd_converge(
    args: &ConvergeArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let service = open_vault_service(&args.vault, explicit_p3d)?;
    let where_spec = MetadataFilterSpec::parse_where(args.where_clause.as_deref())?;
    let where_bm = service.resolve_candidate_bitmap(&where_spec)?;
    let target_trimmed = args
        .target
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let is_explicit_union = target_trimmed.is_some_and(|t| t.eq_ignore_ascii_case("union"));

    let report = if let Some(ref query_seq) = args.query {
        anyhow::ensure!(
            target_trimmed.is_none() && args.anchor.is_none(),
            "Specify either --query or --target/--anchor, not both"
        );
        run_query_converge(&service, args, query_seq, &where_spec)?
    } else if target_trimmed.is_none() || is_explicit_union {
        let explicit_anchor = args
            .anchor
            .as_deref()
            .map(|raw| {
                let sel = super::contrast::parse_target_selector(raw)?;
                service.reader().resolve_cluster(sel)
            })
            .transpose()?;
        let fg_bm = args
            .foreground
            .as_deref()
            .map(|s| resolve_clade_or_outgroup_bitmap(&service, s, None))
            .transpose()?;
        let bg_bm = args
            .background
            .as_deref()
            .map(|s| resolve_clade_or_outgroup_bitmap(&service, s, None))
            .transpose()?;
        let og_spec = resolve_outgroup_spec(&service, args.outgroup.as_deref(), None)?;
        let mut opts = base_run_options(args);
        opts.outgroup = og_spec.as_ref();
        opts.foreground_bm = fg_bm.as_ref();
        opts.background_bm = bg_bm.as_ref();
        service.scan_union_convergence(where_bm.as_ref(), explicit_anchor, &opts)?
    } else {
        anyhow::ensure!(
            args.anchor.is_none(),
            "--anchor applies only to multi-cluster union convergence (use --target union or omit --target)"
        );
        let sel = super::contrast::parse_target_selector(target_trimmed.unwrap_or_default())?;
        let cid = service.reader().resolve_cluster(sel)?;
        let fg_bm = args
            .foreground
            .as_deref()
            .map(|s| resolve_clade_or_outgroup_bitmap(&service, s, Some(cid)))
            .transpose()?;
        let bg_bm = args
            .background
            .as_deref()
            .map(|s| resolve_clade_or_outgroup_bitmap(&service, s, Some(cid)))
            .transpose()?;
        let og_spec = resolve_outgroup_spec(&service, args.outgroup.as_deref(), Some(cid))?;
        let mut opts = base_run_options(args);
        opts.outgroup = og_spec.as_ref();
        opts.foreground_bm = fg_bm.as_ref();
        opts.background_bm = bg_bm.as_ref();
        service.scan_single_cluster_convergence(sel, where_bm.as_ref(), &opts)?
    };

    let mut out = std::io::stdout().lock();
    match args.format {
        CliContrastFormat::Json => {
            writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
        }
        CliContrastFormat::Tsv => {
            write!(out, "{}", format_convergence_tsv(&report))?;
        }
        CliContrastFormat::Text => {
            write!(out, "{}", format_convergence_text(&report))?;
        }
    }
    Ok(())
}
