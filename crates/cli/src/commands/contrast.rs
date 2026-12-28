//! Two-Group Contrastive Specificity-Determining Position (`SDP`) CLI Subcommand (`pvault contrast`).

use super::open_vault_service;
use crate::{CliContrastFormat, ContrastArgs};
use pvault_core::types::ClusterId;
use pvault_query::reader::{ClusterSelector, ColumnOccupancyThreshold};
use pvault_query::service::{
    CladeContrastReportDto, ContrastCladesParams, MetadataFilterSpec, SingleClusterContrastRequest,
    UnionClusterContrastRequest, format_clade_contrast_tsv,
};
use std::io::Write;

pub(crate) fn parse_target_selector(raw: &str) -> anyhow::Result<ClusterSelector<'_>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Cluster selector must specify a numeric cluster_id or family name");
    }
    if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        let raw_id: u32 = trimmed
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid numeric cluster_id '{trimmed}'"))?;
        let cid = ClusterId::new(raw_id)
            .ok_or_else(|| anyhow::anyhow!("Out-of-range cluster_id '{trimmed}'"))?;
        return Ok(ClusterSelector::ById(cid));
    }
    Ok(ClusterSelector::ByFamily(trimmed))
}

fn format_contrast_text(report: &CladeContrastReportDto) -> String {
    let mut out = String::new();
    let _ = std::fmt::Write::write_fmt(
        &mut out,
        format_args!(
            "Contrastive SDP Report | frame={} cluster={} ref={} ({} aa) | min_occ={:.2} tested={} fdr<=0.05={} overlap={}\n",
            report.alignment_frame.as_str(),
            report
                .cluster_id
                .map_or_else(|| "-".to_owned(), |c| c.to_string()),
            report.reference_accession.as_deref().unwrap_or("-"),
            report.reference_len,
            report.min_occupancy,
            report.tested_column_count,
            report.significant_fdr_05_count,
            report.overlap_seq_count,
        ),
    );
    let _ = std::fmt::Write::write_fmt(
        &mut out,
        format_args!(
            "  Group A: '{}' (raw={}, stratified={}, neff={:.2}, basis={})\n",
            report.group_a.label,
            report.group_a.raw_count,
            report.group_a.stratified_count,
            report.group_a.neff,
            report.group_a.neff_basis.as_str(),
        ),
    );
    let _ = std::fmt::Write::write_fmt(
        &mut out,
        format_args!(
            "  Group B: '{}' (raw={}, stratified={}, neff={:.2}, basis={})\n",
            report.group_b.label,
            report.group_b.raw_count,
            report.group_b.stratified_count,
            report.group_b.neff,
            report.group_b.neff_basis.as_str(),
        ),
    );
    let _ = std::fmt::Write::write_fmt(
        &mut out,
        format_args!(
            "  3D Spatial: status={} cofactor_status={} structure={} mapped_cols={} morans_i={} z={}\n",
            report.spatial_3d.status.as_str(),
            report.spatial_3d.cofactor_status.as_str(),
            report
                .spatial_3d
                .structure_accession
                .as_deref()
                .unwrap_or("-"),
            report.spatial_3d.mapped_column_count,
            report
                .spatial_3d
                .morans_i_8a
                .map_or_else(|| "-".to_owned(), |v| format!("{v:.3}")),
            report
                .spatial_3d
                .morans_z_score
                .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}")),
        ),
    );
    out.push_str("col\tref\tjsd_bits\tmi_bits\tg_stat\tp_value\tq_value\tdomA(fA)\tdomB(fB)\tcofactor_dist_A\n");
    for s in &report.top_sdps {
        let ref_ch = s
            .reference_residue
            .map_or('-', pvault_core::types::Residue::to_char);
        let cof = match (
            s.nearest_cofactor_dist_a,
            s.nearest_cofactor_code.as_deref(),
        ) {
            (Some(d), Some(code)) => format!("{d:.2} ({code})"),
            _ => "-".to_owned(),
        };
        let _ = std::fmt::Write::write_fmt(
            &mut out,
            format_args!(
                "{}\t{}\t{:.4}\t{:.4}\t{:.2}\t{:.3e}\t{:.3e}\t{}({:.2})\t{}({:.2})\t{}\n",
                s.col_1based,
                ref_ch,
                s.jsd_bits,
                s.mi_bits,
                s.g_statistic,
                s.p_value,
                s.q_value,
                s.dominant_a.to_char(),
                s.freq_a,
                s.dominant_b.to_char(),
                s.freq_b,
                cof,
            ),
        );
    }
    out
}

pub(crate) fn cmd_contrast(
    args: &ContrastArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let where_a = args.where_a.trim();
    let where_b = args.where_b.trim();
    anyhow::ensure!(
        !where_a.is_empty(),
        "--where-a must be a non-empty WHERE expression"
    );
    anyhow::ensure!(
        !where_b.is_empty(),
        "--where-b must be a non-empty WHERE expression"
    );
    anyhow::ensure!(
        args.min_occupancy.is_finite() && (0.0..=1.0).contains(&args.min_occupancy),
        "--min-occupancy must be a finite float in 0.0..=1.0 (got {})",
        args.min_occupancy
    );

    let service = open_vault_service(&args.vault, explicit_p3d)?;
    let spec_a = MetadataFilterSpec::parse_where(Some(where_a))?;
    let spec_b = MetadataFilterSpec::parse_where(Some(where_b))?;
    let bm_a = service.resolve_candidate_bitmap(&spec_a)?.ok_or_else(|| {
        anyhow::anyhow!("--where-a '{where_a}' resolved to an unconstrained filter")
    })?;
    let bm_b = service.resolve_candidate_bitmap(&spec_b)?.ok_or_else(|| {
        anyhow::anyhow!("--where-b '{where_b}' resolved to an unconstrained filter")
    })?;

    let params = ContrastCladesParams {
        top_k: args.top_k,
        min_occupancy: ColumnOccupancyThreshold::new_clamped(args.min_occupancy),
        ..ContrastCladesParams::default()
    };
    let target_trimmed = args
        .target
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let is_union_target = target_trimmed.is_none_or(|t| t.eq_ignore_ascii_case("union"));

    let outcome = if is_union_target {
        let explicit_anchor = args
            .anchor
            .as_deref()
            .map(|raw| {
                let sel = parse_target_selector(raw)?;
                service.reader().resolve_cluster(sel)
            })
            .transpose()?;
        service.contrast_union_clusters_with_full_sdps(&UnionClusterContrastRequest {
            group_a_seqs: &bm_a,
            group_b_seqs: &bm_b,
            group_a_label: where_a,
            group_b_label: where_b,
            explicit_anchor,
            params,
        })?
    } else {
        anyhow::ensure!(
            args.anchor.is_none(),
            "--anchor cannot be combined with a single-cluster --target (omit --target or pass --target union for multi-cluster union contrast)"
        );
        let selector = parse_target_selector(target_trimmed.unwrap_or_default())?;
        service.contrast_single_cluster_with_full_sdps(&SingleClusterContrastRequest {
            selector,
            group_a_seqs: &bm_a,
            group_b_seqs: &bm_b,
            group_a_label: where_a,
            group_b_label: where_b,
            params,
        })?
    };

    let mut out = std::io::stdout().lock();
    match args.format {
        CliContrastFormat::Json => {
            writeln!(out, "{}", serde_json::to_string_pretty(&outcome.report)?)?;
        }
        CliContrastFormat::Tsv => {
            write!(
                out,
                "{}",
                format_clade_contrast_tsv(&outcome.report.top_sdps)
            )?;
        }
        CliContrastFormat::Text => {
            write!(out, "{}", format_contrast_text(&outcome.report))?;
        }
    }
    Ok(())
}
