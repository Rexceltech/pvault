//! Wide Artifact Export Formatting (TSV, JSONL, FASTA) for `pvault-mcp` (`pvault_mcp::tools::export_formats`).

use super::formatting::{Ranked3DiHit, RankedHomologHit, RankedSearchHits};
use super::{decode_p3d_chain_seq_string, decode_seq_string};
use crate::protocol::McpExportFormat;
use pvault_query::dsl::{FilteredClusterRecordDto, FilteredSeqRecordDto, SelectColumn};
use pvault_query::service::{
    ProjectedClusterRecord, ProjectedStructureChain, ProjectedVaultRecord, QueryStructureChainDto,
    SequenceLookupRecordDto, VaultService, encode_cluster_centroid_fasta,
    format_projected_cluster_tsv_cell, format_projected_structure_tsv_cell,
    format_projected_vault_tsv_cell,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use serde_json::json;
use std::io::Write;

fn write_projected_vault_rows<F>(
    buf: &mut Vec<u8>,
    records: &[FilteredSeqRecordDto],
    cols: &[SelectColumn],
    format: McpExportFormat,
    decode_seq: F,
) -> anyhow::Result<()>
where
    F: Fn(&FilteredSeqRecordDto) -> String,
{
    let needs_seq = cols.contains(&SelectColumn::Sequence);
    match format {
        McpExportFormat::Jsonl => {
            for rec in records {
                let seq_opt = needs_seq.then(|| decode_seq(rec));
                let proj = ProjectedVaultRecord {
                    record: rec,
                    cols,
                    sequence: seq_opt.as_deref(),
                    max_seq_chars: None,
                };
                serde_json::to_writer(&mut *buf, &proj)?;
                buf.push(b'\n');
            }
        }
        McpExportFormat::Tsv => {
            let header: Vec<&str> = cols.iter().map(|c| c.as_str()).collect();
            writeln!(buf, "{}", header.join("\t"))?;
            for rec in records {
                let seq_opt = needs_seq.then(|| decode_seq(rec));
                let cells: Vec<String> = cols
                    .iter()
                    .map(|&c| format_projected_vault_tsv_cell(rec, c, seq_opt.as_deref()))
                    .collect();
                writeln!(buf, "{}", cells.join("\t"))?;
            }
        }
        McpExportFormat::Fasta => {}
    }
    Ok(())
}

pub(super) fn serialize_wide_filtered_records<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    records: &[FilteredSeqRecordDto],
    format: McpExportFormat,
    select_cols: Option<&[SelectColumn]>,
) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(records.len().saturating_mul(256));
    if let Some(cols) = select_cols
        && !matches!(format, McpExportFormat::Fasta)
    {
        write_projected_vault_rows(&mut buf, records, cols, format, |rec| {
            decode_seq_string(reader, rec.seq_id)
        })?;
        return Ok(buf);
    }
    match format {
        McpExportFormat::Fasta => {
            for rec in records {
                let seq = decode_seq_string(reader, rec.seq_id);
                writeln!(
                    buf,
                    ">{} {} seq_id={} cluster_id={} len={}",
                    rec.accession, rec.description, rec.seq_id, rec.cluster_id, rec.seq_len
                )?;
                writeln!(buf, "{seq}")?;
            }
        }
        McpExportFormat::Jsonl => {
            for rec in records {
                let seq = decode_seq_string(reader, rec.seq_id);
                let mut val = serde_json::to_value(rec)?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("sequence".to_owned(), json!(seq));
                }
                serde_json::to_writer(&mut buf, &val)?;
                buf.push(b'\n');
            }
        }
        McpExportFormat::Tsv => {
            writeln!(
                buf,
                "seq_id\tcluster_id\tis_centroid\taccession\tdescription\ttax_id\tfamily_id\tfamily_name\tseq_len\thas_intact_n_term\thas_intact_c_term\tpct_id_to_centroid\tcov_to_centroid\thas_3d\tpi\tgravy\tnet_charge_ph74\tseq_entropy\taliphatic_index\tcys_count\tcys_pct\tpro_count\ttrp_tyr_count\taromatic_pct\tfcr\ta280_01pct\tmax_hydro_19\ttm_helices\thas_signal_peptide\tcoiled_coils\tlongest_idr\tmw_da\tsequence"
            )?;
            for rec in records {
                let seq = decode_seq_string(reader, rec.seq_id);
                let b = &rec.biophysics;
                writeln!(
                    buf,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.4}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{:.2}\t{}",
                    rec.seq_id,
                    rec.cluster_id,
                    rec.is_centroid,
                    rec.accession,
                    rec.description.replace(['\t', '\n', '\r'], " "),
                    rec.tax_id.map_or_else(String::new, |v| v.to_string()),
                    rec.family_id.map_or_else(String::new, |v| v.to_string()),
                    rec.family_name.as_deref().unwrap_or(""),
                    rec.seq_len,
                    rec.has_intact_n_term(),
                    rec.has_intact_c_term(),
                    rec.pct_id_to_centroid,
                    rec.cov_to_centroid,
                    rec.has_3d,
                    b.pi,
                    b.gravy,
                    b.net_charge_ph74,
                    b.seq_entropy,
                    b.aliphatic_index,
                    b.cys_count,
                    b.cys_pct,
                    b.pro_count,
                    b.trp_tyr_count,
                    b.aromatic_pct,
                    b.fcr,
                    b.a280_01pct,
                    b.max_hydro_19,
                    b.tm_helices,
                    b.has_signal_peptide,
                    b.coiled_coils,
                    b.longest_idr,
                    b.mw_da,
                    seq
                )?;
            }
        }
    }
    Ok(buf)
}

fn serialize_ranked_homolog_hits(
    items: &[RankedHomologHit],
    format: McpExportFormat,
) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(items.len().saturating_mul(256));
    match format {
        McpExportFormat::Fasta => {
            for item in items {
                let c = &item.dto;
                writeln!(
                    buf,
                    ">{} {} cluster_id={} centroid_seq_id={} score={} bit_score={:.2} e_value={:.3e} pct_id={} cov_query={} members={}",
                    c.centroid_accession,
                    c.centroid_description,
                    c.cluster_id,
                    c.centroid_seq_id,
                    c.alignment_score,
                    c.bit_score,
                    c.e_value,
                    c.pct_id_to_query,
                    c.cov_query,
                    c.member_count
                )?;
                writeln!(buf, "{}", item.sequence.as_deref().unwrap_or(""))?;
            }
        }
        McpExportFormat::Jsonl => {
            for item in items {
                let mut val = serde_json::to_value(&item.dto)?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert(
                        "sequence".to_owned(),
                        json!(item.sequence.as_deref().unwrap_or("")),
                    );
                }
                serde_json::to_writer(&mut buf, &val)?;
                buf.push(b'\n');
            }
        }
        McpExportFormat::Tsv => {
            writeln!(
                buf,
                "cluster_id\tcentroid_seq_id\tcentroid_accession\tdescription\tfamily_name\ttax_id\talignment_score\tbit_score\te_value\tpct_id_to_query\tcore_pct_id\tcov_query\tcov_target\tquery_start\tquery_end\ttarget_start\ttarget_end\tcentroid_len\tmember_count\thas_3d\texact_member_match\texact_member_accession\tbest_member_seq_id\tbest_member_accession\tbest_member_pct_id\tcigar\tsequence"
            )?;
            for item in items {
                let c = &item.dto;
                writeln!(
                    buf,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{:.3e}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    c.cluster_id,
                    c.centroid_seq_id,
                    c.centroid_accession,
                    c.centroid_description.replace(['\t', '\n', '\r'], " "),
                    c.family_name.as_deref().unwrap_or(""),
                    c.centroid_tax_id
                        .map_or_else(String::new, |v| v.to_string()),
                    c.alignment_score,
                    c.bit_score,
                    c.e_value,
                    c.pct_id_to_query,
                    c.core_pct_id,
                    c.cov_query,
                    c.cov_target,
                    c.query_span.start_1based(),
                    c.query_span.end_1based(),
                    c.centroid_span.start_1based(),
                    c.centroid_span.end_1based(),
                    c.centroid_len,
                    c.member_count,
                    c.has_3d,
                    c.exact_member_match,
                    c.exact_member_accession.as_deref().unwrap_or(""),
                    c.best_member_seq_id
                        .map_or_else(String::new, |v| v.to_string()),
                    c.best_member_accession.as_deref().unwrap_or(""),
                    c.best_member_pct_id
                        .map_or_else(String::new, |v| v.to_string()),
                    c.cigar,
                    item.sequence.as_deref().unwrap_or("")
                )?;
            }
        }
    }
    Ok(buf)
}

fn serialize_ranked_3di_hits(
    items: &[Ranked3DiHit],
    format: McpExportFormat,
) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(items.len().saturating_mul(256));
    match format {
        McpExportFormat::Fasta => {
            for item in items {
                let h = &item.dto;
                writeln!(
                    buf,
                    ">{} {} chain_id={} tm_score={} tm_score_query={} lddt={} bit_score={:.2} e_value={:.3e} pct_id_3di={} pct_id_1d={} cov_query={}",
                    h.accession,
                    h.description,
                    h.chain_id,
                    h.tm_score
                        .map_or_else(|| "NA".to_owned(), |v| format!("{v:.4}")),
                    h.tm_score_query
                        .map_or_else(|| "NA".to_owned(), |v| format!("{v:.4}")),
                    h.lddt
                        .map_or_else(|| "NA".to_owned(), |v| format!("{v:.4}")),
                    h.bit_score,
                    h.e_value,
                    h.pct_id_3di,
                    h.pct_id_1d,
                    h.cov_query
                )?;
                writeln!(buf, "{}", item.sequence.as_deref().unwrap_or(""))?;
            }
        }
        McpExportFormat::Jsonl => {
            for item in items {
                let mut val = serde_json::to_value(&item.dto)?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert(
                        "sequence".to_owned(),
                        json!(item.sequence.as_deref().unwrap_or("")),
                    );
                }
                serde_json::to_writer(&mut buf, &val)?;
                buf.push(b'\n');
            }
        }
        McpExportFormat::Tsv => {
            writeln!(
                buf,
                "chain_id\taccession\tsecondary_accession\tdescription\ttax_id\tspan_len\tmean_plddt\tmean_b_factor\tresolution_angstroms\tsource\tlicense\talignment_score\tbit_score\te_value\tpct_id_1d\tpct_id_3di\tcov_query\tcov_target\tquery_start\tquery_end\ttarget_start\ttarget_end\ttm_score\ttm_score_query\trmsd\tlddt\tsequence"
            )?;
            for item in items {
                let h = &item.dto;
                writeln!(
                    buf,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{:.3e}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    h.chain_id,
                    h.accession,
                    h.secondary_accession.as_deref().unwrap_or(""),
                    h.description.replace(['\t', '\n', '\r'], " "),
                    h.tax_id.map_or_else(String::new, |v| v.to_string()),
                    h.span_len,
                    h.mean_plddt.map_or_else(String::new, |v| v.to_string()),
                    h.mean_b_factor
                        .map_or_else(String::new, |v| format!("{v:.1}")),
                    h.resolution_angstroms
                        .map_or_else(String::new, |v| format!("{v:.2}")),
                    h.source,
                    h.license,
                    h.alignment_score,
                    h.bit_score,
                    h.e_value,
                    h.pct_id_1d,
                    h.pct_id_3di,
                    h.cov_query,
                    h.cov_target,
                    h.query_span.start_1based(),
                    h.query_span.end_1based(),
                    h.target_span.start_1based(),
                    h.target_span.end_1based(),
                    h.tm_score.map_or_else(String::new, |v| format!("{v:.4}")),
                    h.tm_score_query
                        .map_or_else(String::new, |v| format!("{v:.4}")),
                    h.superposed_rmsd_angstroms
                        .map_or_else(String::new, |v| format!("{v:.4}")),
                    h.lddt.map_or_else(String::new, |v| format!("{v:.4}")),
                    item.sequence.as_deref().unwrap_or("")
                )?;
            }
        }
    }
    Ok(buf)
}

pub(super) fn serialize_ranked_search_hits(
    hits: &RankedSearchHits,
    format: McpExportFormat,
) -> anyhow::Result<Vec<u8>> {
    match hits {
        RankedSearchHits::HomologClusters(items) => serialize_ranked_homolog_hits(items, format),
        RankedSearchHits::Structural3DiChains(items) => serialize_ranked_3di_hits(items, format),
    }
}

pub(super) fn serialize_wide_lookup_records(
    records: &[SequenceLookupRecordDto],
    format: McpExportFormat,
) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(records.len().saturating_mul(256));
    match format {
        McpExportFormat::Fasta => {
            for rec in records {
                writeln!(
                    buf,
                    ">{} {} seq_id={} cluster_id={} len={}",
                    rec.accession, rec.description, rec.seq_id, rec.cluster_id, rec.seq_len
                )?;
                writeln!(buf, "{}", rec.sequence)?;
            }
        }
        McpExportFormat::Jsonl => {
            for rec in records {
                serde_json::to_writer(&mut buf, rec)?;
                buf.push(b'\n');
            }
        }
        McpExportFormat::Tsv => {
            writeln!(
                buf,
                "seq_id\tcluster_id\tis_centroid\taccession\tdescription\ttax_id\tfamily_id\tfamily_name\tseq_len\thas_intact_n_term\thas_intact_c_term\taligned_span\tpct_id_to_centroid\tcov_to_centroid\thas_3d\tpi\tgravy\tnet_charge_ph74\tseq_entropy\taliphatic_index\tcys_count\tcys_pct\tpro_count\ttrp_tyr_count\taromatic_pct\tfcr\ta280_01pct\tmax_hydro_19\ttm_helices\thas_signal_peptide\tcoiled_coils\tlongest_idr\tmw_da\tsequence"
            )?;
            for rec in records {
                let b = &rec.biophysics;
                let span_str = rec.aligned_span.map_or_else(String::new, |s| {
                    format!("{}-{}", s.start_1based(), s.end_1based())
                });
                writeln!(
                    buf,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.4}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{:.2}\t{}",
                    rec.seq_id,
                    rec.cluster_id,
                    rec.is_centroid,
                    rec.accession,
                    rec.description.replace(['\t', '\n', '\r'], " "),
                    rec.tax_id.map_or_else(String::new, |v| v.to_string()),
                    rec.family_id.map_or_else(String::new, |v| v.to_string()),
                    rec.family_name.as_deref().unwrap_or(""),
                    rec.seq_len,
                    rec.has_intact_n_term(),
                    rec.has_intact_c_term(),
                    span_str,
                    rec.pct_id_to_centroid,
                    rec.cov_to_centroid,
                    rec.has_3d,
                    b.pi,
                    b.gravy,
                    b.net_charge_ph74,
                    b.seq_entropy,
                    b.aliphatic_index,
                    b.cys_count,
                    b.cys_pct,
                    b.pro_count,
                    b.trp_tyr_count,
                    b.aromatic_pct,
                    b.fcr,
                    b.a280_01pct,
                    b.max_hydro_19,
                    b.tm_helices,
                    if pvault_query::service::LookupBiophysicsWire::has_signal_peptide_provenance(b)
                    {
                        if b.has_signal_peptide {
                            "true"
                        } else {
                            "false"
                        }
                    } else {
                        ""
                    },
                    b.coiled_coils,
                    b.longest_idr,
                    b.mw_da,
                    rec.sequence
                )?;
            }
        }
    }
    Ok(buf)
}

pub(super) fn serialize_wide_federated_filtered_records<S: VaultStorage>(
    targets: &[(String, VaultService<S>)],
    records: &[FilteredSeqRecordDto],
    format: McpExportFormat,
    select_cols: Option<&[SelectColumn]>,
) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(records.len().saturating_mul(256));
    let decode_for = |rec: &FilteredSeqRecordDto| -> String {
        targets
            .iter()
            .find(|(n, _)| rec.vault.as_deref() == Some(n.as_str()))
            .or_else(|| targets.first())
            .map_or_else(String::new, |(_, svc)| {
                decode_seq_string(svc.reader(), rec.seq_id)
            })
    };
    if let Some(cols) = select_cols
        && !matches!(format, McpExportFormat::Fasta)
    {
        write_projected_vault_rows(&mut buf, records, cols, format, decode_for)?;
        return Ok(buf);
    }
    match format {
        McpExportFormat::Fasta => {
            for rec in records {
                let seq = decode_for(rec);
                writeln!(
                    buf,
                    ">{} {} vault={} seq_id={} cluster_id={} len={}",
                    rec.accession,
                    rec.description,
                    rec.vault.as_deref().unwrap_or(""),
                    rec.seq_id,
                    rec.cluster_id,
                    rec.seq_len
                )?;
                writeln!(buf, "{seq}")?;
            }
        }
        McpExportFormat::Jsonl => {
            for rec in records {
                let seq = decode_for(rec);
                let mut val = serde_json::to_value(rec)?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("sequence".to_owned(), json!(seq));
                }
                serde_json::to_writer(&mut buf, &val)?;
                buf.push(b'\n');
            }
        }
        McpExportFormat::Tsv => {
            writeln!(
                buf,
                "vault\tseq_id\tcluster_id\tis_centroid\taccession\tdescription\ttax_id\tfamily_id\tfamily_name\tseq_len\thas_intact_n_term\thas_intact_c_term\tpct_id_to_centroid\tcov_to_centroid\thas_3d\tpi\tgravy\tnet_charge_ph74\tseq_entropy\taliphatic_index\tcys_count\tcys_pct\tpro_count\ttrp_tyr_count\taromatic_pct\tfcr\ta280_01pct\tmax_hydro_19\ttm_helices\thas_signal_peptide\tcoiled_coils\tlongest_idr\tmw_da\tsequence"
            )?;
            for rec in records {
                let seq = decode_for(rec);
                let b = &rec.biophysics;
                writeln!(
                    buf,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.4}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{:.2}\t{}",
                    rec.vault.as_deref().unwrap_or(""),
                    rec.seq_id,
                    rec.cluster_id,
                    rec.is_centroid,
                    rec.accession,
                    rec.description.replace(['\t', '\n', '\r'], " "),
                    rec.tax_id.map_or_else(String::new, |v| v.to_string()),
                    rec.family_id.map_or_else(String::new, |v| v.to_string()),
                    rec.family_name.as_deref().unwrap_or(""),
                    rec.seq_len,
                    rec.has_intact_n_term(),
                    rec.has_intact_c_term(),
                    rec.pct_id_to_centroid,
                    rec.cov_to_centroid,
                    rec.has_3d,
                    b.pi,
                    b.gravy,
                    b.net_charge_ph74,
                    b.seq_entropy,
                    b.aliphatic_index,
                    b.cys_count,
                    b.cys_pct,
                    b.pro_count,
                    b.trp_tyr_count,
                    b.aromatic_pct,
                    b.fcr,
                    b.a280_01pct,
                    b.max_hydro_19,
                    b.tm_helices,
                    b.has_signal_peptide,
                    b.coiled_coils,
                    b.longest_idr,
                    b.mw_da,
                    seq
                )?;
            }
        }
    }
    Ok(buf)
}

pub(super) fn serialize_wide_cluster_records<S: VaultStorage>(
    targets: &[(String, VaultService<S>)],
    clusters: &[FilteredClusterRecordDto],
    format: McpExportFormat,
    select_cols: Option<&[SelectColumn]>,
) -> anyhow::Result<Vec<u8>> {
    if matches!(format, McpExportFormat::Fasta) {
        let svc_refs: Vec<(&str, &VaultService<S>)> =
            targets.iter().map(|(n, s)| (n.as_str(), s)).collect();
        return Ok(encode_cluster_centroid_fasta(&svc_refs, clusters));
    }
    let mut buf = Vec::with_capacity(clusters.len().saturating_mul(160));
    if let Some(cols) = select_cols {
        match format {
            McpExportFormat::Jsonl => {
                for rec in clusters {
                    let proj = ProjectedClusterRecord { record: rec, cols };
                    serde_json::to_writer(&mut buf, &proj)?;
                    buf.push(b'\n');
                }
            }
            McpExportFormat::Tsv => {
                let header: Vec<&str> = cols.iter().map(|c| c.as_str()).collect();
                writeln!(buf, "{}", header.join("\t"))?;
                for rec in clusters {
                    let cells: Vec<String> = cols
                        .iter()
                        .map(|&c| format_projected_cluster_tsv_cell(rec, c))
                        .collect();
                    writeln!(buf, "{}", cells.join("\t"))?;
                }
            }
            McpExportFormat::Fasta => {}
        }
        return Ok(buf);
    }
    match format {
        McpExportFormat::Jsonl => {
            for rec in clusters {
                serde_json::to_writer(&mut buf, rec)?;
                buf.push(b'\n');
            }
        }
        McpExportFormat::Tsv => {
            let include_vault = clusters.iter().any(|c| c.vault.is_some());
            if include_vault {
                writeln!(
                    buf,
                    "vault\tcluster_id\tfamily_id\tfamily_name\tcentroid_seq_id\tcentroid_accession\tcentroid_description\tcentroid_len\tmember_count\tmatched_member_count\thas_3d"
                )?;
            } else {
                writeln!(
                    buf,
                    "cluster_id\tfamily_id\tfamily_name\tcentroid_seq_id\tcentroid_accession\tcentroid_description\tcentroid_len\tmember_count\tmatched_member_count\thas_3d"
                )?;
            }
            for c in clusters {
                if include_vault {
                    write!(buf, "{}\t", c.vault.as_deref().unwrap_or(""))?;
                }
                writeln!(
                    buf,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    c.cluster_id,
                    c.family_id.map_or_else(String::new, |v| v.to_string()),
                    c.family_name.as_deref().unwrap_or(""),
                    c.centroid_seq_id,
                    c.centroid_accession,
                    c.centroid_description.replace(['\t', '\n', '\r'], " "),
                    c.centroid_len,
                    c.member_count,
                    c.matched_member_count,
                    c.has_3d,
                )?;
            }
        }
        McpExportFormat::Fasta => {}
    }
    Ok(buf)
}

pub(super) fn serialize_wide_structure_chains(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    chains: &[QueryStructureChainDto],
    format: McpExportFormat,
    select_cols: Option<&[SelectColumn]>,
) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(chains.len().saturating_mul(256));
    let p1d = p3d.companion_p1d();
    if let Some(cols) = select_cols
        && !matches!(format, McpExportFormat::Fasta)
    {
        let needs_seq = cols.contains(&SelectColumn::Sequence);
        match format {
            McpExportFormat::Jsonl => {
                for ch in chains {
                    let seq_opt = needs_seq.then(|| decode_p3d_chain_seq_string(p1d, ch.chain_id));
                    let proj = ProjectedStructureChain {
                        chain: ch,
                        cols,
                        sequence: seq_opt.as_deref(),
                        max_seq_chars: None,
                    };
                    serde_json::to_writer(&mut buf, &proj)?;
                    buf.push(b'\n');
                }
            }
            McpExportFormat::Tsv => {
                let header: Vec<&str> = cols.iter().map(|c| c.as_str()).collect();
                writeln!(buf, "{}", header.join("\t"))?;
                for ch in chains {
                    let seq_opt = needs_seq.then(|| decode_p3d_chain_seq_string(p1d, ch.chain_id));
                    let cells: Vec<String> = cols
                        .iter()
                        .map(|&c| format_projected_structure_tsv_cell(ch, c, seq_opt.as_deref()))
                        .collect();
                    writeln!(buf, "{}", cells.join("\t"))?;
                }
            }
            McpExportFormat::Fasta => {}
        }
        return Ok(buf);
    }
    match format {
        McpExportFormat::Fasta => {
            for ch in chains {
                let seq = decode_p3d_chain_seq_string(p1d, ch.chain_id);
                writeln!(
                    buf,
                    ">{} {} chain_id={} source={} len={}",
                    ch.accession, ch.description, ch.chain_id, ch.source, ch.span_len
                )?;
                writeln!(buf, "{seq}")?;
            }
        }
        McpExportFormat::Jsonl => {
            for ch in chains {
                serde_json::to_writer(&mut buf, ch)?;
                buf.push(b'\n');
            }
        }
        McpExportFormat::Tsv => {
            writeln!(
                buf,
                "chain_id\taccession\tsecondary_accession\tsource\tlicense\ttax_id\tspan_len\tconf_count\tmean_plddt\tmean_b_factor\tresolution_angstroms\thelix_pct\tsheet_pct\tcoil_pct\tcofactors\tdescription"
            )?;
            for ch in chains {
                writeln!(
                    buf,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    ch.chain_id,
                    ch.accession,
                    ch.secondary_accession.as_deref().unwrap_or(""),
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
                    ch.helix_pct.map_or_else(String::new, |v| format!("{v:.1}")),
                    ch.sheet_pct.map_or_else(String::new, |v| format!("{v:.1}")),
                    ch.coil_pct.map_or_else(String::new, |v| format!("{v:.1}")),
                    ch.cofactors.join(","),
                    ch.description.replace(['\t', '\n', '\r'], " "),
                )?;
            }
        }
    }
    Ok(buf)
}
