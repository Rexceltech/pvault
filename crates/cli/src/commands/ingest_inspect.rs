//! Ingest, 3D Ingest, PDB Export, Vault/Cluster Inspect, and 3Di Training CLI Handlers.

use super::{build_provenance_from_cli, open_vault_service, read_proc_status_mib};
use crate::{
    ExportPdbArgs, Ingest3dArgs, IngestArgs, IngestTaxonomyArgs, InspectArgs, InspectScope,
    Merge3dArgs, Train3diArgs,
};
use pvault_core::types::{
    ClusterId, DatasetProvenance, LicenseKind, P3dSectionKind, Residue, SeqId, StructureSource,
    StructureSourceSummaryDto, TopologyMode,
};
use pvault_ingest::a3m_ingest::{IngestSource, ingest_from_source_into_writer_with_lineage};
use pvault_ingest::p3d_ingest::{P3dIngestErrorPolicy, P3dIngestOptions, merge_p3d_vaults};
use pvault_ingest::{Train3diConfig, ingest_3d_paths, run_train_3di_pipeline};
use pvault_query::reader::ClusterSelector;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{P3D_FLAG_HAS_PACKED_RESIDUES, StructureVaultReader};
use pvault_storage::writer::VaultWriter;
use std::io::Write;
use std::time::Instant;

pub(crate) fn cmd_ingest(
    args: &IngestArgs,
    explicit_p3d: Option<&std::path::Path>,
    compute_threads: usize,
) -> anyhow::Result<()> {
    pvault_storage::spool::set_evict_consumed_source_files(args.evict_source);
    let source = IngestSource::resolve_multi(
        &args.input,
        args.format.into(),
        args.clusters_tsv.as_deref(),
        args.ffindex.as_deref(),
    )?;
    let fallback_name = args
        .output
        .file_name()
        .or_else(|| args.input.first().and_then(|p| p.file_name()))
        .and_then(|s| s.to_str())
        .unwrap_or("vault.pvault");
    let mut prov = build_provenance_from_cli(&args.provenance, fallback_name)?;
    let t0 = Instant::now();
    let spool_dir = args
        .output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let mut writer = VaultWriter::new(TopologyMode::Monolithic)
        .with_header_codec(args.header_codec.into())
        .with_spool_dir(spool_dir);
    let (count, lineage) = ingest_from_source_into_writer_with_lineage(&source, &mut writer)?;
    let total_seqs = writer.total_ingested_seqs();
    let total_residues = writer.total_ingested_residues();
    prov.merkle_root_sha256 = lineage.compute_merkle_root();
    prov.topology = Some(lineage);
    writer = writer.with_provenance(prov);
    let parse_elapsed = t0.elapsed();
    let rss_after_parse = read_proc_status_mib("VmRSS:");
    let t_write = Instant::now();
    writer.finish(&args.output)?;
    let write_elapsed = t_write.elapsed();
    let total_elapsed = t0.elapsed();
    let peak_rss = read_proc_status_mib("VmHWM:");
    println!(
        "Ingested {count} clusters ({total_seqs} sequences, {total_residues} residues) into {} [threads={compute_threads}]\n  Parse + Delta Extract: {:.2?} (RSS: {:.1} MiB)\n  rANS + Index Write:    {:.2?} (Peak RSS: {:.1} MiB)\n  Total Time:            {:.2?}",
        args.output.display(),
        parse_elapsed,
        rss_after_parse,
        write_elapsed,
        peak_rss,
        total_elapsed
    );
    prewarm_companion_p3d_join_for_vault(&args.output, explicit_p3d);
    Ok(())
}

pub(crate) fn cmd_ingest_taxonomy(args: &IngestTaxonomyArgs) -> anyhow::Result<()> {
    let t0 = Instant::now();
    let source = pvault_storage::taxonomy::TaxonomyInputSource::detect(&args.input)?;
    let stats = pvault_storage::taxonomy::TaxPvtaxBuilder::build_to_file_with_vaults(
        &source,
        &args.output,
        &args.release,
        &args.vault,
    )?;
    let elapsed = t0.elapsed();
    let peak_rss = read_proc_status_mib("VmHWM:");
    if args.json {
        let val = serde_json::json!({
            "output_path": args.output,
            "release": args.release,
            "num_nodes": stats.num_nodes,
            "num_internal_clades": stats.num_internal_clades,
            "max_tax_id": stats.max_tax_id,
            "num_vault_superkingdom_tables": stats.num_vault_superkingdom_tables,
            "output_bytes": stats.total_bytes,
            "elapsed_secs": elapsed.as_secs_f64(),
            "peak_rss_mib": peak_rss,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
    } else {
        println!(
            "Ingested {} NCBI taxonomy nodes ({} internal clades, max_tax_id={}, {} vault superkingdom tables) into {} ({:.2} MiB)\n  Total Time: {:.2?} (Peak RSS: {:.1} MiB)",
            stats.num_nodes,
            stats.num_internal_clades,
            stats.max_tax_id,
            stats.num_vault_superkingdom_tables,
            args.output.display(),
            (stats.total_bytes as f64) / (1024.0 * 1024.0),
            elapsed,
            peak_rss,
        );
    }
    Ok(())
}

fn prewarm_companion_p3d_join_for_vault(
    vault_path: &std::path::Path,
    explicit_p3d: Option<&std::path::Path>,
) {
    if let Ok(service) = open_vault_service(vault_path, explicit_p3d)
        && service.structure_vault().is_some()
    {
        service.prewarm_p3d_join_index();
    }
}

fn refresh_sibling_p3d_join_sidecars(p3d_output_path: &std::path::Path) {
    let parent = p3d_output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let p = entry.path();
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') || name.ends_with(".p3d.p1d") {
            continue;
        }
        if p.extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("pvault"))
            && p.is_file()
            && pvault_storage::p3d::resolve_companion_p3d_path(&p, None)
                .is_some_and(|comp| comp == p3d_output_path)
        {
            prewarm_companion_p3d_join_for_vault(&p, Some(p3d_output_path));
        }
    }
}

pub(crate) fn cmd_ingest_3d(args: &Ingest3dArgs, compute_threads: usize) -> anyhow::Result<()> {
    let has_explicit_prov = args.provenance.source_preset.is_some()
        || args.provenance.release.is_some()
        || args.provenance.source_url.is_some()
        || args.provenance.license.is_some()
        || args.provenance.citation.is_some();
    let provenance_override = if has_explicit_prov {
        let fallback_name = args
            .input
            .first()
            .and_then(|p| p.file_name())
            .or_else(|| args.output.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("structures.p3d");
        Some(build_provenance_from_cli(&args.provenance, fallback_name)?)
    } else {
        None
    };
    let license_override = if args.provenance.license.is_some() {
        provenance_override
            .as_ref()
            .map(|p| p.license_policy.as_borrowed().kind())
    } else {
        None
    };
    let options = P3dIngestOptions {
        provenance_override,
        source_override: args.source.to_source_override(),
        license_override,
        chain_filter: args.chain,
        error_policy: P3dIngestErrorPolicy::SkipMalformedEntries,
        ..P3dIngestOptions::default()
    };
    let t0 = Instant::now();
    let stats = ingest_3d_paths(&args.input, &args.output, &options)?;
    refresh_sibling_p3d_join_sidecars(&args.output);
    let total_elapsed = t0.elapsed();
    let peak_rss = read_proc_status_mib("VmHWM:");
    let out_bytes = stats.output_p3d_bytes;
    let bytes_per_residue = if stats.total_residues > 0 {
        (out_bytes as f64) / (stats.total_residues as f64)
    } else {
        0.0
    };

    if args.json {
        let val = serde_json::json!({
            "output_path": args.output,
            "compute_threads": compute_threads,
            "files_processed": stats.files_processed,
            "deduplicated_pdb_entries": stats.deduplicated_pdb_entries,
            "chains_ingested": stats.num_chains,
            "conformations_ingested": stats.num_conformations,
            "total_residues": stats.total_residues,
            "skipped_entries": stats.skipped_entries,
            "mean_backbone_rmsd_angstrom": stats.mean_backbone_rmsd_angstroms,
            "max_backbone_rmsd_angstrom": stats.max_backbone_rmsd_angstroms,
            "output_bytes": out_bytes,
            "bytes_per_residue": bytes_per_residue,
            "elapsed_secs": total_elapsed.as_secs_f64(),
            "peak_rss_mib": peak_rss,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
    } else {
        println!(
            "Ingested {} 3D chains ({} conformations, {} residues) from {} files into {} ({:.2} MiB, {:.2} B/res) [threads={compute_threads}]\n  Deduplicated PDBs: {}\n  Skipped Entries:   {}\n  Backbone NeRF v2:  mean RMSD = {:.4} Å, max RMSD = {:.4} Å\n  Total Time:        {:.2?} (Peak RSS: {:.1} MiB)",
            stats.num_chains,
            stats.num_conformations,
            stats.total_residues,
            stats.files_processed,
            args.output.display(),
            (out_bytes as f64) / (1024.0 * 1024.0),
            bytes_per_residue,
            stats.deduplicated_pdb_entries,
            stats.skipped_entries,
            stats.mean_backbone_rmsd_angstroms,
            stats.max_backbone_rmsd_angstroms,
            total_elapsed,
            peak_rss,
        );
    }
    Ok(())
}

pub(crate) fn cmd_merge_3d(args: &Merge3dArgs, compute_threads: usize) -> anyhow::Result<()> {
    let t0 = Instant::now();
    let options = P3dIngestOptions {
        exclude_source: args
            .exclude_source
            .and_then(crate::CliStructureSource::to_source_override),
        ..P3dIngestOptions::default()
    };
    let stats = merge_p3d_vaults(&args.input, &args.output, &options)?;
    refresh_sibling_p3d_join_sidecars(&args.output);
    let total_elapsed = t0.elapsed();
    let peak_rss = read_proc_status_mib("VmHWM:");
    let out_bytes = stats.output_p3d_bytes;
    let bytes_per_residue = if stats.total_residues > 0 {
        (out_bytes as f64) / (stats.total_residues as f64)
    } else {
        0.0
    };

    if args.json {
        let val = serde_json::json!({
            "output_path": args.output,
            "compute_threads": compute_threads,
            "vaults_merged": stats.files_processed,
            "chains_merged": stats.num_chains,
            "conformations_merged": stats.num_conformations,
            "total_residues": stats.total_residues,
            "output_bytes": out_bytes,
            "bytes_per_residue": bytes_per_residue,
            "elapsed_secs": total_elapsed.as_secs_f64(),
            "peak_rss_mib": peak_rss,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
    } else {
        println!(
            "Merged {} 3D chains ({} conformations, {} residues) from {} .p3d vaults into {} ({:.2} MiB, {:.2} B/res) [threads={compute_threads}]\n  Total Time:        {:.2?} (Peak RSS: {:.1} MiB)",
            stats.num_chains,
            stats.num_conformations,
            stats.total_residues,
            stats.files_processed,
            args.output.display(),
            (out_bytes as f64) / (1024.0 * 1024.0),
            bytes_per_residue,
            total_elapsed,
            peak_rss,
        );
    }
    Ok(())
}

pub(crate) fn cmd_export_pdb(
    args: &ExportPdbArgs,
    explicit_p3d: Option<&std::path::Path>,
    state_idx: u16,
) -> anyhow::Result<()> {
    let service = open_vault_service(&args.vault, explicit_p3d)?;
    let pdb_text = if let Some(raw_sid) = args.target.seq_id {
        let seq_id =
            SeqId::new(raw_sid).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_sid}"))?;
        service.export_sequence_pdb(seq_id, state_idx)?
    } else if let Some(ref acc) = args.target.accession {
        service.export_pdb_by_accession(acc, state_idx)?
    } else {
        anyhow::bail!("One of --seq-id or --accession is required");
    };

    if args.output.as_os_str() == "-" {
        let mut out = std::io::stdout().lock();
        out.write_all(pdb_text.as_bytes())?;
    } else {
        std::fs::write(&args.output, pdb_text.as_bytes())?;
        println!("Exported PDB structure to {}", args.output.display());
    }
    Ok(())
}

fn compute_p3d_source_and_license_breakdown(
    p3d: &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
) -> (
    serde_json::Map<String, serde_json::Value>,
    serde_json::Map<String, serde_json::Value>,
) {
    let view = p3d.index_view();
    let mut source_counts = [0_u64; 256];
    let mut license_counts = [0_u64; 256];
    let soa = view.soa_3d();
    let confs = view.confs();
    for (idx, c) in view.chains().iter().enumerate() {
        let src = soa
            .source(idx)
            .or_else(|| {
                confs
                    .get(c.first_conf_id as usize)
                    .and_then(|cf| StructureSource::from_u8(cf.source_kind))
            })
            .unwrap_or(StructureSource::Custom);
        source_counts[usize::from(src.as_u8())] += 1;
        let lic = soa
            .license_kind(idx)
            .or_else(|| {
                confs
                    .get(c.first_conf_id as usize)
                    .and_then(pvault_core::types::RawConformationEntry::license_kind)
            })
            .unwrap_or_else(|| src.default_license_kind());
        license_counts[usize::from(lic.as_u8())] += 1;
    }
    let mut sources_json = serde_json::Map::new();
    for raw in [0_u8, 1, 2, 3, 4, 5, 6, 7, 254] {
        if let Some(src) = StructureSource::from_u8(raw) {
            let cnt = source_counts[usize::from(raw)];
            if cnt > 0 {
                sources_json.insert(src.as_str().to_owned(), serde_json::Value::from(cnt));
            }
        }
    }
    let mut licenses_json = serde_json::Map::new();
    for lic in [
        LicenseKind::Cc0PublicDomain,
        LicenseKind::CcBy4Attribution,
        LicenseKind::PermissiveOpenSource,
        LicenseKind::ProprietaryCustomer,
        LicenseKind::CcBySa4ShareAlike,
        LicenseKind::NonCommercialRestricted,
    ] {
        let cnt = license_counts[usize::from(lic.as_u8())];
        if cnt > 0 {
            licenses_json.insert(
                lic.default_spdx_id().to_owned(),
                serde_json::Value::from(cnt),
            );
        }
    }
    (sources_json, licenses_json)
}

fn format_provenance_block_text(prov: &DatasetProvenance) -> String {
    use core::fmt::Write as _;
    let pol = prov.license_policy.as_borrowed();
    let mut out = String::new();
    let _ = writeln!(
        out,
        "  Provenance ({:?}):\n    Source:      {} (release {})\n    URL:         {}\n    License:     {} ({})",
        prov.origin,
        prov.source_name,
        prov.release_version,
        prov.source_url,
        pol.spdx_id(),
        pol.license_url(),
    );
    if !pol.citation().is_empty() {
        let _ = writeln!(out, "    Citation:    {}", pol.citation());
    }
    if let Some(bio) = prov.biological_content_digest {
        let _ = writeln!(out, "    Bio Digest:  {}", bio.to_hex());
    }
    if let Some(merkle) = prov.merkle_root_sha256 {
        let _ = writeln!(out, "    Merkle Root: {}", merkle.to_hex());
    }
    if let Some(ref topo) = prov.topology {
        for art in topo.artifacts() {
            let _ = writeln!(
                out,
                "    Input File:  {} ({} bytes, sha256={})",
                art.file_name,
                art.byte_len.get(),
                art.sha256.map_or_else(
                    || "none".to_owned(),
                    pvault_core::types::Sha256Digest::to_hex
                )
            );
        }
    }
    out
}

fn format_p3d_constituent_sources_text(
    heading: &str,
    sources: &[StructureSourceSummaryDto],
) -> String {
    use core::fmt::Write as _;
    if sources.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let _ = writeln!(out, "  {heading} ({} sources):", sources.len());
    for (idx, src) in sources.iter().enumerate() {
        let modality = if src.is_experimental {
            "experimental"
        } else {
            "predicted"
        };
        let _ = writeln!(
            out,
            "    [{}] {}: {} (release {}, {}, {} chains)\n        URL:      {}\n        License:  {} ({})\n        Citation: {}",
            idx + 1,
            src.source_id,
            src.source_name,
            src.source_version,
            modality,
            src.chain_count,
            src.source_url,
            src.spdx_license,
            src.license_kind.default_license_url(),
            src.attribution_text,
        );
    }
    out
}

fn inspect_standalone_p3d(args: &InspectArgs) -> anyhow::Result<()> {
    let p3d = StructureVaultReader::open_path(&args.vault)?;
    let view = p3d.index_view();
    let header = view.header();
    let total_residues: u64 = view.chains().iter().map(|c| u64::from(c.span_len)).sum();
    let has_packed_residues = (header.flags & P3D_FLAG_HAS_PACKED_RESIDUES) != 0;
    let prov = p3d.provenance();

    let mut sections_json = Vec::with_capacity(P3dSectionKind::COUNT);
    for kind in P3dSectionKind::ALL {
        let desc = header.descriptor(kind);
        let mb = (desc.byte_len as f64) / (1024.0 * 1024.0);
        let bpr = if total_residues > 0 {
            ((desc.byte_len * 8) as f64) / (total_residues as f64)
        } else {
            0.0
        };
        sections_json.push(serde_json::json!({
            "index": kind.as_usize(),
            "name": kind.name(),
            "byte_len": desc.byte_len,
            "megabytes": mb,
            "bits_per_residue": bpr,
            "crc32c": format!("0x{:08x}", desc.crc32c),
        }));
    }

    let (sources_json, licenses_json) = compute_p3d_source_and_license_breakdown(&p3d);

    if args.json {
        let val = serde_json::json!({
            "vault_type": "p3d",
            "version": header.version,
            "flags": header.flags,
            "has_packed_residues": has_packed_residues,
            "total_chains": header.num_chains,
            "total_conformations": header.num_conformations,
            "total_residues": total_residues,
            "sources": sources_json,
            "licenses": licenses_json,
            "structure_sources": p3d.source_breakdown(),
            "sections": sections_json,
            "provenance": prov,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
        return Ok(());
    }

    println!(
        "3D Structure Vault (.p3d): {}\n  Version:              {}\n  Chains:               {}\n  Conformations:        {}\n  Total Residues:       {}\n  Packed 5-bit Seq:     {}",
        args.vault.display(),
        header.version,
        header.num_chains,
        header.num_conformations,
        total_residues,
        has_packed_residues,
    );
    if !sources_json.is_empty() {
        println!("  Dataset Sources:");
        for (name, cnt) in &sources_json {
            println!("    {name:<20}: {cnt:>10} chains");
        }
    }
    if !licenses_json.is_empty() {
        println!("  License Breakdown:");
        for (spdx, cnt) in &licenses_json {
            println!("    {spdx:<20}: {cnt:>10} chains");
        }
    }
    println!("  Section Breakdown:");
    for kind in P3dSectionKind::ALL {
        let desc = header.descriptor(kind);
        let mb = (desc.byte_len as f64) / (1024.0 * 1024.0);
        let bpr = if total_residues > 0 {
            ((desc.byte_len * 8) as f64) / (total_residues as f64)
        } else {
            0.0
        };
        println!(
            "    Section {} ({:<24}): {:>10} bytes ({:>6.2} MiB, {:>5.2} bits/residue)",
            kind.as_usize(),
            kind.name(),
            desc.byte_len,
            mb,
            bpr
        );
    }
    print!("{}", format_provenance_block_text(&prov));
    print!(
        "{}",
        format_p3d_constituent_sources_text(
            "Constituent 3D Dataset Provenance",
            p3d.source_breakdown()
        )
    );
    Ok(())
}

fn inspect_standalone_pvtax(args: &InspectArgs) -> anyhow::Result<()> {
    let pvtax = pvault_storage::taxonomy::TaxPvtaxView::open(
        &args.vault,
        pvault_storage::format::IntegrityPolicy::VerifyAllCrc32c,
    )?;
    let prov = pvtax.provenance()?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "vault": args.vault.display().to_string(),
                "format": "PVTAX10",
                "num_nodes": pvtax.num_nodes(),
                "num_internal_clades": pvtax.num_internal_clades(),
                "max_tax_id": pvtax.max_tax_id(),
                "provenance": prov,
            }))?
        );
        return Ok(());
    }
    println!(
        "Taxonomy Side-Table (PVTAX10): {}\n  Nodes:           {}\n  Internal Clades: {}\n  Max TaxId:       {}",
        args.vault.display(),
        pvtax.num_nodes(),
        pvtax.num_internal_clades(),
        pvtax.max_tax_id(),
    );
    if let Some(ref p) = prov {
        print!("{}", format_provenance_block_text(p));
    }
    Ok(())
}

fn inspect_vault_overview(
    args: &InspectArgs,
    service: &VaultService<LocalMmapStorage>,
) -> anyhow::Result<()> {
    let overview = service.vault_overview();
    let res_cfg = pvault_storage::config::PvaultResourceConfig::global();
    let meta = service.reader().metadata();
    let sb_count = meta.superblock_count();
    let bucket_count = meta.bucket_count();
    if args.json {
        let mut val = serde_json::to_value(&overview)?;
        val["resource_config"] = serde_json::to_value(res_cfg)?;
        val["superblock_fences"] = serde_json::json!({
            "superblock_count": sb_count,
            "bucket_count": bucket_count,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
        return Ok(());
    }
    println!(
        "Vault: {}\n  TopologyMode: {}\n  Clusters:     {}\n  Sequences:    {}\n  Residues:     {}\n  Superblock-LCP Fences: superblocks={}, buckets={}",
        args.vault.display(),
        overview.topology_mode,
        overview.total_clusters,
        overview.total_sequences,
        overview.total_residues,
        sb_count,
        bucket_count,
    );
    println!(
        "  Resource Governance (physical_cores={}, effective_mem={}, encode_batch={} [{}], syncmer_transpose={} [{}]):",
        res_cfg.topology.physical_cores.get(),
        res_cfg.topology.effective_memory,
        res_cfg.ingest.writer_encode_batch_bytes.get(),
        res_cfg.ingest.writer_encode_batch_bytes.source,
        res_cfg.ingest.syncmer_transpose_bytes.get(),
        res_cfg.ingest.syncmer_transpose_bytes.source,
    );
    println!("  Section Breakdown:");
    for sec in &overview.sections {
        println!(
            "    Section {} ({:<24}): {:>10} bytes ({:>6.2} MiB, {:>5.2} bits/residue)",
            sec.index, sec.name, sec.byte_len, sec.megabytes, sec.bits_per_residue
        );
    }
    print!("{}", format_provenance_block_text(&overview.provenance));
    if let Some(ref tax_prov) = overview.companion_taxonomy_provenance {
        println!(
            "  Companion Taxonomy (tax.pvtax): {} (release {}, {} [{}])",
            tax_prov.source_name,
            tax_prov.release_version,
            tax_prov.license_policy.as_borrowed().spdx_id(),
            tax_prov.source_url,
        );
    }
    print!(
        "{}",
        format_p3d_constituent_sources_text(
            "Companion 3D Structure Sources",
            &overview.structure_sources
        )
    );
    Ok(())
}

pub(crate) fn cmd_inspect(
    args: &InspectArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    if args
        .vault
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("p3d"))
    {
        return inspect_standalone_p3d(args);
    }
    if args
        .vault
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pvtax"))
    {
        return inspect_standalone_pvtax(args);
    }
    let service = open_vault_service(&args.vault, explicit_p3d)?;

    match args.resolve_scope()? {
        InspectScope::SingleCluster(sel) => {
            let dto = service.inspect_cluster(sel, 8)?;
            let mut val = serde_json::to_value(&dto)?;
            let cid = ClusterId::new(dto.cluster_id)
                .ok_or_else(|| anyhow::anyhow!("Invalid cluster_id"))?;
            let needs_hoisted = args.epistasis
                || args.construct_seq.is_some()
                || args.batch_fasta.is_some()
                || args.dms_window.is_some();
            if needs_hoisted {
                let hoisted = service.build_hoisted_epistasis_table(
                    ClusterSelector::ById(cid),
                    None,
                    64,
                    16,
                )?;
                if args.epistasis {
                    val["epistasis"] = serde_json::to_value(&hoisted.epistasis_report)?;
                }
                if let Some(ref seq_str) = args.construct_seq {
                    let res: Vec<Residue> =
                        seq_str.bytes().filter_map(Residue::from_ascii).collect();
                    let fit = hoisted.evaluate_construct_residues(&res);
                    val["construct_fitness"] = serde_json::to_value(fit)?;
                }
                if args.batch_fasta.is_some() || args.dms_window.is_some() {
                    attach_cli_batch_and_dms(
                        &hoisted,
                        args.construct_seq.as_deref(),
                        args.batch_fasta.as_deref(),
                        args.dms_window.as_deref(),
                        16,
                        false,
                        &mut val,
                    )?;
                }
            }
            println!("{}", serde_json::to_string_pretty(&val)?);
        }
        InspectScope::VaultOverview => inspect_vault_overview(args, &service)?,
    }
    Ok(())
}

pub(crate) fn cmd_evaluate_construct(
    args: &crate::EvaluateConstructArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let service = open_vault_service(&args.vault, explicit_p3d)?;
    let selector = args.target.to_selector()?;
    let cid = service.reader().resolve_cluster(selector)?;
    let mut val = serde_json::json!({
        "vault": args.vault.display().to_string(),
        "cluster_id": cid.get(),
    });

    let hoisted = service.build_hoisted_epistasis_table(
        ClusterSelector::ById(cid),
        None,
        64,
        args.top_k.max(16),
    )?;
    val["epistasis"] = serde_json::to_value(&hoisted.epistasis_report)?;

    if let Some(ref seq_str) = args.construct_seq {
        let res: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
        let fit = hoisted.evaluate_construct_residues(&res);
        val["construct_fitness"] = serde_json::to_value(fit)?;
    }

    attach_cli_batch_and_dms(
        &hoisted,
        args.construct_seq.as_deref(),
        args.batch_fasta.as_deref(),
        args.dms_window.as_deref(),
        args.top_k,
        args.output.is_some(),
        &mut val,
    )?;

    if let Some(ref out_path) = args.output {
        let json_bytes = serde_json::to_vec_pretty(&val)?;
        std::fs::write(out_path, &json_bytes)?;
        val["exported_path"] = serde_json::json!(out_path.display().to_string());
        val["exported_bytes"] = serde_json::json!(json_bytes.len());
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&val)?);
        return Ok(());
    }
    print_evaluate_construct_text(args, cid, &val);
    Ok(())
}

fn print_evaluate_construct_text(
    args: &crate::EvaluateConstructArgs,
    cid: ClusterId,
    val: &serde_json::Value,
) {
    println!(
        "Hoisted Construct & DMS Evaluation (Cluster {} in {}):",
        cid.get(),
        args.vault.display()
    );
    if let Some(fit) = val.get("construct_fitness") {
        println!("  Single Construct Fitness: {fit}");
    }
    if let Some(lb) = val
        .get("batch_leaderboard")
        .and_then(serde_json::Value::as_array)
    {
        println!("  Batch Construct Leaderboard ({} candidates):", lb.len());
        for row in lb.iter().take(args.top_k.max(1)) {
            println!(
                "    #{:<3} {:<24} score={:+.3} (indep={:+.3}, epistatic={:+.3}, muts={}, ultra_viol={}, top_defect={})",
                row["rank"].as_u64().unwrap_or(0),
                row["construct_label"].as_str().unwrap_or("-"),
                row["composite_score"].as_f64().unwrap_or(0.0),
                row["delta_log_odds"].as_f64().unwrap_or(0.0),
                row["epistatic_penalty"].as_f64().unwrap_or(0.0),
                row["mutated_sites"].as_u64().unwrap_or(0),
                row["ultraconserved_violations"].as_u64().unwrap_or(0),
                row["top_defect"].as_str().unwrap_or("WT"),
            );
        }
    }
    if let Some(dms) = val.get("dms_window") {
        println!(
            "  Windowed In-Silico DMS [{}..={}]: mutable_cols={}, locked_cols={} (mask={})",
            dms["col_start"].as_u64().unwrap_or(0),
            dms["col_end"].as_u64().unwrap_or(0),
            dms["mutable_columns_count"].as_u64().unwrap_or(0),
            dms["locked_columns_count"].as_u64().unwrap_or(0),
            dms["locked_columns_hex"].as_str().unwrap_or("0x0"),
        );
        if let Some(singles) = dms["top_single_mutants"].as_array() {
            println!("    Top Single Mutants ({}):", singles.len());
            for m in singles.iter().take(args.top_k.max(1)) {
                println!(
                    "      #{:<2} {:<8} score={:+.3} (indep={:+.3}, epistatic={:+.3}, locked={})",
                    m["rank"].as_u64().unwrap_or(0),
                    m["mutation_code"].as_str().unwrap_or("-"),
                    m["composite_score"].as_f64().unwrap_or(0.0),
                    m["delta_log_odds"].as_f64().unwrap_or(0.0),
                    m["epistatic_penalty"].as_f64().unwrap_or(0.0),
                    m["ultraconserved"].as_bool().unwrap_or(false),
                );
            }
        }
        if let Some(doubles) = dms["top_double_mutants"].as_array() {
            println!("    Top Synergistic Double Mutants ({}):", doubles.len());
            for m in doubles.iter().take(args.top_k.max(1)) {
                println!(
                    "      #{:<2} {:<16} score={:+.3} (indep={:+.3}, synergy={:+.3}, mi_apc={:.3})",
                    m["rank"].as_u64().unwrap_or(0),
                    m["mutation_code"].as_str().unwrap_or("-"),
                    m["composite_score"].as_f64().unwrap_or(0.0),
                    m["delta_log_odds"].as_f64().unwrap_or(0.0),
                    m["epistatic_synergy"].as_f64().unwrap_or(0.0),
                    m["mutual_info_apc_bits"].as_f64().unwrap_or(0.0),
                );
            }
        }
    }
}

fn attach_cli_batch_and_dms(
    hoisted: &pvault_query::reader::HoistedClusterEpistasisTable,
    construct_seq: Option<&str>,
    batch_fasta: Option<&std::path::Path>,
    dms_window: Option<&str>,
    top_k: usize,
    full_dms_export: bool,
    val: &mut serde_json::Value,
) -> anyhow::Result<()> {
    use pvault_query::reader::{
        MAX_DMS_WINDOW_COLS, parse_batch_fasta_constructs, parse_dms_window_spec,
    };

    if let Some(fasta_path) = batch_fasta {
        let raw_fasta = std::fs::read_to_string(fasta_path)?;
        let seqs = parse_batch_fasta_constructs(&raw_fasta)?;
        let leaderboard = hoisted.evaluate_construct_batch(&seqs)?;
        val["batch_evaluated_count"] = serde_json::json!(leaderboard.len());
        val["batch_leaderboard"] = serde_json::to_value(leaderboard)?;
    }
    if let Some(win_spec) = dms_window {
        let [col_start, col_end] = parse_dms_window_spec(win_spec)?;
        let base_res: Option<Vec<Residue>> = construct_seq
            .map(|s| s.bytes().filter_map(Residue::from_ascii).collect())
            .filter(|v: &Vec<Residue>| !v.is_empty());
        let effective_k = if full_dms_export {
            usize::from(MAX_DMS_WINDOW_COLS) * 19
        } else {
            top_k.max(1)
        };
        let dms =
            hoisted.scan_windowed_dms(base_res.as_deref(), col_start, col_end, effective_k)?;
        val["dms_window"] = serde_json::to_value(dms)?;
    }
    Ok(())
}

pub(crate) fn cmd_train_3di(args: &Train3diArgs) -> anyhow::Result<()> {
    let t0 = Instant::now();
    let cfg = Train3diConfig {
        p3d_path: &args.p3d,
        vault_paths: &args.vault,
        clans_tsv_path: args.clans_tsv.as_deref(),
        scope40_p3d_path: args.scope40_p3d.as_deref(),
        min_plddt: args.min_plddt,
        max_domain_pairs: args.max_domain_pairs,
        num_seeds: args.seeds,
        scope40_max_queries: args.scope40_queries,
        write_weights_rs: args.write_weights.as_deref(),
        write_blosum_rs: args.write_blosum.as_deref(),
    };
    let report = run_train_3di_pipeline(&cfg)?;
    let elapsed = t0.elapsed();
    let peak_rss = read_proc_status_mib("VmHWM:");

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "State3Di-v2 Training Complete in {:.2?} (Peak RSS: {:.1} MiB)\n  Joined Pfam Families:      {} (Clans: {}, Total Domains: {})\n  Domain Pairs Sampled:      {} (Refined 3D Alignments: {})\n  Homologous Residue Pairs:  {}\n  Winning Seed Index:        {} (VQ-VAE Loss: {:.4}, MI: {:.4} bits)\n  Centroid Occupancy Range:  {:.2}% .. {:.2}%",
            elapsed,
            peak_rss,
            report.joined_pfam_families,
            report.joined_pfam_clans,
            report.joined_domains_total,
            report.candidate_domain_pairs,
            report.refined_domain_pairs,
            report.homologous_residue_pairs,
            report.winning_seed_index,
            report.winning_vqvae_loss,
            report.mutual_information_bits,
            report.min_centroid_occupancy_pct,
            report.max_centroid_occupancy_pct,
        );
        if let Some(ref leg) = report.legacy_scope40 {
            println!(
                "  SCOPe40 Legacy Grid:       Family={:.4}, Superfamily={:.4}, Fold={:.4}, Composite={:.4} (Queries={})",
                leg.family_auc_1st_fp,
                leg.superfamily_auc_1st_fp,
                leg.fold_auc_1st_fp,
                leg.weighted_composite_auc,
                leg.evaluated_queries,
            );
        }
        if let Some(ref tr) = report.trained_scope40 {
            println!(
                "  SCOPe40 State3Di-v2:       Family={:.4}, Superfamily={:.4}, Fold={:.4}, Composite={:.4} (Queries={})",
                tr.family_auc_1st_fp,
                tr.superfamily_auc_1st_fp,
                tr.fold_auc_1st_fp,
                tr.weighted_composite_auc,
                tr.evaluated_queries,
            );
        }
        if let Some(ref wp) = report.wrote_weights_path {
            println!("  Wrote VQ-VAE Weights:      {wp}");
        }
        if let Some(ref bp) = report.wrote_blosum_path {
            println!("  Updated BLOSUM 3Di Scores: {bp}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_p3d_constituent_sources_renders_each_source_provenance_card() {
        let sources = vec![
            StructureSourceSummaryDto::from_source(
                StructureSource::WwPdb,
                LicenseKind::Cc0PublicDomain,
                12_345,
            ),
            StructureSourceSummaryDto::from_source(
                StructureSource::AfdbSwissProt,
                LicenseKind::CcBy4Attribution,
                542_378,
            ),
            StructureSourceSummaryDto::from_source(
                StructureSource::AfdbProteome,
                LicenseKind::CcBy4Attribution,
                4_363,
            ),
            StructureSourceSummaryDto::from_source(
                StructureSource::Scope40,
                LicenseKind::Cc0PublicDomain,
                15_177,
            ),
        ];

        let rendered =
            format_p3d_constituent_sources_text("Constituent 3D Dataset Provenance", &sources);
        assert!(rendered.contains("Constituent 3D Dataset Provenance (4 sources):"));
        assert!(rendered.contains(
            "[1] pdb100: Worldwide Protein Data Bank (wwPDB / PDB100) (release pdb100, experimental, 12345 chains)"
        ));
        assert!(rendered.contains("URL:      https://www.wwpdb.org/"));
        assert!(
            rendered
                .contains("License:  CC0-1.0 (https://creativecommons.org/publicdomain/zero/1.0/)")
        );
        assert!(rendered.contains(
            "[2] afdb_swissprot: AlphaFold Protein Structure Database Swiss-Prot (EMBL-EBI / Google DeepMind) (release v4, predicted, 542378 chains)"
        ));
        assert!(rendered.contains(
            "[3] afdb_proteome: AlphaFold Protein Structure Database Reference Proteomes (EMBL-EBI / Google DeepMind) (release v4, predicted, 4363 chains)"
        ));
        assert!(rendered.contains(
            "[4] scope40: SCOPe 2.08 Structural Classification of Proteins (UC Berkeley / LBNL) (release 2.08, experimental, 15177 chains)"
        ));
        assert!(rendered.contains("URL:      https://scop.berkeley.edu/"));
        assert!(rendered.contains("Chandonia et al. (2022) Nucleic Acids Res. 50:D553-D559"));
    }
}
