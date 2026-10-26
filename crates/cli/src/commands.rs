//! Subcommand execution handlers for the `pvault` CLI.

use crate::{
    AsrArgs, CliLookupFormat, CliOutputFormat, ExportPdbArgs, FilterArgs, Ingest3dArgs, IngestArgs,
    InspectArgs, InspectScope, LookupArgs, MsaArgs, ProvenanceCliOpts, Train3diArgs,
};
use pvault_core::types::{
    CentroidPos, ClusterId, ColumnWindow, DatasetProvenance, OwnedLicensePolicy, P3dChainId,
    P3dSectionKind, Percentage, PercentageRange, ProvenancePreset, Residue, SeqId, TopologyMode,
};
use pvault_ingest::a3m_ingest::{IngestSource, ingest_from_source_into_writer_with_lineage};
use pvault_query::dsl::FilterPageRequest;
use pvault_query::reader::{
    AsrSubstitutionModel, ClusterFacetFilter, ClusterSelector, ColumnConstraint, LookupQuery,
    MsaExportQuery, MsaProjectionMode, MsaSubsamplingMode, TreeAlgorithm, TreeLeafLimit,
    TreeNodeId, VaultConservationExt, VaultEpistasisExt, VaultExportExt,
};
use pvault_query::service::{
    FederatedDedupMode, MetadataFilterSpec, VaultService, federated_lookup,
    federated_resolve_domain_architecture,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3D_FLAG_HAS_PACKED_RESIDUES, P3dIngestErrorPolicy, P3dIngestOptions,
    StructureVaultReader, Train3diConfig, ingest_3d_path, run_train_3di_pipeline,
};
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Arc;
use std::time::Instant;

fn read_proc_status_rss_and_hwm_mib() -> (f64, f64) {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return (0.0, 0.0);
    };
    let mut rss = None;
    let mut hwm = None;
    for line in status.lines() {
        if rss.is_none()
            && let Some(rest) = line.strip_prefix("VmRSS:")
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<u64>()
        {
            rss = Some((kb as f64) / 1024.0);
        } else if hwm.is_none()
            && let Some(rest) = line.strip_prefix("VmHWM:")
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<u64>()
        {
            hwm = Some((kb as f64) / 1024.0);
        }
        if rss.is_some() && hwm.is_some() {
            break;
        }
    }
    (rss.unwrap_or(0.0), hwm.unwrap_or(0.0))
}

fn read_proc_status_mib(field_prefix: &str) -> f64 {
    let (rss, hwm) = read_proc_status_rss_and_hwm_mib();
    match field_prefix {
        "VmRSS:" => rss,
        "VmHWM:" => hwm,
        _ => 0.0,
    }
}

pub(crate) fn open_companion_p3d(
    vault_path: &std::path::Path,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>> {
    if let Some(p3d_path) = explicit_p3d {
        let storage = LocalP3dMmapStorage::open(p3d_path)?;
        return Ok(Some(Arc::new(StructureVaultReader::open(storage)?)));
    }
    let sibling = vault_path.with_extension("p3d");
    if sibling.is_file() {
        let storage = LocalP3dMmapStorage::open(&sibling)?;
        return Ok(Some(Arc::new(StructureVaultReader::open(storage)?)));
    }
    if let Some(parent) = vault_path.parent().filter(|p| p.is_dir())
        && let Ok(entries) = std::fs::read_dir(parent)
    {
        let mut candidates: Vec<(u64, std::path::PathBuf)> = entries
            .filter_map(Result::ok)
            .filter_map(|e| {
                let p = e.path();
                let name = p.file_name()?.to_str()?;
                if !name.starts_with('.')
                    && p.extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("p3d"))
                    && p.is_file()
                {
                    let sz = e.metadata().map_or(0, |m| m.len());
                    Some((sz, p))
                } else {
                    None
                }
            })
            .collect();
        candidates.sort_by_key(|b| std::cmp::Reverse(b.0));
        for (_sz, p3d_path) in candidates {
            if let Ok(storage) = LocalP3dMmapStorage::open(&p3d_path)
                && let Ok(reader) = StructureVaultReader::open(storage)
            {
                return Ok(Some(Arc::new(reader)));
            }
        }
    }
    Ok(None)
}

pub(crate) fn open_vault_service(
    vault_path: &std::path::Path,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<VaultService<LocalMmapStorage>> {
    let storage = LocalMmapStorage::open(vault_path)?;
    let reader = Arc::new(VaultReader::open(storage)?);
    let mut service = VaultService::new(reader);
    if let Some(p3d) = open_companion_p3d(vault_path, explicit_p3d)? {
        service = service.with_structure_vault(p3d);
    }
    Ok(service)
}

pub(crate) fn open_vault_services(
    vault_paths: &[std::path::PathBuf],
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<Vec<(String, VaultService<LocalMmapStorage>)>> {
    if vault_paths.is_empty() {
        anyhow::bail!("At least one --vault path is required");
    }
    let mut services = Vec::with_capacity(vault_paths.len());
    for p in vault_paths {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("vault.pvault")
            .to_owned();
        let svc = open_vault_service(p, explicit_p3d)?;
        services.push((name, svc));
    }
    Ok(services)
}

pub(crate) fn build_provenance_from_cli(
    opts: &ProvenanceCliOpts,
    fallback_name: &str,
) -> anyhow::Result<DatasetProvenance> {
    let (inferred_preset, inferred_rel) = ProvenancePreset::infer_from_filename(fallback_name)
        .unwrap_or((ProvenancePreset::Custom, "1.0"));
    let preset = match opts.source_preset.as_deref() {
        Some(raw) => ProvenancePreset::parse_cli(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid --source-preset '{raw}' (expected pfam-a, uniref30, uniprot-swissprot, colabfold-envdb, wwpdb, afdb-v4, or custom)"
            )
        })?,
        None => inferred_preset,
    };
    let release = opts
        .release
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(inferred_rel);
    let mut prov = DatasetProvenance::from_preset(preset, release);
    if let Some(ref url) = opts.source_url
        && !url.trim().is_empty()
    {
        url.trim().clone_into(&mut prov.source_url);
    }
    if let Some(ref lic) = opts.license {
        let lower = lic.trim().to_ascii_lowercase();
        prov.license_policy = match lower.as_str() {
            "cc0" | "cc0-1.0" => OwnedLicensePolicy::PublicDomainCc0 {
                license_url: "https://creativecommons.org/publicdomain/zero/1.0/".to_owned(),
            },
            "cc-by" | "cc-by-4.0" => OwnedLicensePolicy::AttributionCcBy4 {
                license_url: "https://creativecommons.org/licenses/by/4.0/".to_owned(),
                citation: opts
                    .citation
                    .clone()
                    .unwrap_or_else(|| prov.license_policy.as_borrowed().citation().to_owned()),
                modification_notice:
                    "Indexed and rANS-delta encoded into .pvault/.p3d format by pvault.".to_owned(),
            },
            "mit" | "apache-2.0" => OwnedLicensePolicy::PermissiveOpenSource {
                spdx_id: lic.trim().to_uppercase(),
                license_url: "https://opensource.org/licenses/Apache-2.0".to_owned(),
            },
            "proprietary" => OwnedLicensePolicy::ProprietaryCustomer {
                tenant_scope: "customer".to_owned(),
            },
            "non-commercial" | "cc-by-nc" | "cc-by-nc-sa-4.0" => {
                OwnedLicensePolicy::NonCommercialRestricted {
                    spdx_id: "CC-BY-NC-SA-4.0".to_owned(),
                    restriction_reason: "Non-commercial research use only".to_owned(),
                }
            }
            _ => anyhow::bail!(
                "Invalid --license '{lic}' (expected cc0-1.0, cc-by-4.0, mit, apache-2.0, proprietary, or non-commercial)"
            ),
        };
    } else if let Some(ref cit) = opts.citation
        && let OwnedLicensePolicy::AttributionCcBy4 { citation, .. } = &mut prov.license_policy
    {
        cit.trim().clone_into(citation);
    }
    Ok(prov)
}

pub(crate) fn cmd_ingest(args: &IngestArgs, compute_threads: usize) -> anyhow::Result<()> {
    let source = IngestSource::resolve(
        &args.input,
        args.format.into(),
        args.clusters_tsv.as_deref(),
        args.ffindex.as_deref(),
    )?;
    let fallback_name = args
        .output
        .file_name()
        .or_else(|| args.input.file_name())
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
    Ok(())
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
            .file_name()
            .or_else(|| args.output.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("structures.p3d");
        Some(build_provenance_from_cli(&args.provenance, fallback_name)?)
    } else {
        None
    };
    let options = P3dIngestOptions {
        provenance_override,
        source_override: args.source.to_source_override(),
        chain_filter: args.chain,
        error_policy: P3dIngestErrorPolicy::SkipMalformedEntries,
        ..P3dIngestOptions::default()
    };
    let t0 = Instant::now();
    let stats = ingest_3d_path(&args.input, &args.output, &options)?;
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

pub(crate) fn cmd_export_pdb(
    args: &ExportPdbArgs,
    explicit_p3d: Option<&std::path::Path>,
    state_idx: u16,
) -> anyhow::Result<()> {
    let is_standalone_p3d = args
        .vault
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("p3d"));

    let pdb_text = if is_standalone_p3d {
        let p3d = StructureVaultReader::open_path(&args.vault)?;
        let selector_owned;
        let selector = if let Some(raw_sid) = args.target.seq_id {
            let cid = P3dChainId::new(raw_sid)
                .ok_or_else(|| anyhow::anyhow!("Invalid chain/seq_id {raw_sid}"))?;
            selector_owned = format!("chain_{}", cid.get());
            selector_owned.as_str()
        } else if let Some(ref acc_query) = args.target.accession {
            acc_query.as_str()
        } else {
            anyhow::bail!("One of --seq-id or --accession is required");
        };
        p3d.export_chain_pdb(selector, state_idx)?
    } else {
        let service = open_vault_service(&args.vault, explicit_p3d)?;
        let seq_id = if let Some(raw_sid) = args.target.seq_id {
            SeqId::new(raw_sid).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_sid}"))?
        } else if let Some(ref acc) = args.target.accession {
            let recs = service.lookup(LookupQuery::ExactAccession(acc))?;
            let rec = recs.first().ok_or_else(|| {
                anyhow::anyhow!("Accession '{acc}' not found in {}", args.vault.display())
            })?;
            SeqId::new(rec.seq_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {}", rec.seq_id))?
        } else {
            anyhow::bail!("One of --seq-id or --accession is required");
        };
        service.export_sequence_pdb(seq_id, state_idx)?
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

    if args.json {
        let val = serde_json::json!({
            "vault_type": "p3d",
            "version": header.version,
            "flags": header.flags,
            "has_packed_residues": has_packed_residues,
            "total_chains": header.num_chains,
            "total_conformations": header.num_conformations,
            "total_residues": total_residues,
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
    let pol = prov.license_policy.as_borrowed();
    println!(
        "  Provenance ({:?}):\n    Source:      {} (release {})\n    URL:         {}\n    License:     {} ({})",
        prov.origin,
        prov.source_name,
        prov.release_version,
        prov.source_url,
        pol.spdx_id(),
        pol.license_url(),
    );
    if !pol.citation().is_empty() {
        println!("    Citation:    {}", pol.citation());
    }
    if let Some(bio) = prov.biological_content_digest {
        println!("    Bio Digest:  {}", bio.to_hex());
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Dispatches standalone .p3d overview, .pvault overview, and single-cluster inspection with epistasis/fitness"
)]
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
    let service = open_vault_service(&args.vault, explicit_p3d)?;

    match args.resolve_scope()? {
        InspectScope::SingleCluster(sel) => {
            let dto = service.inspect_cluster(sel, 8)?;
            let mut val = serde_json::to_value(&dto)?;
            let cid = ClusterId::new(dto.cluster_id)
                .ok_or_else(|| anyhow::anyhow!("Invalid cluster_id"))?;
            if args.epistasis {
                let ep =
                    service.compute_column_epistasis(ClusterSelector::ById(cid), None, 32, 16)?;
                val["epistasis"] = serde_json::to_value(ep)?;
            }
            if let Some(ref seq_str) = args.construct_seq {
                let res: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
                let prof = service
                    .reader()
                    .compute_filtered_column_profile(cid, None)?;
                let fit = service
                    .reader()
                    .evaluate_construct_fitness(cid, &prof, &res)?;
                val["construct_fitness"] = serde_json::to_value(fit)?;
            }
            println!("{}", serde_json::to_string_pretty(&val)?);
        }
        InspectScope::VaultOverview => {
            let overview = service.vault_overview();
            let res_cfg = pvault_storage::config::PvaultResourceConfig::global();
            if args.json {
                let mut val = serde_json::to_value(&overview)?;
                val["resource_config"] = serde_json::to_value(res_cfg)?;
                println!("{}", serde_json::to_string_pretty(&val)?);
                return Ok(());
            }
            println!(
                "Vault: {}\n  TopologyMode: {}\n  Clusters:     {}\n  Sequences:    {}\n  Residues:     {}",
                args.vault.display(),
                overview.topology_mode,
                overview.total_clusters,
                overview.total_sequences,
                overview.total_residues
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
            let prov = &overview.provenance;
            let pol = prov.license_policy.as_borrowed();
            println!(
                "  Provenance ({:?}):\n    Source:      {} (release {})\n    URL:         {}\n    License:     {} ({})",
                prov.origin,
                prov.source_name,
                prov.release_version,
                prov.source_url,
                pol.spdx_id(),
                pol.license_url(),
            );
            if !pol.citation().is_empty() {
                println!("    Citation:    {}", pol.citation());
            }
            if let Some(bio) = prov.biological_content_digest {
                println!("    Bio Digest:  {}", bio.to_hex());
            }
            if let Some(merkle) = prov.merkle_root_sha256 {
                println!("    Merkle Root: {}", merkle.to_hex());
            }
            if let Some(ref topo) = prov.topology {
                for art in topo.artifacts() {
                    println!(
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
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "CLI lookup dispatcher handling accession, prefix, stem, seq-id, seq-exact, and domain architecture output formats"
)]
pub(crate) fn cmd_lookup(
    args: &LookupArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let services = open_vault_services(&args.vault, explicit_p3d)?;
    let mut out = std::io::stdout().lock();

    if let Some(ref dom_stem) = args.target.domains {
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
        match args.format {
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
        return Ok(());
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

    match args.format {
        CliLookupFormat::Fasta => {
            for rec in &records {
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
            for rec in &records {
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
            let rendered = serde_json::to_string_pretty(&records)?;
            if let Err(e) = writeln!(out, "{rendered}")
                && e.kind() != std::io::ErrorKind::BrokenPipe
            {
                return Err(e.into());
            }
        }
    }
    Ok(())
}

pub(crate) fn cmd_filter(
    args: &FilterArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let service = open_vault_service(&args.vault, explicit_p3d)?;
    let page_limit = u16::try_from(args.limit).unwrap_or(u16::MAX);
    let page = if matches!(args.format, CliOutputFormat::Json) && !args.all {
        FilterPageRequest::new_interactive(args.offset, Some(page_limit))
    } else {
        FilterPageRequest::summary_only()
    };

    let spec =
        MetadataFilterSpec::parse_where(args.where_clause.as_deref(), args.biophysics_mode.into())?
            .with_page(page);

    let mut report = service.filter_metadata_with_summary(&spec)?;
    let mut out = std::io::stdout().lock();

    let start_rank = usize::try_from(args.offset).unwrap_or(usize::MAX);
    let max_take = if args.all {
        usize::MAX
    } else {
        args.limit as usize
    };

    match args.format {
        CliOutputFormat::Json => {
            if args.all {
                let mut all_records = Vec::new();
                let mut cur_off = args.offset;
                while cur_off < report.bitmap.len() {
                    let chunk = service.materialize_filter_page(
                        &report.bitmap,
                        FilterPageRequest {
                            offset: cur_off,
                            limit: 500,
                        },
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
            for raw_id in report.bitmap.iter().skip(start_rank).take(max_take) {
                if let Some(sid) = SeqId::new(raw_id)
                    && let Ok((acc, desc)) = service.reader().metadata().get_header(sid)
                {
                    writeln!(out, "{raw_id}\t{acc}\t{desc}")?;
                }
            }
        }
        CliOutputFormat::Fasta | CliOutputFormat::A3m => {
            let mut cluster_cache = None;
            let mut seq_scratch = Vec::new();
            for raw_id in report.bitmap.iter().skip(start_rank).take(max_take) {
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
    let where_spec =
        MetadataFilterSpec::parse_where(args.where_clause.as_deref(), args.biophysics_mode.into())?;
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
