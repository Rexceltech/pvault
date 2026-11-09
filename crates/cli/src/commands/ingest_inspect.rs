//! Ingest, 3D Ingest, PDB Export, Vault/Cluster Inspect, and 3Di Training CLI Handlers.

use super::{build_provenance_from_cli, open_vault_service, read_proc_status_mib};
use crate::{
    ExportPdbArgs, Ingest3dArgs, IngestArgs, IngestTaxonomyArgs, InspectArgs, InspectScope,
    Merge3dArgs, Train3diArgs,
};
use pvault_core::types::{
    ClusterId, DatasetProvenance, P3dSectionKind, ProvenancePreset, Residue, SeqId,
    StructureSourceSummaryDto, TopologyMode,
};
use pvault_ingest::a3m_ingest::{IngestSource, ingest_from_source_into_writer_with_lineage};
use pvault_ingest::p3d_ingest::{P3dIngestErrorPolicy, P3dIngestOptions, merge_p3d_vaults};
use pvault_ingest::{Train3diConfig, ingest_3d_paths, run_train_3di_pipeline};
use pvault_query::reader::ClusterSelector;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::metadata::{UniProtReferenceTable, set_global_uniprot_reference};
use pvault_storage::p3d::{P3D_FLAG_HAS_PACKED_RESIDUES, StructureVaultReader};
use pvault_storage::writer::VaultWriter;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

fn resolve_ingest_paths(args: &IngestArgs) -> anyhow::Result<(Vec<PathBuf>, PathBuf)> {
    let preset_opt = args
        .provenance
        .source_preset
        .as_deref()
        .and_then(ProvenancePreset::parse_cli);

    let output_path = if let Some(ref out) = args.output {
        out.clone()
    } else if let Some(preset) = preset_opt {
        match preset {
            ProvenancePreset::UniProtSwissProt => PathBuf::from("data/sprot2503.pvault"),
            ProvenancePreset::PfamA => PathBuf::from("data/pfam_a.pvault"),
            ProvenancePreset::UniRef30 => PathBuf::from("data/uniref30_2601.pvault"),
            ProvenancePreset::ColabFoldEnvDb => PathBuf::from("data/colabfold_envdb.pvault"),
            _ => anyhow::bail!(
                "--output is required unless --source-preset is sprot, pfam, uniref30, or envdb"
            ),
        }
    } else {
        anyhow::bail!(
            "--output is required (or specify --source-preset sprot|pfam|uniref30|envdb)"
        );
    };

    let data_dir = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("data"));

    let input_paths = if !args.input.is_empty() {
        args.input.clone()
    } else if let Some(preset) = preset_opt {
        match preset {
            ProvenancePreset::UniProtSwissProt => {
                let mut found = None;
                for rel in [
                    "sprot_staging",
                    "mini_swissprot2503",
                    "swissprot/uniprot_sprot.fasta.gz",
                    "uniprot_sprot.fasta.gz",
                ] {
                    let cand = data_dir.join(rel);
                    if cand.exists() {
                        found = Some(cand);
                        break;
                    }
                }
                vec![found.unwrap_or_else(|| data_dir.join("mini_swissprot2503"))]
            }
            ProvenancePreset::PfamA => {
                let mut pfam_files = Vec::new();
                for name in ["Pfam-A.seed.gz", "Pfam-A.rp15.gz", "Pfam-A.rp35.gz"] {
                    let p = data_dir.join(name);
                    if p.exists() {
                        pfam_files.push(p);
                    }
                }
                let full_p = data_dir.join("Pfam-A.full.gz");
                if pfam_files.is_empty() && full_p.exists() {
                    pfam_files.push(full_p);
                } else if pfam_files.is_empty() {
                    pfam_files.push(data_dir.join("Pfam-A.seed.gz"));
                }
                pfam_files
            }
            ProvenancePreset::UniRef30 => {
                let staging = data_dir.join("uniref30_staging");
                let canonical = data_dir.join("uniref30");
                if staging.exists() {
                    vec![staging]
                } else {
                    vec![canonical]
                }
            }
            ProvenancePreset::ColabFoldEnvDb => {
                let staging = data_dir.join("envdb_staging");
                let canonical = data_dir.join("colabfold_envdb_2023");
                if staging.exists() {
                    vec![staging]
                } else {
                    vec![canonical]
                }
            }
            _ => anyhow::bail!(
                "--input is required unless --source-preset is sprot, pfam, uniref30, or envdb"
            ),
        }
    } else {
        anyhow::bail!("--input is required (or specify --source-preset sprot|pfam|uniref30|envdb)");
    };

    Ok((input_paths, output_path))
}

fn discover_reference_file(
    explicit: Option<&Path>,
    output_dir: &Path,
    candidates: &[&str],
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    for rel in candidates {
        let p = output_dir.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    for rel in candidates {
        let p = Path::new("data").join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn auto_load_reference_table(
    explicit_speclist: Option<&Path>,
    explicit_sprot_dat: Option<&Path>,
    output_dir: &Path,
) -> anyhow::Result<Vec<pvault_core::types::OwnedInputArtifact>> {
    let speclist_path = discover_reference_file(
        explicit_speclist,
        output_dir,
        &[".reference/speclist.txt", "speclist.txt"],
    );
    let sprot_dat_path = discover_reference_file(
        explicit_sprot_dat,
        output_dir,
        &[
            ".reference/uniprot_sprot.dat.gz",
            "uniprot_sprot.dat.gz",
            ".reference/uniprot_sprot.dat",
            "uniprot_sprot.dat",
        ],
    );
    if speclist_path.is_some() || sprot_dat_path.is_some() {
        let ref_table = UniProtReferenceTable::load_from_paths(
            speclist_path.as_deref(),
            sprot_dat_path.as_deref(),
        )?;
        println!(
            "Loaded UniProt reference table: {} organism codes, {} Swiss-Prot entries",
            ref_table.mnemonic_count(),
            ref_table.record_count()
        );
        let arts = ref_table.artifacts().to_vec();
        set_global_uniprot_reference(Some(Arc::new(ref_table)));
        Ok(arts)
    } else {
        Ok(Vec::new())
    }
}

fn refresh_sibling_tax_pvtax(output_path: &Path) {
    let output_dir = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let tax_path = if output_dir.join("tax.pvtax").is_file() {
        output_dir.join("tax.pvtax")
    } else if Path::new("data/tax.pvtax").is_file() {
        PathBuf::from("data/tax.pvtax")
    } else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(output_dir) else {
        return;
    };
    let mut sibling_vaults = Vec::new();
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
        {
            sibling_vaults.push(p);
        }
    }
    sibling_vaults.sort();
    if !sibling_vaults.is_empty() {
        let _ = pvault_storage::taxonomy::TaxPvtaxBuilder::refresh_vault_superkingdom_tables(
            &tax_path,
            &sibling_vaults,
        );
    }
}

pub(crate) fn cmd_ingest(
    args: &IngestArgs,
    explicit_p3d: Option<&std::path::Path>,
    compute_threads: usize,
) -> anyhow::Result<()> {
    pvault_storage::spool::set_evict_consumed_source_files(args.evict_source);
    let (input_paths, output_path) = resolve_ingest_paths(args)?;
    let source = IngestSource::resolve_multi(
        &input_paths,
        args.format.into(),
        args.clusters_tsv.as_deref(),
        args.ffindex.as_deref(),
    )?;
    let fallback_name = output_path
        .file_name()
        .or_else(|| input_paths.first().and_then(|p| p.file_name()))
        .and_then(|s| s.to_str())
        .unwrap_or("vault.pvault");
    let mut prov = build_provenance_from_cli(&args.provenance, fallback_name)?;
    let spool_dir = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));

    if args.no_reference_join {
        set_global_uniprot_reference(None);
    } else {
        prov.reference_artifacts = auto_load_reference_table(
            args.speclist.as_deref(),
            args.uniprot_dat.as_deref(),
            spool_dir,
        )?;
    }

    let t0 = Instant::now();
    let mut writer = VaultWriter::new(TopologyMode::Monolithic)
        .with_header_codec(args.header_codec.into())
        .with_spool_dir(spool_dir);
    let (count, lineage) = ingest_from_source_into_writer_with_lineage(&source, &mut writer)?;
    let total_seqs = writer.total_ingested_seqs();
    let total_residues = writer.total_ingested_residues();
    prov.topology = Some(lineage);
    prov.merkle_root_sha256 = prov.compute_combined_merkle_root();
    writer = writer.with_provenance(prov);
    let parse_elapsed = t0.elapsed();
    let rss_after_parse = read_proc_status_mib("VmRSS:");
    let t_write = Instant::now();
    writer.finish(&output_path)?;
    let write_elapsed = t_write.elapsed();
    let total_elapsed = t0.elapsed();
    let peak_rss = read_proc_status_mib("VmHWM:");
    println!(
        "Ingested {count} clusters ({total_seqs} sequences, {total_residues} residues) into {} [threads={compute_threads}]\n  Parse + Delta Extract: {:.2?} (RSS: {:.1} MiB)\n  rANS + Index Write:    {:.2?} (Peak RSS: {:.1} MiB)\n  Total Time:            {:.2?}",
        output_path.display(),
        parse_elapsed,
        rss_after_parse,
        write_elapsed,
        peak_rss,
        total_elapsed
    );
    prewarm_companion_p3d_join_for_vault(&output_path, explicit_p3d);
    refresh_sibling_tax_pvtax(&output_path);
    Ok(())
}

pub(crate) fn cmd_ingest_taxonomy(args: &IngestTaxonomyArgs) -> anyhow::Result<()> {
    let t0 = Instant::now();
    let stats = if args.refresh_vaults {
        pvault_storage::taxonomy::TaxPvtaxBuilder::refresh_vault_superkingdom_tables(
            &args.output,
            &args.vault,
        )?
    } else {
        let input = args
            .input
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--input is required unless --refresh-vaults is set"))?;
        let source = pvault_storage::taxonomy::TaxonomyInputSource::detect(input)?;
        pvault_storage::taxonomy::TaxPvtaxBuilder::build_to_file_with_vaults(
            &source,
            &args.output,
            &args.release,
            &args.vault,
        )?
    };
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
    let is_shared_structures_output = p3d_output_path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| {
            n.eq_ignore_ascii_case("structures.p3d") || n.eq_ignore_ascii_case("structures_new.p3d")
        });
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
            && (pvault_storage::p3d::resolve_companion_p3d_path(&p, None)
                .is_some_and(|comp| comp == p3d_output_path)
                || (is_shared_structures_output && !p.with_extension("p3d").is_file()))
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
        sifts_uniprot_tsv: args.sifts.clone(),
        sifts_taxonomy_tsv: args.sifts_taxonomy.clone(),
        error_policy: P3dIngestErrorPolicy::SkipMalformedEntries,
        ..P3dIngestOptions::default()
    };
    let out_dir = args
        .output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let _ = auto_load_reference_table(None, None, out_dir)?;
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
    let out_dir = args
        .output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let _ = auto_load_reference_table(None, None, out_dir)?;
    let t0 = Instant::now();
    let options = P3dIngestOptions {
        exclude_source: args
            .exclude_source
            .and_then(crate::CliStructureSource::to_source_override),
        sifts_uniprot_tsv: args.sifts.clone(),
        sifts_taxonomy_tsv: args.sifts_taxonomy.clone(),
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
    let mut sources_json = serde_json::Map::new();
    for dto in p3d.source_breakdown() {
        if dto.chain_count > 0 {
            sources_json.insert(
                dto.source_id.clone(),
                serde_json::Value::from(dto.chain_count),
            );
        }
    }
    let mut licenses_json = serde_json::Map::new();
    for (lic, cnt) in p3d.index_view().soa_3d().summarize_licenses() {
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
                attach_cli_hoisted_suite(
                    &hoisted,
                    args.construct_seq.as_deref(),
                    args.batch_fasta.as_deref(),
                    args.dms_window.as_deref(),
                    16,
                    false,
                    &mut val,
                )?;
            }
            println!("{}", serde_json::to_string_pretty(&val)?);
        }
        InspectScope::VaultOverview => inspect_vault_overview(args, &service)?,
    }
    Ok(())
}

pub(crate) fn cmd_audit(
    args: &crate::AuditArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    use pvault_query::reader::{
        MAX_DMS_WINDOW_COLS, parse_batch_fasta_constructs, parse_dms_window_spec,
    };

    let service = open_vault_service(&args.vault, explicit_p3d)?;
    let vault_label = args.vault.display().to_string();
    let raw_fasta_or_seq = resolve_cli_audit_fasta_or_seq(args)?;
    let group = pvault_query::service::ResolvedVaultTargets::single(vault_label.clone(), service);
    let (_, service, cid) = group.resolve_construct_cluster_target(
        args.cluster_id,
        args.family.as_deref(),
        raw_fasta_or_seq.as_deref(),
        None,
    )?;

    let batch_seqs = match args.batch_fasta.as_deref() {
        Some(fasta_path) => {
            let raw_fasta = std::fs::read_to_string(fasta_path)?;
            Some(parse_batch_fasta_constructs(&raw_fasta)?)
        }
        None => None,
    };
    let dms_span_1idx = match args.dms_window.as_deref() {
        Some(win_spec) => Some(parse_dms_window_spec(win_spec)?),
        None => None,
    };
    let effective_top_k = if args.output.is_some() && dms_span_1idx.is_some() {
        usize::from(MAX_DMS_WINDOW_COLS) * 19
    } else {
        args.top_k.max(1)
    };

    let effective_fasta = raw_fasta_or_seq.as_deref().unwrap_or("");
    let audit_report = service.audit_construct(&pvault_query::service::ConstructAuditQuery {
        fasta_or_seq: effective_fasta,
        cluster_selector: Some(ClusterSelector::ById(cid)),
        candidate_seqs: None,
        intent: args.intent.into(),
        pairing_strategy: args.pairing.into(),
        pass_mode: pvault_core::search::HomologSearchPassMode::TwoPassAdaptive,
        top_k: effective_top_k,
        include_epistasis: true,
        include_rescue: args.include_rescue,
        batch_construct_seqs: batch_seqs.as_deref(),
        dms_span_1idx,
    })?;

    let mut val = serde_json::json!({
        "vault": vault_label,
        "cluster_id": cid.get(),
        "status": audit_report.status,
        "error_count": audit_report.error_count,
        "warning_count": audit_report.warning_count,
        "skipped_count": audit_report.skipped_count,
        "pass_count": audit_report.pass_count,
        "intent": audit_report.intent,
        "diagnostics": audit_report.diagnostics,
        "audit": audit_report,
    });

    populate_cli_audit_top_level_fields(&audit_report, raw_fasta_or_seq.is_some(), &mut val)?;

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
    print_audit_construct_text(args, cid, &val);
    Ok(())
}

fn populate_cli_audit_top_level_fields(
    audit_report: &pvault_query::service::ConstructAuditReportDto,
    has_explicit_seq: bool,
    val: &mut serde_json::Value,
) -> anyhow::Result<()> {
    if let Some(gating) = audit_report.epistasis_gating_mode {
        val["epistasis_gating_mode"] = serde_json::to_value(gating)?;
    }
    if let Some(ref ep) = audit_report.epistasis {
        val["epistasis"] = serde_json::to_value(ep)?;
    }
    if let Some(ref lb) = audit_report.batch_leaderboard {
        val["batch_leaderboard"] = serde_json::to_value(lb)?;
    }
    if let Some(ref dms) = audit_report.dms_window {
        val["dms_window"] = serde_json::to_value(dms)?;
    }
    if has_explicit_seq && let Some(ch0) = audit_report.chains.first() {
        if let Some(ref fit) = ch0.construct_fitness {
            val["construct_fitness"] = serde_json::to_value(fit)?;
        }
        val["construct_topology"] = serde_json::json!({
            "has_signal_peptide": ch0.has_signal_peptide,
            "signal_peptide_cleavage_pos": ch0.signal_peptide_cleavage_pos,
            "tm_helices": ch0.tm_helices,
            "coiled_coils": ch0.coiled_coils,
            "longest_idr": ch0.longest_idr,
        });
        val["soluble_core_crop"] = serde_json::to_value(&ch0.soluble_core_crop)?;
        if let Some(ref rescue) = ch0.construct_rescue {
            val["construct_rescue"] = serde_json::to_value(rescue)?;
        }
        if !ch0.recommended_variants.is_empty() {
            val["recommended_variants"] = serde_json::to_value(&ch0.recommended_variants)?;
        }
    }
    Ok(())
}

fn resolve_cli_audit_fasta_or_seq(args: &crate::AuditArgs) -> anyhow::Result<Option<String>> {
    if let Some(ref fasta_arg) = args.fasta {
        let candidate_path = std::path::Path::new(fasta_arg);
        if candidate_path.is_file() {
            return Ok(Some(std::fs::read_to_string(candidate_path)?));
        }
        return Ok(Some(fasta_arg.clone()));
    }
    Ok(args.construct_seq.clone())
}

fn attach_cli_hoisted_suite(
    hoisted: &pvault_query::reader::HoistedClusterEpistasisTable,
    construct_seq: Option<&str>,
    batch_fasta: Option<&std::path::Path>,
    dms_window: Option<&str>,
    top_k: usize,
    full_dms_export: bool,
    val: &mut serde_json::Value,
) -> anyhow::Result<()> {
    use pvault_query::reader::{
        HoistedConstructSuiteRequest, MAX_DMS_WINDOW_COLS, parse_batch_fasta_constructs,
        parse_dms_window_spec,
    };

    let base_res: Option<Vec<Residue>> = construct_seq
        .map(|s| s.bytes().filter_map(Residue::from_ascii).collect())
        .filter(|v: &Vec<Residue>| !v.is_empty());
    let batch_seqs = match batch_fasta {
        Some(fasta_path) => {
            let raw_fasta = std::fs::read_to_string(fasta_path)?;
            Some(parse_batch_fasta_constructs(&raw_fasta)?)
        }
        None => None,
    };
    let dms_span_1idx = match dms_window {
        Some(win_spec) => Some(parse_dms_window_spec(win_spec)?),
        None => None,
    };
    let dms_top_k = if full_dms_export {
        usize::from(MAX_DMS_WINDOW_COLS) * 19
    } else {
        top_k.max(1)
    };
    let suite = hoisted.evaluate_suite(&HoistedConstructSuiteRequest {
        base_residues: base_res.as_deref(),
        include_single_fitness: base_res.is_some(),
        batch_construct_seqs: batch_seqs.as_deref(),
        dms_span_1idx,
        dms_top_k,
    })?;
    if let (Some(obj), Some(suite_obj)) = (
        val.as_object_mut(),
        serde_json::to_value(&suite)?.as_object(),
    ) {
        obj.extend(suite_obj.clone());
        if let Some(ref res) = base_res {
            let biophys = pvault_core::biophysics::BiophysicsSummaryDto::from_residues(res);
            let sp_cleavage_pos = pvault_core::biophysics::signal_peptide_cleavage_pos(res);
            let soluble_core_crop = pvault_core::biophysics::compute_soluble_core_crop(res);
            obj.insert(
                "construct_topology".to_owned(),
                serde_json::json!({
                    "has_signal_peptide": biophys.has_signal_peptide,
                    "signal_peptide_cleavage_pos": sp_cleavage_pos,
                    "tm_helices": biophys.tm_helices,
                    "coiled_coils": biophys.coiled_coils,
                    "longest_idr": biophys.longest_idr,
                }),
            );
            obj.insert(
                "soluble_core_crop".to_owned(),
                serde_json::to_value(&soluble_core_crop)?,
            );
        }
    }
    Ok(())
}

fn print_audit_construct_text(args: &crate::AuditArgs, cid: ClusterId, val: &serde_json::Value) {
    let status = val["status"]
        .as_str()
        .unwrap_or("pass")
        .to_ascii_uppercase();
    let err_cnt = val["error_count"].as_u64().unwrap_or(0);
    let warn_cnt = val["warning_count"].as_u64().unwrap_or(0);
    let skipped_cnt = val["skipped_count"].as_u64().unwrap_or(0);
    let pass_cnt = val["pass_count"].as_u64().unwrap_or(0);
    println!(
        "Pre-Flight Construct Audit (Cluster {} in {}): {} [errors={}, warnings={}, passed={}, skipped={}]",
        cid.get(),
        args.vault.display(),
        status,
        err_cnt,
        warn_cnt,
        pass_cnt,
        skipped_cnt,
    );
    if let Some(diags) = val.get("diagnostics").and_then(serde_json::Value::as_array)
        && !diags.is_empty()
    {
        println!("  Pre-Flight Diagnostics ({}):", diags.len());
        for d in diags {
            let sev = d["severity"]
                .as_str()
                .unwrap_or("skipped")
                .to_ascii_uppercase();
            let cat = d["category"].as_str().unwrap_or("sequence");
            let code = d["code"].as_str().unwrap_or("-");
            let msg = d["message"].as_str().unwrap_or("-");
            println!("    [{sev:<7}] ({cat:<9}) {code}: {msg}");
            if let Some(rem) = d["remediation"].as_str() {
                println!("              Remediation: {rem}");
            }
        }
    }
    if let Some(variants) = val
        .get("recommended_variants")
        .and_then(serde_json::Value::as_array)
        && !variants.is_empty()
    {
        println!("  Synthesized Construct Variants ({}):", variants.len());
        for v in variants {
            println!(
                "    - {} ({}) [muts={}, dSAP={:+.2}, pI={:.2}, GRAVY={:+.2}]",
                v["variant_id"].as_str().unwrap_or("-"),
                v["label"].as_str().unwrap_or("-"),
                v["mutation_count"].as_u64().unwrap_or(0),
                v["predicted_delta_sap_8a"].as_f64().unwrap_or(0.0),
                v["isoelectric_point"].as_f64().unwrap_or(7.0),
                v["gravy"].as_f64().unwrap_or(0.0),
            );
        }
    }
    if let Some(fit) = val.get("construct_fitness") {
        println!("  Single Construct Fitness: {fit}");
    }
    if let Some(topo) = val.get("construct_topology") {
        println!(
            "  Construct Topology: has_signal_peptide={} cleavage_pos={:?} tm_helices={} coiled_coils={} longest_idr={}",
            topo["has_signal_peptide"].as_bool().unwrap_or(false),
            topo["signal_peptide_cleavage_pos"].as_u64(),
            topo["tm_helices"].as_u64().unwrap_or(0),
            topo["coiled_coils"].as_u64().unwrap_or(0),
            topo["longest_idr"].as_u64().unwrap_or(0),
        );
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
        print_dms_window_text(args.top_k.max(1), dms);
    }
    if let Some(rescue) = val.get("construct_rescue") {
        print_construct_rescue_text(rescue);
    }
}

fn print_dms_window_text(top_k: usize, dms: &serde_json::Value) {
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
        for m in singles.iter().take(top_k) {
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
        for m in doubles.iter().take(top_k) {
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

fn print_construct_rescue_text(rescue: &serde_json::Value) {
    let nd = &rescue["n_degron_audit"];
    println!(
        "  Wet-Lab Construct Rescue (E16/E18/E19): N-term={}{}, MAP={} ({}%), recommendation={}",
        nd["first_residue"].as_str().unwrap_or("?"),
        nd["penultimate_residue"].as_str().unwrap_or("?"),
        nd["map_outcome"].as_str().unwrap_or("-"),
        nd["map_excision_probability_pct"].as_u64().unwrap_or(0),
        nd["recommendation"].as_str().unwrap_or("-"),
    );
    if let Some(muts) = rescue["pross_rescue_mutations"].as_array()
        && !muts.is_empty()
    {
        println!("    PROSS Surface Rescue Mutations ({}):", muts.len());
        for m in muts {
            println!(
                "      {}{}{} (SAP={:.2}, dSAP={:+.2}, freq={}%, log2_odds={:+.2})",
                m["wt_aa"].as_str().unwrap_or("?"),
                m["position_1based"].as_u64().unwrap_or(0),
                m["target_aa"].as_str().unwrap_or("?"),
                m["wt_sap_8a"].as_f64().unwrap_or(0.0),
                m["predicted_delta_sap_8a"].as_f64().unwrap_or(0.0),
                m["homolog_freq_pct"].as_u64().unwrap_or(0),
                m["pssm_log2_odds"].as_f64().unwrap_or(0.0),
            );
        }
    }
    if let Some(patches) = rescue["serp_patches"].as_array()
        && !patches.is_empty()
    {
        println!("    SERP Crystallization Patches ({}):", patches.len());
        for p in patches {
            let subs = p["suggested_substitutions"].as_array().map_or_else(
                || "-".to_owned(),
                |arr| {
                    arr.iter()
                        .filter_map(serde_json::Value::as_str)
                        .collect::<Vec<_>>()
                        .join("+")
                },
            );
            println!(
                "      {} [motif={} {}..={}, H={:.2} bits, mean_SAP={:.2}, trevino_guarded={}]",
                subs,
                p["motif"].as_str().unwrap_or("-"),
                p["start_1based"].as_u64().unwrap_or(0),
                p["end_1based"].as_u64().unwrap_or(0),
                p["mean_shannon_entropy_bits"].as_f64().unwrap_or(0.0),
                p["mean_sap_8a"].as_f64().unwrap_or(0.0),
                p["trevino_solubility_guarded"].as_bool().unwrap_or(false),
            );
        }
    }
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
    use pvault_core::types::{LicenseKind, StructureSource};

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
