//! Ingest, 3D Ingest, PDB Export, Vault/Cluster Inspect, and 3Di Training CLI Handlers.

use super::ingest_preflight::{
    Merge3dPreflightCtx, ReferenceJoinPolicy, SeqIngestPreflightCtx, StructureIngestPreflightCtx,
    ValidatedReferencePaths, output_parent_dir, run_merge_3d_preflight, run_seq_ingest_preflight,
    run_structure_ingest_preflight, validate_reference_join_policy,
};
use super::{build_provenance_from_cli, open_vault_service, read_proc_status_mib};
use crate::{
    ExportPdbArgs, Ingest3dArgs, IngestArgs, IngestTaxonomyArgs, InspectArgs, InspectScope,
    Merge3dArgs, ReferenceJoinCliOpts, RefreshPdomArgs, Train3diArgs,
};
use pvault_core::types::{
    ClusterId, DatasetProvenance, P3dSectionKind, ProvenancePreset, Residue, SeqId,
    StructureSourceSummaryDto, TopologyMode,
};
use pvault_ingest::a3m_ingest::ingest_from_source_into_writer_with_lineage;
use pvault_ingest::p3d_ingest::{P3dIngestErrorPolicy, P3dIngestOptions, merge_p3d_vaults};
use pvault_ingest::{Train3diConfig, ingest_3d_paths, run_train_3di_pipeline};
use pvault_query::reader::ClusterSelector;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::metadata::{UniProtReferenceTable, set_global_uniprot_reference};
use pvault_storage::p3d::{P3D_FLAG_HAS_PACKED_RESIDUES, StructureVaultReader};
use pvault_storage::spool::DiskHeadroomPolicy;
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
            ProvenancePreset::ColabFoldEnvDb => PathBuf::from("data/colabfold_envdb_2023.pvault"),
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

fn build_reference_join_policy(
    opts: &ReferenceJoinCliOpts,
    preset: Option<ProvenancePreset>,
) -> ReferenceJoinPolicy<'_> {
    if opts.no_reference_join {
        ReferenceJoinPolicy::Disabled
    } else {
        ReferenceJoinPolicy::Enabled {
            explicit_speclist: opts.speclist.as_deref(),
            explicit_uniprot_dat: opts.uniprot_dat.as_deref(),
            preset,
        }
    }
}

fn load_validated_reference_table(
    paths: &ValidatedReferencePaths,
) -> anyhow::Result<Vec<pvault_core::types::OwnedInputArtifact>> {
    if paths.speclist.is_some() || paths.uniprot_dat.is_some() {
        let ref_table = UniProtReferenceTable::load_from_paths(
            paths.speclist.as_deref(),
            paths.uniprot_dat.as_deref(),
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
        set_global_uniprot_reference(None);
        Ok(Vec::new())
    }
}

fn refresh_sibling_tax_pvtax(output_path: &Path) {
    let output_dir = output_parent_dir(output_path);
    let tax_path = output_dir.join("tax.pvtax");
    if !tax_path.is_file() {
        return;
    }
    let _ = pvault_storage::taxonomy::TaxPvtaxBuilder::refresh_vault_superkingdom_tables(
        &tax_path,
        &[],
    );
}

pub(crate) fn cmd_ingest(
    args: &IngestArgs,
    explicit_p3d: Option<&std::path::Path>,
    compute_threads: usize,
) -> anyhow::Result<()> {
    pvault_storage::spool::set_evict_consumed_source_files(args.evict_source);
    let (input_paths, output_path) = resolve_ingest_paths(args)?;
    let preset_opt = args
        .provenance
        .source_preset
        .as_deref()
        .and_then(ProvenancePreset::parse_cli);
    let preflight = run_seq_ingest_preflight(&SeqIngestPreflightCtx {
        raw_inputs: &input_paths,
        format: args.format.into(),
        clusters_tsv: args.clusters_tsv.as_deref(),
        ffindex: args.ffindex.as_deref(),
        output_path: &output_path,
        explicit_p3d,
        preset: preset_opt,
        reference_policy: build_reference_join_policy(&args.reference, preset_opt),
        headroom_policy: if args.evict_source {
            DiskHeadroomPolicy::EvictSource
        } else {
            DiskHeadroomPolicy::RetainSource
        },
    })?;
    let fallback_name = output_path
        .file_name()
        .or_else(|| input_paths.first().and_then(|p| p.file_name()))
        .and_then(|s| s.to_str())
        .unwrap_or("vault.pvault");
    let mut prov = build_provenance_from_cli(&args.provenance, fallback_name)?;
    let spool_dir = output_parent_dir(&output_path);
    prov.reference_artifacts = load_validated_reference_table(&preflight.reference_paths)?;

    let t0 = Instant::now();
    let mut writer = VaultWriter::new(TopologyMode::Monolithic)
        .with_header_codec(args.header_codec.into())
        .with_spool_dir(spool_dir);
    let (count, lineage) =
        ingest_from_source_into_writer_with_lineage(&preflight.source, &mut writer)?;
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

pub(crate) fn cmd_refresh_pdom(args: &RefreshPdomArgs) -> anyhow::Result<()> {
    let vault_path = args.vault_path()?;
    let t0 = Instant::now();
    let ref_paths = validate_reference_join_policy(
        build_reference_join_policy(&args.reference, None),
        output_parent_dir(vault_path),
    )?;
    let loaded_ref = if ref_paths.speclist.is_some() || ref_paths.uniprot_dat.is_some() {
        Some(UniProtReferenceTable::load_from_paths(
            ref_paths.speclist.as_deref(),
            ref_paths.uniprot_dat.as_deref(),
        )?)
    } else {
        None
    };
    let stats = pvault_storage::pdom::upgrade_pdom_sidecar_atomic(
        vault_path,
        loaded_ref.as_ref(),
        args.output.as_deref(),
    )?;
    let elapsed = t0.elapsed();
    let peak_rss = read_proc_status_mib("VmHWM:");
    if args.json {
        let val = serde_json::json!({
            "vault_path": vault_path,
            "output_path": stats.output_path,
            "num_seqs": stats.num_seqs,
            "num_proteins": stats.num_proteins,
            "num_loci": stats.num_loci,
            "bytes_written": stats.bytes_written,
            "elapsed_secs": elapsed.as_secs_f64(),
            "peak_rss_mib": peak_rss,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
    } else {
        println!(
            "Upgraded companion .pdom sidecar (PVDOM21) for {} -> {} ({:.2} MiB)\n  Sequences: {} | Canonical Proteins: {} | Domain Loci: {}\n  Total Time: {:.2?} (Peak RSS: {:.1} MiB)",
            vault_path.display(),
            stats.output_path.display(),
            (stats.bytes_written as f64) / (1024.0 * 1024.0),
            stats.num_seqs,
            stats.num_proteins,
            stats.num_loci,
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
        let _ = service.rebuild_and_save_p3d_join_sidecar();
    }
}

fn discover_sibling_pvaults_for_p3d(p3d_output_path: &std::path::Path) -> Vec<PathBuf> {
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
        return Vec::new();
    };
    let mut vaults = Vec::new();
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
            vaults.push(p);
        }
    }
    vaults.sort();
    vaults
}

fn refresh_sibling_p3d_join_sidecars(p3d_output_path: &std::path::Path) {
    for p in discover_sibling_pvaults_for_p3d(p3d_output_path) {
        prewarm_companion_p3d_join_for_vault(&p, Some(p3d_output_path));
    }
}

fn cmd_refresh_p3djoin_only(args: &Merge3dArgs, compute_threads: usize) -> anyhow::Result<()> {
    let t0 = Instant::now();
    let p3d_reader = Arc::new(StructureVaultReader::open_path(&args.output).map_err(|e| {
        anyhow::anyhow!(
            "Failed to open target .p3d vault '{}' for --refresh-p3djoin: {e}",
            args.output.display()
        )
    })?);
    let target_vaults = if args.vault.is_empty() {
        discover_sibling_pvaults_for_p3d(&args.output)
    } else {
        args.vault.clone()
    };

    let mut refreshed = Vec::with_capacity(target_vaults.len());
    let mut skipped = Vec::new();
    for pv_path in &target_vaults {
        let name = pv_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if name.ends_with(".p3d.p1d") {
            skipped.push(pv_path.display().to_string());
            continue;
        }
        let storage = LocalMmapStorage::open(pv_path)?;
        let reader = Arc::new(pvault_storage::reader::VaultReader::open(storage)?);
        let svc = VaultService::new(reader).with_structure_vault(Arc::clone(&p3d_reader));
        if let Some(stats) = svc.rebuild_and_save_p3d_join_sidecar()? {
            refreshed.push(stats);
        } else {
            skipped.push(pv_path.display().to_string());
        }
    }

    let elapsed = t0.elapsed();
    let peak_rss = read_proc_status_mib("VmHWM:");
    if args.json {
        let val = serde_json::json!({
            "output_path": args.output,
            "compute_threads": compute_threads,
            "refreshed_count": refreshed.len(),
            "skipped_count": skipped.len(),
            "sidecars": refreshed,
            "skipped_vaults": skipped,
            "elapsed_secs": elapsed.as_secs_f64(),
            "peak_rss_mib": peak_rss,
        });
        println!("{}", serde_json::to_string_pretty(&val)?);
    } else {
        println!(
            "Refreshed {} .p3djoin v{} sidecar(s) against {} (skipped={}) [threads={compute_threads}, {:.2?}, Peak RSS: {:.1} MiB]",
            refreshed.len(),
            pvault_query::service::P3D_JOIN_VERSION,
            args.output.display(),
            skipped.len(),
            elapsed,
            peak_rss,
        );
        for s in &refreshed {
            println!(
                "  -> {} (matched_seqs={}/{}, entries={}, clusters_with_3d={}, {:.2} MiB)",
                s.sidecar_path,
                s.matched_seqs,
                s.pvault_num_seqs,
                s.entries_count,
                s.clusters_with_3d,
                (s.bytes_written as f64) / (1024.0 * 1024.0),
            );
        }
    }
    Ok(())
}

pub(crate) fn cmd_ingest_3d(args: &Ingest3dArgs, compute_threads: usize) -> anyhow::Result<()> {
    let preset_opt = args
        .provenance
        .source_preset
        .as_deref()
        .and_then(ProvenancePreset::parse_cli);
    let ref_paths = run_structure_ingest_preflight(&StructureIngestPreflightCtx {
        raw_inputs: &args.input,
        output_path: &args.output,
        sifts_uniprot: args.sifts.as_deref(),
        sifts_taxonomy: args.sifts_taxonomy.as_deref(),
        preset: preset_opt,
        reference_policy: build_reference_join_policy(&args.reference, None),
    })?;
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
    let _ = load_validated_reference_table(&ref_paths)?;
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
    if args.refresh_p3djoin {
        return cmd_refresh_p3djoin_only(args, compute_threads);
    }
    let ref_paths = run_merge_3d_preflight(&Merge3dPreflightCtx {
        input_vaults: &args.input,
        output_path: &args.output,
        sifts_uniprot: args.sifts.as_deref(),
        sifts_taxonomy: args.sifts_taxonomy.as_deref(),
        reference_policy: build_reference_join_policy(&args.reference, None),
    })?;
    let _ = load_validated_reference_table(&ref_paths)?;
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
        "Vault: {}\n  EntityKind:   {}\n  TopologyMode: {}\n  Clusters:     {}\n  Sequences:    {}\n  Residues:     {}\n  Superblock-LCP Fences: superblocks={}, buckets={}",
        args.vault.display(),
        overview.entity_kind.as_str(),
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
    let (resolved_cid, report, val) = build_cli_audit_report_and_json(args, explicit_p3d)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&val)?);
        return Ok(());
    }
    print_audit_construct_text(args, resolved_cid, &report);
    Ok(())
}

fn build_cli_audit_report_and_json(
    args: &crate::AuditArgs,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<(
    Option<u32>,
    pvault_query::service::ConstructAuditReportDto,
    serde_json::Value,
)> {
    use pvault_query::reader::{
        MAX_DMS_WINDOW_COLS, parse_batch_fasta_constructs, parse_dms_window_spec,
    };

    anyhow::ensure!(
        (2..=64).contains(&args.max_active_cols),
        "--max-active-cols must be in 2..=64 (got {})",
        args.max_active_cols
    );

    let service = open_vault_service(&args.vault, explicit_p3d)?;
    let vault_label = args.vault.display().to_string();
    let raw_fasta_or_seq = resolve_cli_audit_fasta_or_seq(args)?;
    let batch_seqs = match args.batch_fasta.as_deref() {
        Some(fasta_path) => {
            let raw_fasta = std::fs::read_to_string(fasta_path)?;
            Some(parse_batch_fasta_constructs(&raw_fasta)?)
        }
        None => None,
    };
    let dms_span = match args.dms_window.as_deref() {
        Some(win_spec) => Some(parse_dms_window_spec(win_spec)?),
        None => None,
    };
    let explicit_cid = resolve_cli_audit_explicit_cluster(args, &service)?;
    let effective_fasta = raw_fasta_or_seq.as_deref().unwrap_or("");
    anyhow::ensure!(
        explicit_cid.is_some() || !effective_fasta.trim().is_empty() || batch_seqs.is_some(),
        "Provide --cluster-id, --family, --construct-seq, --fasta, or --batch-fasta"
    );

    let inline_top_k = args.top_k.clamp(1, 64);
    let dms_top_k = (args.output.is_some() && dms_span.is_some())
        .then_some(usize::from(MAX_DMS_WINDOW_COLS) * 19);

    let audit_report = service.audit_construct(&pvault_query::service::ConstructAuditQuery {
        fasta_or_seq: effective_fasta,
        vault_name: Some(vault_label.as_str()),
        cluster_selector: explicit_cid.map(ClusterSelector::ById),
        candidate_seqs: None,
        intent: args.intent.into(),
        pairing_strategy: args.pairing.into(),
        pass_mode: pvault_core::search::HomologSearchPassMode::TwoPassAdaptive,
        max_active_cols: args.max_active_cols,
        top_k: inline_top_k,
        dms_top_k,
        include_epistasis: true,
        include_rescue: args.include_rescue,
        batch_construct_seqs: batch_seqs.as_deref(),
        dms_span,
    })?;

    let resolved_cid = infer_cli_audit_cluster_id(explicit_cid, &audit_report);
    let mut val = serde_json::to_value(&audit_report)?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert("vault".to_owned(), serde_json::Value::String(vault_label));
        if let Some(cid_u32) = resolved_cid {
            obj.insert("cluster_id".to_owned(), serde_json::json!(cid_u32));
        }
    }
    if let Some(ref out_path) = args.output {
        let json_bytes = serde_json::to_vec_pretty(&val)?;
        std::fs::write(out_path, &json_bytes)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert(
                "exported_path".to_owned(),
                serde_json::Value::String(out_path.display().to_string()),
            );
            obj.insert(
                "exported_bytes".to_owned(),
                serde_json::json!(json_bytes.len()),
            );
        }
    }
    Ok((resolved_cid, audit_report, val))
}

fn resolve_cli_audit_explicit_cluster<S: pvault_storage::backend::VaultStorage>(
    args: &crate::AuditArgs,
    service: &VaultService<S>,
) -> anyhow::Result<Option<ClusterId>> {
    match (args.cluster_id, args.family.as_deref()) {
        (Some(raw), None) => {
            let cid =
                ClusterId::new(raw).ok_or_else(|| anyhow::anyhow!("Invalid cluster_id {raw}"))?;
            Ok(Some(
                service
                    .reader()
                    .resolve_cluster(ClusterSelector::ById(cid))?,
            ))
        }
        (None, Some(fam)) => Ok(Some(
            service
                .reader()
                .resolve_cluster(ClusterSelector::ByFamily(fam))?,
        )),
        (None, None) => Ok(None),
        (Some(_), Some(_)) => anyhow::bail!("Specify either --cluster-id or --family, not both"),
    }
}

fn infer_cli_audit_cluster_id(
    explicit_cid: Option<ClusterId>,
    audit_report: &pvault_query::service::ConstructAuditReportDto,
) -> Option<u32> {
    if let Some(cid) = explicit_cid {
        return Some(cid.get());
    }
    if audit_report.chains.len() == 1 {
        return audit_report.chains[0].cluster_id.or_else(|| {
            audit_report.chains[0]
                .epistasis
                .as_ref()
                .map(|e| e.cluster_id.get())
        });
    }
    None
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
    let dms_span = match dms_window {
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
        dms_span,
        dms_top_k,
    })?;
    if let (Some(obj), Some(suite_obj)) = (
        val.as_object_mut(),
        serde_json::to_value(&suite)?.as_object(),
    ) {
        obj.extend(suite_obj.clone());
        if let Some(ref res) = base_res {
            let poly = pvault_core::types::PolypeptideSlice::full_length(res);
            let biophys = pvault_core::biophysics::BiophysicsSummaryDto::from_polypeptide(poly);
            let sp_cleavage_pos = pvault_core::biophysics::signal_peptide_cleavage_pos(poly);
            let soluble_core_crop = pvault_core::biophysics::compute_soluble_core_crop(poly);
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

fn print_audit_construct_text(
    args: &crate::AuditArgs,
    resolved_cid: Option<u32>,
    report: &pvault_query::service::ConstructAuditReportDto,
) {
    print!(
        "{}",
        format_audit_construct_text(args, resolved_cid, report)
    );
}

fn mutational_effect_label(class: pvault_core::epistasis::MutationalEffectClass) -> &'static str {
    use pvault_core::epistasis::MutationalEffectClass;
    match class {
        MutationalEffectClass::Destabilizing => "destabilizing",
        MutationalEffectClass::NearlyNeutral => "nearly_neutral",
        MutationalEffectClass::Beneficial => "beneficial",
    }
}

fn map_outcome_label(outcome: pvault_query::service::MapExcisionOutcome) -> &'static str {
    use pvault_query::service::MapExcisionOutcome;
    match outcome {
        MapExcisionOutcome::Cleaved => "cleaved",
        MapExcisionOutcome::Partial => "partial",
        MapExcisionOutcome::Retained => "retained",
        MapExcisionOutcome::NotMetInitiated => "not_met_initiated",
    }
}

fn format_audit_construct_text(
    args: &crate::AuditArgs,
    resolved_cid: Option<u32>,
    report: &pvault_query::service::ConstructAuditReportDto,
) -> String {
    use pvault_query::service::ConstructDiagnosticState;
    use std::fmt::Write as _;

    let mut out = String::with_capacity(1536);
    let status = report.status.as_str().to_ascii_uppercase();
    let n_chains = report.chains.len();
    let scope_label = match resolved_cid {
        Some(cid) => format!("Cluster {cid} in {}", args.vault.display()),
        None if n_chains > 1 => format!("{n_chains}-Chain Complex in {}", args.vault.display()),
        None => format!("De Novo in {}", args.vault.display()),
    };
    let _ = writeln!(
        out,
        "Pre-Flight Construct Audit ({scope_label}): {status} [errors={}, warnings={}, info={}, passed={}, skipped={}]",
        report.error_count,
        report.warning_count,
        report.info_count,
        report.pass_count,
        report.skipped_count
    );
    if !report.diagnostics.is_empty() {
        let _ = writeln!(
            out,
            "  Pre-Flight Diagnostics ({}):",
            report.diagnostics.len()
        );
        for d in &report.diagnostics {
            let sev = d.severity.as_str().to_ascii_uppercase();
            let cat = d.category.as_str();
            let chain_prefix = if n_chains > 1
                && let Some(cid) = d.chain_id
            {
                let c_hdr = d.chain_header.as_deref().unwrap_or("-");
                format!("[Chain #{cid}: {c_hdr}] ")
            } else {
                String::new()
            };
            let state_tag = match d.construct_state {
                Some(ConstructDiagnosticState::RawOnly) => "[raw_only] ",
                Some(ConstructDiagnosticState::CroppedOnly) => "[cropped_only] ",
                Some(ConstructDiagnosticState::Both) | None => "",
            };
            let _ = writeln!(
                out,
                "    [{sev:<7}] ({cat:<9}) {chain_prefix}{state_tag}{}: {}",
                d.code, d.message
            );
            if let Some(ref rem) = d.remediation {
                let _ = writeln!(out, "              Remediation: {rem}");
            }
        }
    }
    if !report.shared_pdb_assemblies.is_empty() {
        let _ = writeln!(
            out,
            "  Shared PDB Assemblies ({}):",
            report.shared_pdb_assemblies.len()
        );
        for asm in &report.shared_pdb_assemblies {
            let mappings_str = asm
                .subunit_mappings
                .iter()
                .map(|m| {
                    format!(
                        "Chain #{}->{}_{} (id={}%, cov={}%, TM={:.2})",
                        m.query_chain_id,
                        asm.pdb_id,
                        m.pdb_chain,
                        m.pct_id_1d,
                        m.cov_query,
                        m.tm_score
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(
                out,
                "    - {} [max_id={}%, max_cov={}%, max_TM={:.2}]: {mappings_str}",
                asm.pdb_id, asm.max_pct_id_1d, asm.max_cov_query, asm.max_tm_score
            );
        }
    }
    for ch in &report.chains {
        append_audit_chain_text(&mut out, ch, n_chains > 1);
    }
    append_batch_and_dms_audit_text(&mut out, args.top_k.max(1), report);
    out
}

fn append_batch_and_dms_audit_text(
    out: &mut String,
    top_k: usize,
    report: &pvault_query::service::ConstructAuditReportDto,
) {
    use std::fmt::Write as _;

    if let Some(ref lb) = report.batch_leaderboard {
        let _ = writeln!(
            out,
            "  Batch Construct Leaderboard ({} candidates):",
            lb.len()
        );
        for row in lb.iter().take(top_k) {
            let _ = writeln!(
                out,
                "    #{:<3} {:<24} score={:+.3} (indep={:+.3}, epistatic={:+.3}, muts={}, ultra_viol={}, top_defect={})",
                row.rank,
                row.construct_label,
                row.composite_score,
                row.delta_log_odds,
                row.epistatic_penalty,
                row.mutated_sites,
                row.ultraconserved_violations,
                row.top_defect,
            );
        }
    }
    if let Some(ref dms) = report.dms_window {
        append_dms_window_text(out, top_k, dms);
    }
}

fn append_audit_chain_text(
    out: &mut String,
    ch: &pvault_query::service::ChainViabilityDto,
    multi_chain: bool,
) {
    use std::fmt::Write as _;

    if multi_chain {
        let _ = writeln!(
            out,
            "  Chain #{} '{}' (len={}, cluster_id={:?}):",
            ch.chain_id, ch.header, ch.seq_len, ch.cluster_id,
        );
    }
    append_chain_buffer_audit_text(out, "Buffer & Isoelectric", &ch.buffer_audit);
    if let Some(ref cropped_buf) = ch.cropped_buffer_audit {
        append_chain_buffer_audit_text(out, "Cropped Core Buffer", cropped_buf);
    }
    if !ch.soluble_core_crop.removed_functional_motifs.is_empty() {
        let motifs_str = ch
            .soluble_core_crop
            .removed_functional_motifs
            .iter()
            .map(|m| {
                format!(
                    "{} ({}..={})",
                    m.motif_id,
                    m.span.start_1based(),
                    m.span.end_1based()
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "  Excised Terminal Motifs: {motifs_str}");
    }
    if !ch.recommended_variants.is_empty() {
        let _ = writeln!(
            out,
            "  Synthesized Construct Variants ({}):",
            ch.recommended_variants.len()
        );
        for v in &ch.recommended_variants {
            let _ = writeln!(
                out,
                "    - {} ({}) [muts={}, dSAP={:+.2}, pI={:.2}, GRAVY={:+.2}]",
                v.variant_id,
                v.label,
                v.mutation_count,
                v.predicted_delta_sap_8a,
                v.isoelectric_point,
                v.gravy,
            );
        }
    }
    if let Some(ref fit) = ch.construct_fitness {
        let effect = mutational_effect_label(fit.effect_class);
        let _ = writeln!(
            out,
            "  Single Construct Fitness: ΔE_total = {:+.2} (ΔE_indep = {:+.2}, ΔE_epistatic = {:+.2}, muts = {}, effect = {effect})",
            fit.delta_e_total, fit.delta_e_indep, fit.delta_e_epistatic, fit.mutated_positions,
        );
    }
    if let Some(ref ep) = ch.epistasis {
        let _ = writeln!(
            out,
            "  Cluster Epistasis: cluster_id={} evaluated_seqs={} active_cols={} top_couplings={}",
            ep.cluster_id.get(),
            ep.evaluated_seqs,
            ep.active_columns,
            ep.top_couplings.len(),
        );
    }
    append_cleavage_profile_text(out, &ch.cleavage_profile);
    let _ = writeln!(
        out,
        "  Construct Topology: has_signal_peptide={} cleavage_pos={:?} tm_helices={} coiled_coils={} longest_idr={}",
        ch.has_signal_peptide,
        ch.signal_peptide_cleavage_pos
            .map(pvault_core::types::Pos1::get),
        ch.tm_helices,
        ch.coiled_coils,
        ch.longest_idr,
    );
    if let Some(ref rescue) = ch.construct_rescue {
        append_construct_rescue_text(out, rescue);
    }
}

fn append_chain_buffer_audit_text(
    out: &mut String,
    label: &str,
    buf: &pvault_query::service::IsoelectricBufferAuditDto,
) {
    use std::fmt::Write as _;

    let acidic_esc = match (buf.recommended_acidic_buffer, buf.recommended_acidic_charge) {
        (Some(name), Some(z)) => format!("{name} (Z={z:+.2})"),
        _ => "abstained".to_owned(),
    };
    let basic_esc = match (buf.recommended_basic_buffer, buf.recommended_basic_charge) {
        (Some(name), Some(z)) => format!("{name} (Z={z:+.2})"),
        _ => "abstained".to_owned(),
    };
    let _ = writeln!(
        out,
        "  {label}: pI={:.2} Z(pH 7.4)={:+.2} Z(MES pH 6.0)={:+.2} Z(EPPS pH 8.5)={:+.2} crash_ph74={} [acidic={acidic_esc}, basic={basic_esc}]",
        buf.active_pi,
        buf.net_charge_ph74,
        buf.charge_mes_ph60,
        buf.charge_epps_ph85,
        buf.in_precipitation_zone,
    );
}

fn append_cleavage_profile_text(
    out: &mut String,
    cp: &pvault_query::service::CleavageMatureProfileDto,
) {
    use std::fmt::Write as _;

    if cp.detected_tags.is_empty() && cp.protease_site.is_none() {
        return;
    }
    let tag_str = if cp.detected_tags.is_empty() {
        "none".to_owned()
    } else {
        cp.detected_tags.join(" + ")
    };
    let (m_s, m_e) = cp
        .mature_span
        .map_or((0, 0), |s| (s.start_1based(), s.end_1based()));
    let (c_s, c_e) = cp
        .target_core_span
        .map_or((0, 0), |s| (s.start_1based(), s.end_1based()));
    if let Some(ref ps) = cp.protease_site {
        let _ = writeln!(
            out,
            "  Cleavage & Tags: tags=[{tag_str}] protease={ps} mature={m_s}..={m_e} target_core={c_s}..={c_e}"
        );
    } else {
        let _ = writeln!(
            out,
            "  Cleavage & Tags: tags=[{tag_str}] (retained, uncleaved; mature=1..={m_e}, target_core={c_s}..={c_e})"
        );
    }
}

fn append_dms_window_text(
    out: &mut String,
    top_k: usize,
    dms: &pvault_query::reader::WindowedDmsReport,
) {
    use std::fmt::Write as _;

    let frame = dms.coordinate_frame().as_str();
    let (span_start, span_end) = match dms.target {
        pvault_core::epistasis::DmsWindowTarget::Construct { span } => {
            (span.start_1based(), span.end_1based())
        }
        pvault_core::epistasis::DmsWindowTarget::Centroid { span } => {
            (span.start_1based(), span.end_1based())
        }
    };
    let cols_suffix = match dms.centroid_span {
        Some(cs) if frame == "construct" => {
            format!(", cols={}..={}", cs.start_1based(), cs.end_1based())
        }
        _ => String::new(),
    };
    let _ = writeln!(
        out,
        "  Windowed In-Silico DMS [{span_start}..={span_end}] (frame={frame}{cols_suffix}): mutable_cols={}, locked_cols={} (mask={})",
        dms.mutable_columns_count, dms.locked_columns_count, dms.locked_columns_hex,
    );
    if !dms.top_single_mutants.is_empty() {
        let _ = writeln!(
            out,
            "    Top Single Mutants ({}):",
            dms.top_single_mutants.len()
        );
        for m in dms.top_single_mutants.iter().take(top_k) {
            let _ = writeln!(
                out,
                "      #{:<2} {:<8} score={:+.3} (indep={:+.3}, epistatic={:+.3}, locked={})",
                m.rank,
                m.mutation_code,
                m.composite_score,
                m.delta_log_odds,
                m.epistatic_penalty,
                m.ultraconserved,
            );
        }
    }
    if !dms.top_double_mutants.is_empty() {
        let _ = writeln!(
            out,
            "    Top Synergistic Double Mutants ({}):",
            dms.top_double_mutants.len()
        );
        for m in dms.top_double_mutants.iter().take(top_k) {
            let _ = writeln!(
                out,
                "      #{:<2} {:<16} score={:+.3} (indep={:+.3}, synergy={:+.3}, mi_apc={:.3})",
                m.rank,
                m.mutation_code,
                m.composite_score,
                m.delta_log_odds,
                m.epistatic_synergy,
                m.mutual_info_apc_bits,
            );
        }
    }
}

fn append_construct_rescue_text(
    out: &mut String,
    rescue: &pvault_query::service::ConstructRescueReportDto,
) {
    use std::fmt::Write as _;

    let nd = &rescue.n_degron_audit;
    let _ = writeln!(
        out,
        "  Wet-Lab Construct Rescue (E16/E18/E19): N-term={}{}, MAP={} ({}%), recommendation={}",
        nd.first_residue,
        nd.penultimate_residue,
        map_outcome_label(nd.map_outcome),
        nd.map_excision_probability_pct,
        nd.recommendation,
    );
    if !rescue.pross_rescue_mutations.is_empty() {
        let _ = writeln!(
            out,
            "    PROSS Surface Rescue Mutations ({}):",
            rescue.pross_rescue_mutations.len()
        );
        for m in &rescue.pross_rescue_mutations {
            let _ = writeln!(
                out,
                "      {}{}{} (SAP={:.2}, dSAP={:+.2}, freq={}%, log2_odds={:+.2})",
                m.wt_aa,
                m.position_1based,
                m.target_aa,
                m.wt_sap_8a,
                m.predicted_delta_sap_8a,
                m.homolog_freq_pct,
                m.pssm_log2_odds,
            );
        }
    }
    if !rescue.serp_patches.is_empty() {
        let _ = writeln!(
            out,
            "    SERP Crystallization Patches ({}):",
            rescue.serp_patches.len()
        );
        for p in &rescue.serp_patches {
            let subs = if p.suggested_substitutions.is_empty() {
                "-".to_owned()
            } else {
                p.suggested_substitutions.join("+")
            };
            let _ = writeln!(
                out,
                "      {} [motif={} {}..={}, H={:.2} bits, mean_SAP={:.2}, trevino_guarded={}]",
                subs,
                p.motif,
                p.span.start_1based(),
                p.span.end_1based(),
                p.mean_shannon_entropy_bits,
                p.mean_sap_8a,
                p.trevino_solubility_guarded,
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

    fn write_test_cli_vault() -> (tempfile::TempDir, PathBuf) {
        use pvault_test_utils::parse_stockholm_stream;
        use std::io::Cursor;

        let sto = "\
# STOCKHOLM 1.0
#=GF ID TestFam
#=GF AC PF99999.1
seq1/1-24 MKVLWALLVTFLAGACDEFGHIKL
seq2/1-24 MKVLWALLVTFLAGACDEFGHIKM
seq3/1-24 MKVLWALLVTFLAGACDEFGHIKN
seq4/1-24 MKVLWALLVTFLBGACDEFGHIKQ
//
";
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("ingest stockholm");
        let tmp = tempfile::tempdir().expect("tempdir");
        let vault_path = tmp.path().join("cli_audit.pvault");
        writer.finish(&vault_path).expect("finish vault");
        (tmp, vault_path)
    }

    fn default_audit_args(vault: PathBuf) -> crate::AuditArgs {
        crate::AuditArgs {
            vault,
            cluster_id: None,
            family: None,
            construct_seq: None,
            fasta: None,
            intent: crate::CliCompartmentIntent::Cytosolic,
            pairing: crate::CliPairingStrategy::Greedy,
            batch_fasta: None,
            dms_window: None,
            max_active_cols: 48,
            top_k: 8,
            include_rescue: true,
            output: None,
            json: true,
        }
    }

    #[test]
    fn cmd_audit_flattens_canonical_dto_and_supports_de_novo_and_multimer() {
        let (_tmp, vault_path) = write_test_cli_vault();

        // 1. Homologous single-chain construct flattens ConstructAuditReportDto with zero "audit" wrapper
        let mut homolog_args = default_audit_args(vault_path.clone());
        homolog_args.construct_seq = Some("MKVLWALLVTFLAGACDEFGHIKL".to_owned());
        let (cid, _rep, val) =
            build_cli_audit_report_and_json(&homolog_args, None).expect("homolog audit");
        assert_eq!(cid, Some(0));
        assert_eq!(val["cluster_id"].as_u64(), Some(0));
        assert!(
            val.get("audit").is_none(),
            "legacy nested 'audit' wrapper must be absent"
        );
        assert!(
            val.get("construct_topology").is_none(),
            "legacy top-level 'construct_topology' shim must be absent"
        );
        assert_eq!(val["chains"].as_array().map(Vec::len), Some(1));
        assert_eq!(val["chains"][0]["chain_id"].as_u64(), Some(1));
        assert!(val["chains"][0].get("chain_index").is_none());
        assert_eq!(val["chains"][0]["cluster_id"].as_u64(), Some(0));

        // 2. De novo (<15% identity) construct succeeds without --cluster-id
        let mut denovo_args = default_audit_args(vault_path.clone());
        denovo_args.construct_seq = Some("WWWWYYYYWWWWYYYYWWWWYYYY".to_owned());
        let (denovo_cid, _denovo_rep, denovo_val) =
            build_cli_audit_report_and_json(&denovo_args, None).expect("de novo audit");
        assert_eq!(denovo_cid, None);
        assert!(denovo_val.get("cluster_id").is_none());
        assert_eq!(denovo_val["chains"].as_array().map(Vec::len), Some(1));

        // 3. Multi-chain FASTA succeeds without --cluster-id
        let mut multi_args = default_audit_args(vault_path);
        multi_args.fasta =
            Some(">subA\nMKVLWALLVTFLAGACDEFGHIKL\n>subB\nWWWWYYYYWWWWYYYYWWWWYYYY".to_owned());
        let (multi_cid, _multi_rep, multi_val) =
            build_cli_audit_report_and_json(&multi_args, None).expect("multimer audit");
        assert_eq!(multi_cid, None);
        assert_eq!(multi_val["chains"].as_array().map(Vec::len), Some(2));
        assert_eq!(multi_val["chains"][0]["chain_id"].as_u64(), Some(1));
        assert_eq!(multi_val["chains"][1]["chain_id"].as_u64(), Some(2));
        assert_eq!(multi_val["chains"][0]["cluster_id"].as_u64(), Some(0));
        assert!(multi_val["chains"][1]["cluster_id"].is_null());
    }

    #[test]
    fn cmd_audit_propagates_max_active_cols_and_validates_bounds() {
        let (_tmp, vault_path) = write_test_cli_vault();
        let mut args = default_audit_args(vault_path);
        args.cluster_id = Some(0);
        args.max_active_cols = 3;
        let (_cid, _rep, val) =
            build_cli_audit_report_and_json(&args, None).expect("cluster audit");
        assert!(
            val.get("epistasis").is_none(),
            "root epistasis must be removed in favor of chains[i].epistasis"
        );
        let active_cols = val["chains"][0]["epistasis"]["active_columns"]
            .as_u64()
            .expect("chains[0].epistasis.active_columns");
        assert!(
            active_cols <= 3,
            "expected active_columns <= 3, got {active_cols}"
        );

        args.max_active_cols = 1;
        let err =
            build_cli_audit_report_and_json(&args, None).expect_err("max_active_cols=1 must fail");
        assert!(err.to_string().contains("--max-active-cols"));
    }

    #[test]
    fn cmd_audit_formats_info_count_multimer_chain_attribution_and_clean_fitness() {
        let (_tmp, vault_path) = write_test_cli_vault();
        let mut multi_args = default_audit_args(vault_path);
        multi_args.include_rescue = false;
        multi_args.fasta = Some(
            ">subA [COFACTOR=Zn(2+)]\nMKVLWALLVTFLAGACDEFGHIKW\n>subB\nMADEELLKKADEELLKKADEELLK"
                .to_owned(),
        );
        let (multi_cid, multi_rep, multi_val) =
            build_cli_audit_report_and_json(&multi_args, None).expect("multimer audit");
        assert!(multi_val["info_count"].as_u64().unwrap_or(0) >= 1);
        let rendered = format_audit_construct_text(&multi_args, multi_cid, &multi_rep);
        assert!(
            rendered.contains("info="),
            "CLI banner must include info=<N>: {rendered}"
        );
        assert!(
            rendered.contains("[Chain #1: subA]"),
            "Multimer CLI diagnostics must attribute 1-based subunit header: {rendered}"
        );
        assert!(
            rendered.contains("Chain #1 'subA'") && rendered.contains("Chain #2 'subB'"),
            "Multimer CLI sections must use 1-based Chain #1 / Chain #2 headings: {rendered}"
        );
        assert!(
            rendered.contains("ΔE_total =")
                && rendered.contains("muts = 1")
                && !rendered
                    .contains("ΔE_total = +0.00 (ΔE_indep = +0.00, ΔE_epistatic = +0.00, muts = 0"),
            "CLI fitness line must format typed non-zero ΔE and muts=1 instead of zeroed keys: {rendered}"
        );
        assert!(
            rendered.contains("Z(EPPS pH 8.5)="),
            "CLI buffer line must render non-chelating EPPS pH 8.5 charge: {rendered}"
        );
    }

    #[test]
    fn cmd_merge_3d_refresh_p3djoin_rebuilds_v6_and_skips_colabfold_envdb() {
        use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
        use pvault_3d::state3di::extract_3di_sequence;
        use pvault_core::types::{CanonicalSpan0, TaxId};
        use pvault_query::service::{P3D_JOIN_VERSION, p3djoin_companion_path};
        use pvault_storage::p3d::{P3dChainInput, StructureVaultWriter};
        use pvault_test_utils::parse_stockholm_stream;
        use std::io::Cursor;

        let tmp = tempfile::tempdir().expect("tempdir");
        let sprot_path = tmp.path().join("sprot.pvault");
        let env_path = tmp.path().join("colabfold_envdb_2023.pvault");
        let p3d_path = tmp.path().join("structures.p3d");

        let sto = "# STOCKHOLM 1.0\n#=GF ID SprotFam\n#=GF AC PF10001.1\nsp|P12345|TEST_HUMAN ACDEFGHIKLMNPQRSTVWY\n//\n";
        let mut sw = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| sw.add_cluster(c)).expect("parse");
        sw.finish(&sprot_path).expect("finish sprot");

        let mut ew = VaultWriter::new(TopologyMode::Monolithic).with_provenance(
            DatasetProvenance::from_preset(ProvenancePreset::ColabFoldEnvDb, "2023"),
        );
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| ew.add_cluster(c)).expect("parse");
        ew.finish(&env_path).expect("finish envdb");

        let res: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); res.len()];
        let atoms = synthesize_ideal_backbone(&res, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let state0_frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None).expect("frame");
        let mut pw = StructureVaultWriter::new().with_spool_dir(tmp.path());
        pw.add_chain(P3dChainInput {
            accession: "P12345".to_owned(),
            secondary_accession: Some("TEST_HUMAN".to_owned()),
            description: "Test chain".to_owned(),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, 20).expect("span"),
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 92,
            col1_worst_quality_q: 88,
            residues: res,
            states_3di,
            state0_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add chain");
        pw.finish(&p3d_path).expect("finish p3d");

        let args = Merge3dArgs {
            input: Vec::new(),
            output: p3d_path,
            refresh_p3djoin: true,
            vault: Vec::new(),
            exclude_source: None,
            sifts: None,
            sifts_taxonomy: None,
            reference: ReferenceJoinCliOpts {
                speclist: None,
                uniprot_dat: None,
                no_reference_join: true,
            },
            json: true,
        };
        cmd_merge_3d(&args, 2).expect("refresh-p3djoin");

        let sprot_sidecar = p3djoin_companion_path(&sprot_path);
        assert!(sprot_sidecar.is_file(), "sprot.p3djoin must be created");
        let raw = std::fs::read(&sprot_sidecar).expect("read sidecar");
        assert_eq!(
            u32::from_le_bytes(raw[8..12].try_into().expect("ver")),
            P3D_JOIN_VERSION
        );
        assert!(
            !p3djoin_companion_path(&env_path).exists(),
            "ColabFoldEnvDb vault must be skipped during --refresh-p3djoin"
        );
    }
}
