//! 1D Sequence, NCBI Taxonomy, and `.pdom` Sidecar Ingestion CLI Handlers.

use super::ingest_3d::prewarm_companion_p3d_join_for_vault;
use super::ingest_preflight::{
    ReferenceJoinPolicy, SeqIngestPreflightCtx, ValidatedReferencePaths, output_parent_dir,
    run_seq_ingest_preflight, validate_reference_join_policy,
};
use super::{build_provenance_from_cli, read_proc_status_mib};
use crate::{IngestArgs, IngestTaxonomyArgs, ReferenceJoinCliOpts, RefreshPdomArgs};
use pvault_core::types::{ProvenancePreset, TopologyMode};
use pvault_ingest::a3m_ingest::ingest_from_source_into_writer_with_lineage;
use pvault_storage::metadata::{UniProtReferenceTable, set_global_uniprot_reference};
use pvault_storage::spool::DiskHeadroomPolicy;
use pvault_storage::writer::VaultWriter;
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

pub(super) fn build_reference_join_policy(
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

pub(super) fn load_validated_reference_table(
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

    let entity_kind = if matches!(
        preflight.source,
        pvault_ingest::IngestSource::StockholmFile { .. }
    ) {
        pvault_core::types::VaultEntityKind::DomainSlice
    } else {
        pvault_core::types::VaultEntityKind::FullLengthProtein
    };
    let curated_sp_mode = pvault_storage::writer::CuratedSignalPeptideMode::for_ingest(
        prov.preset,
        entity_kind,
        preflight.reference_paths.uniprot_dat.is_some(),
    );
    let t0 = Instant::now();
    let mut writer = VaultWriter::new(TopologyMode::Monolithic)
        .with_header_codec(args.header_codec.into())
        .with_spool_dir(spool_dir)
        .with_curated_signal_peptide_mode(curated_sp_mode);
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
