//! 3D Structure Vault (`.p3d`) Ingestion, Merge, `.p3djoin` Refresh, PDB Export, and `State3Di-v2` Training Handlers.

use super::ingest::{build_reference_join_policy, load_validated_reference_table};
use super::ingest_preflight::{
    Merge3dPreflightCtx, StructureIngestPreflightCtx, run_merge_3d_preflight,
    run_structure_ingest_preflight,
};
use super::{build_provenance_from_cli, open_vault_service, read_proc_status_mib};
use crate::{ExportPdbArgs, Ingest3dArgs, Merge3dArgs, Train3diArgs};
use pvault_3d_train::{Train3diConfig, run_train_3di_pipeline};
use pvault_core::types::{ProvenancePreset, SeqId};
use pvault_ingest::ingest_3d_paths;
use pvault_ingest::p3d_ingest::{P3dIngestErrorPolicy, P3dIngestOptions, merge_p3d_vaults};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::StructureVaultReader;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

pub(super) fn prewarm_companion_p3d_join_for_vault(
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
                "  -> {} (matched_seqs={}/{}, entries={}, clusters_with_3d={}, cluster_pdb={}/{}, cluster_comp={}, {:.2} MiB)",
                s.sidecar_path,
                s.matched_seqs,
                s.pvault_num_seqs,
                s.entries_count,
                s.clusters_with_3d,
                s.cluster_pdb_clusters,
                s.cluster_pdb_entries,
                s.cluster_compartment_clusters,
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
        recompute_3di: args.recompute_3di,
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

fn print_train_3di_report(
    report: &pvault_3d_train::Train3diReport,
    elapsed: std::time::Duration,
    peak_rss: f64,
) {
    println!(
        "State3Di-v2 Training Complete in {:.2?} (Peak RSS: {:.1} MiB)\n  Zero-Leakage Exclusions:   scope40_pdb4={}, scope40_uniprot={}, by_src={}, by_pdb={}, by_uniprot={}, by_seqhash={}, cath_val_chains={}, slices_by_hash={}\n  Joined CATH Train:         {} superfamilies ({} domains); Pfam: {} families (Clans: {}, Domains: {})\n  Domain Pairs Sampled:      {} (CATH={}, Clans={}, Within={}; Refined 3D: {})\n  Homologous Residue Pairs:  {}\n  Winning Seed Index:        {} (VQ-VAE Loss: {:.4}, MI: {:.4} bits, E[S]: {:.4}, Range: {}..={}, MeanDiag: {:.2})\n  Centroid Occupancy Range:  {:.2}% .. {:.2}%",
        elapsed,
        peak_rss,
        report.zero_leakage.excluded_scope40_pdb_ids,
        report.zero_leakage.excluded_scope40_uniprot_acs,
        report.zero_leakage.excluded_p3d_chains_by_source,
        report.zero_leakage.excluded_p3d_chains_by_pdb,
        report.zero_leakage.excluded_p3d_chains_by_uniprot,
        report.zero_leakage.excluded_p3d_chains_by_seq_hash,
        report.zero_leakage.excluded_cath_val_chains,
        report.zero_leakage.excluded_domain_slices_by_seq_hash,
        report.joined_cath_train_superfamilies,
        report.joined_cath_train_domains,
        report.joined_pfam_families,
        report.joined_pfam_clans,
        report.joined_domains_total,
        report.candidate_domain_pairs,
        report.cath_candidate_pairs,
        report.clan_candidate_pairs,
        report.within_candidate_pairs,
        report.refined_domain_pairs,
        report.homologous_residue_pairs,
        report.winning_seed_index,
        report.winning_vqvae_loss,
        report.mutual_information_bits,
        report.expected_bg_score,
        report.matrix_min_score,
        report.matrix_max_score,
        report.matrix_mean_diag,
        report.min_centroid_occupancy_pct,
        report.max_centroid_occupancy_pct,
    );
    if let Some(ref cv) = report.cath_validation {
        println!(
            "  Held-Out CATH Validation:  Joint Sfam ROC1={:.4}, Pure-3Di Sfam ROC1={:.4} (Domains={}, Queries={}, EVD lambda_joint={:.4}/K={:.4}, lambda_pure={:.4}/K={:.4})",
            cv.joint_superfamily_roc1,
            cv.pure_3di_superfamily_roc1,
            cv.total_domains,
            cv.evaluated_queries,
            cv.lambda_joint,
            cv.k_joint,
            cv.lambda_pure_3di,
            cv.k_pure_3di,
        );
    }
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

pub(crate) fn cmd_train_3di(args: &Train3diArgs) -> anyhow::Result<()> {
    if args.vault.is_empty() && args.cath_list.is_none() {
        anyhow::bail!(
            "At least one of --vault or --cath-list must be provided to pvault train-3di"
        );
    }
    if args.cath_list.is_some() != args.cath_boundaries.is_some() {
        anyhow::bail!("--cath-list and --cath-boundaries must be provided together");
    }
    let t0 = Instant::now();
    let cfg = Train3diConfig {
        p3d_path: &args.p3d,
        vault_paths: &args.vault,
        clans_tsv_path: args.clans_tsv.as_deref(),
        cath_list_path: args.cath_list.as_deref(),
        cath_boundaries_path: args.cath_boundaries.as_deref(),
        exclude_scope40_path: args.exclude_scope40.as_deref(),
        cath_val_fraction_pct: args.cath_val_pct,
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
        print_train_3di_report(&report, elapsed, peak_rss);
    }
    Ok(())
}
