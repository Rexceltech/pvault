//! CLI subcommand handler for `pvault extract-topo-train`.

use crate::{CliTopoCvMode, ExtractTopoTrainArgs};
use pvault_topo_train::features_3d::SlabConfidenceGate;
use pvault_topo_train::shard_io::TopoTrainManifest;
use pvault_topo_train::{TopoExtractConfig, run_topo_extract_pipeline};

pub(crate) fn cmd_extract_topo_train(args: &ExtractTopoTrainArgs) -> anyhow::Result<()> {
    if args.min_seq_len == 0 || args.min_seq_len > args.max_seq_len {
        anyhow::bail!(
            "Invalid sequence length bounds: --min-seq-len ({}) must be in 1..=--max-seq-len ({})",
            args.min_seq_len,
            args.max_seq_len
        );
    }
    if args.max_shard_mb == 0 {
        anyhow::bail!("--max-shard-mb must be >= 1");
    }

    let cfg = TopoExtractConfig {
        u30_vault: &args.u30_vault,
        sprot_vault: &args.sprot_vault,
        p3d_vault: &args.p3d,
        tax_pvtax: &args.tax,
        sorting_tm_tsv: &args.sorting_tm_tsv,
        supplement_sorting_tsvs: &args.supplement_sorting_tsv,
        soluble_pe1_tsv: &args.soluble_pe1_tsv,
        extra_soluble_tsvs: &args.extra_soluble_tsv,
        memprotmd_tsvs: &args.memprotmd_tsv,
        nag_anchors_tsvs: &args.nag_anchors_tsv,
        loc10_tsvs: &args.loc10_tsv,
        pfam_vault: args.pfam_vault.as_deref(),
        pfam_clans_tsv_gz: args.pfam_clans.as_deref(),
        exclude_tsvs: &args.exclude_tsv,
        exclude_fastas: &args.exclude_fasta,
        out_dir: &args.out_dir,
        bias_audit_report_path: args.bias_audit_report.as_deref(),
        msa_mode: args.msa_mode.into(),
        min_seq_len: args.min_seq_len,
        max_seq_len: args.max_seq_len,
        max_shard_bytes: args.max_shard_mb.saturating_mul(1024 * 1024),
        slab_gate: SlabConfidenceGate {
            min_alpha_slab_score: args.min_alpha_slab_score,
            min_beta_slab_score: args.min_beta_slab_score,
            min_afdb_slab_mean_plddt: args.min_afdb_slab_plddt,
        },
        scan_p3d_beta_omp: args.scan_p3d_beta_omp,
        shard_format: args.shard_format.into(),
        evidence_policy: args.evidence_policy.into(),
        silver_slab_policy: args.silver_slab_policy.into(),
        pairwise_cv_sw: args.cv_mode == CliTopoCvMode::PairwiseSw,
    };
    let manifest = run_topo_extract_pipeline(&cfg)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&manifest)?);
    } else {
        print_topo_extract_summary(&manifest, args);
    }
    Ok(())
}

fn print_topo_extract_summary(manifest: &TopoTrainManifest, args: &ExtractTopoTrainArgs) {
    println!(
        "Extracted {} Topology Training Shards (v{}, {} 3D channels):",
        manifest.format_magic, manifest.format_version, manifest.struct3d_channels
    );
    println!("  Output Dir:          {}", args.out_dir.display());
    println!("  Shards Written:      {}", manifest.shards.len());
    println!(
        "  Total Proteins:      {} ({} unique <30%-ID clusters, {} residues)",
        manifest.coverage.total_proteins,
        manifest.coverage.total_unique_clusters,
        manifest.coverage.total_residues
    );
    println!(
        "  Modality Coverage:   MSA={} | AFDB-3D={} (alpha_slab={}, beta_slab={}) | Gold269-Cleav={} | PDB-3D-Feats={} | AFDB-Nterm-Trunc={}",
        manifest.coverage.with_msa_profile,
        manifest.coverage.with_afdb_3d_features,
        manifest.coverage.afdb_slab_alpha_features,
        manifest.coverage.afdb_slab_beta_features,
        manifest.coverage.gold269_cleavage,
        manifest.coverage.pdb_3d_feature_count,
        manifest.coverage.afdb_nterm_truncated_count
    );
    if let Some(ref scan) = manifest.p3d_beta_scan {
        println!(
            "  Direct P3D BetaOMP:  chains={} -> soa_pass={} -> dssp_pass={} -> admitted={} ({:.2}s)",
            scan.total_p3d_chains,
            scan.soa_sheet_prefilter_passed,
            scan.dssp_strand_prefilter_passed,
            scan.beta_omp_admitted,
            scan.scan_elapsed_secs
        );
    }
    println!(
        "  Quarantine Verified: acc={} seq_hash={} u30_cluster={} sprot_cluster={} local_homolog={} (dropped={}, exhaustive_sw={})",
        manifest.quarantine.post_build_verification.overlap_acc,
        manifest.quarantine.post_build_verification.overlap_seq_hash,
        manifest
            .quarantine
            .post_build_verification
            .overlap_u30_cluster,
        manifest
            .quarantine
            .post_build_verification
            .overlap_sprot_cluster,
        manifest
            .quarantine
            .post_build_verification
            .overlap_local_homolog_30pct,
        manifest.skipped.skipped_quarantined,
        manifest.quarantine.dropped_by_exhaustive_sw
    );
    if let Some(ref cf) = manifest.cross_fold_verification {
        println!(
            "  Cross-Fold Verified: sw_pairs={} nterm_pairs={} dup_hash={} shared_u30={} shared_sprot={} (sw_edges={}, nterm_edges={}, verified={})",
            cf.cross_fold_pairs_30pct,
            cf.cross_fold_nterm_pairs_30pct,
            cf.cross_fold_dup_seq_hash,
            cf.cross_fold_shared_u30,
            cf.cross_fold_shared_sprot,
            cf.pairwise_sw_edges_added,
            cf.nterm_sw_edges_added,
            cf.exhaustive_sw_verified
        );
    }
    if let Some(ref prov) = manifest.clean_v4_provenance {
        println!(
            "  Clean v4 Provenance: SilverSlab3d={} | Unannot/250={} | MemProtMD={} (NAG-orient={}) | HardNegGlob={} | State3Di-res={}",
            prov.silver_slab_3d_count,
            prov.unannotated_or_250_silver_count,
            prov.memprotmd_admitted_count,
            prov.memprotmd_nag_oriented_count,
            prov.hard_negative_globular_count,
            prov.state_3di_covered_residues
        );
    }
    if let Some(ref v5) = manifest.clean_v5_summary {
        println!(
            "  Clean v5 Summary:    TopoCRF={} | LOC10={} (LOC10-only={}) | MemAssoc4={} | PartialSP+TM={} | HardNegSolenoid={} | PdbBetaOMP={}",
            v5.topology_crf_count,
            v5.loc10_labeled_count,
            v5.loc10_only_count,
            v5.mem_assoc4_labeled_count,
            v5.partial_gold_sp_tm_count,
            v5.hard_negative_solenoid_count,
            v5.pdb_beta_omp_count
        );
    }
    println!(
        "  Telemetry:           {:.2}s ({:.1} proteins/s, {:.2} MiB shards, peak RSS={:.1} MiB, anon RSS={:.1} MiB)",
        manifest.telemetry.elapsed_secs,
        manifest.telemetry.proteins_per_sec,
        (manifest.telemetry.total_shard_bytes as f64) / (1024.0 * 1024.0),
        manifest.telemetry.peak_rss_mib.unwrap_or(0.0),
        manifest.telemetry.anon_rss_mib.unwrap_or(0.0)
    );
    if let Some(ref p) = args.bias_audit_report {
        println!("  Bias Audit Report:   {}", p.display());
    }
}
