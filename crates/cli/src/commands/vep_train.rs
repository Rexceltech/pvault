//! CLI subcommand handler for `pvault extract-vep-train`.

use crate::{ExtractGemme34SidecarArgs, ExtractVepTargetsArgs, ExtractVepTrainArgs};
use pvault_vep_train::candidate_select::CorpusSelectionBudgets;
use pvault_vep_train::extract_targets::{
    VepExtractTargetsConfig, run_vep_extract_targets_pipeline,
};
use pvault_vep_train::gemme34_sidecar::{Gemme34SidecarConfig, run_gemme34_sidecar_pipeline};
use pvault_vep_train::shard_io::VepTrainManifest;
use pvault_vep_train::types::FoldSplitPolicy;
use pvault_vep_train::{VepExtractConfig, run_vep_extract_pipeline};

pub(crate) fn cmd_extract_gemme34_sidecar(args: &ExtractGemme34SidecarArgs) -> anyhow::Result<()> {
    let cfg = Gemme34SidecarConfig {
        shards_dir: &args.shards_dir,
        out_dir: &args.out_dir,
        uniref30_vault: &args.uniref30_vault,
        uniref30_p3djoin: args.uniref30_p3djoin.as_deref(),
        pfam_vault: &args.pfam_vault,
        pfam_p3djoin: args.pfam_p3djoin.as_deref(),
        pfam_pdom: args.pfam_pdom.as_deref(),
        p3d_vault: &args.p3d_vault,
        shard_filter: &args.shard_filter,
        targets_tsv: args.targets_tsv.as_deref(),
        verify_against_shard_sec34: args.verify_against_shard_sec34,
        skip_existing: args.skip_existing,
        threads: args.threads,
    };
    let report = run_gemme34_sidecar_pipeline(&cfg)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Generated {} PVG34S01 sidecars (skipped_existing={}, records={}, msa_records={}, tier_res={}, b4_mismatches={}, sec34_mismatches={:?}, max_intra_lw7_spread={:.6}) in {:.2}s ({:.1} rec/s, {:.1} msa_rec/s) -> {}",
            report.shards_processed,
            report.shards_skipped_existing,
            report.total_records,
            report.total_msa_records,
            report.total_tier_res,
            report.total_b4_mismatched_bits,
            report.total_sec34_mismatched_bits,
            report.max_intra_lw7_spread,
            report.elapsed_secs,
            report.records_per_sec,
            report.msa_records_per_sec,
            args.out_dir.display()
        );
    }
    Ok(())
}

pub(crate) fn cmd_extract_vep_targets(args: &ExtractVepTargetsArgs) -> anyhow::Result<()> {
    if args.max_shard_mb == 0 {
        anyhow::bail!("--max-shard-mb must be >= 1");
    }
    let cfg = VepExtractTargetsConfig {
        targets_tsv: &args.targets_tsv,
        p3d_vault: &args.p3d,
        u30_vault: &args.u30_vault,
        sprot_vault: &args.sprot_vault,
        tax_pvtax: &args.tax,
        pfam_vault: args.pfam_vault.as_deref(),
        out_dir: &args.out_dir,
        max_shard_bytes: args.max_shard_mb.saturating_mul(1024 * 1024),
        threads: args.threads,
        format: args.format.into(),
    };
    let (manifest, report) = run_vep_extract_targets_pipeline(&cfg)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Extracted {} targeted panel ({} targets: 3D={}, MSA={}, bimodal 3D+MSA={}) in {:.2}s -> {}",
            manifest.format_magic,
            report.extracted_targets,
            report.with_3d,
            report.with_msa,
            report.with_both_3d_and_msa,
            report.elapsed_secs,
            args.out_dir.display()
        );
    }
    Ok(())
}

pub(crate) fn cmd_extract_vep_train(args: &ExtractVepTrainArgs) -> anyhow::Result<()> {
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

    let cfg = VepExtractConfig {
        p3d_vault: &args.p3d,
        u30_vault: &args.u30_vault,
        sprot_vault: &args.sprot_vault,
        tax_pvtax: &args.tax,
        pfam_vault: args.pfam_vault.as_deref(),
        pfam_pdom: args.pfam_pdom.as_deref(),
        pfam_clans_tsv_gz: args.pfam_clans.as_deref(),
        cath_dir: args.cath_dir.as_deref(),
        sprot_dat_gz: args.sprot_dat.as_deref(),
        pvtopo_weights: args.pvtopo_weights.as_deref(),
        out_dir: &args.out_dir,
        budgets: CorpusSelectionBudgets {
            target_pdb_clusters: args.target_pdb_clusters,
            target_afdb_clusters: args.target_afdb_clusters,
            target_msa_only_clusters: args.target_msa_only_clusters,
            min_seq_len: args.min_seq_len,
            max_seq_len: args.max_seq_len,
            max_pdb_resolution_hundredths: args.max_pdb_res_hundredths,
            min_afdb_mean_plddt: args.min_afdb_plddt,
        },
        fold_policy: FoldSplitPolicy {
            max_hub_pct: args.max_hub_pct,
            ..FoldSplitPolicy::default()
        },
        max_shard_bytes: args.max_shard_mb.saturating_mul(1024 * 1024),
        threads: args.threads,
        limit: args.limit,
        format: args.format.into(),
    };

    let manifest = run_vep_extract_pipeline(&cfg)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&manifest)?);
    } else {
        print_vep_extract_summary(&manifest, args);
    }
    Ok(())
}

fn print_vep_extract_summary(manifest: &VepTrainManifest, args: &ExtractVepTrainArgs) {
    println!(
        "Extracted {} Multimodal VEP Training Shards (v{}, {} sections, unsupervised_only={}):",
        manifest.format_magic,
        manifest.format_version,
        manifest.num_sections,
        manifest.unsupervised_only
    );
    println!("  Output Dir:          {}", args.out_dir.display());
    println!("  Shards Written:      {}", manifest.shards.len());
    println!(
        "  Total Clusters:      {} ({} residues, {} 3D res, {} MSA res, {} conformers, {} APC-MI edges)",
        manifest.coverage.total_clusters,
        manifest.coverage.total_residues,
        manifest.coverage.total_3d_residues,
        manifest.coverage.total_msa_residues,
        manifest.coverage.total_conformers,
        manifest.coverage.total_apc_edges
    );
    println!("  By Stratum:          {:?}", manifest.coverage.by_stratum);
    println!("  By CV Fold (0..5):   {:?}", manifest.coverage.by_fold);
    println!(
        "  Aux Targets:         3D={} (3DGeom={}) | RMSF={} | BFacZ={} | BioAsm1={}/{} | BioLiP2={}/{} | SProt={}/{} (dis={} ptm={} nuc={}) | PVTOPOv2={} | PhyloKRate={}",
        manifest.coverage.with_3d_coords,
        manifest.coverage.with_3d_geom_tracks,
        manifest.coverage.with_multi_conformer_rmsf,
        manifest.coverage.with_norm_bfactor,
        manifest.coverage.with_bioassembly_interface_pos,
        manifest.coverage.with_bioassembly_interface_eval,
        manifest.coverage.with_biolip2_pos,
        manifest.coverage.with_biolip2_eval,
        manifest.coverage.with_sprot_site_pos,
        manifest.coverage.with_sprot_site_eval,
        manifest.coverage.with_sprot_disulfid_pos,
        manifest.coverage.with_sprot_ptm_pos,
        manifest.coverage.with_sprot_nucleic_bind_pos,
        manifest.coverage.with_pvtopo_v2,
        manifest.coverage.with_phylo_kingdom_rate
    );
    if manifest.format_version >= 2 {
        println!(
            "  PVVSHD02 Tracks:     Partner3D={} ({} partner res) | Cofactor3D={} | CladeJump={} | IndelHMM={}",
            manifest.coverage.with_partner_3d,
            manifest.coverage.total_partner_residues,
            manifest.coverage.with_cofactor_3d,
            manifest.coverage.with_clade_jump,
            manifest.coverage.with_indel_hmm
        );
    }
    if manifest.format_version >= 3 {
        println!(
            "  PVVSHD03 Tracks:     GemmeWtFree={}",
            manifest.coverage.with_gemme_wtfree
        );
    }
    println!(
        "  CV Leakage Gate:     u30={} sprot={} seq_hash={} cath={} pfam_clan={} pfam_fam={} (hub_capped_clans={}, fams={}, cath={})",
        manifest.cross_fold_leakage.overlap_u30_cid,
        manifest.cross_fold_leakage.overlap_sprot_cid,
        manifest.cross_fold_leakage.overlap_seq_hash64,
        manifest.cross_fold_leakage.overlap_non_hub_cath_h_key,
        manifest.cross_fold_leakage.overlap_non_hub_pfam_clan_id,
        manifest.cross_fold_leakage.overlap_non_hub_pfam_fam_id,
        manifest.hub_cap.hub_capped_pfam_clans.len(),
        manifest.hub_cap.hub_capped_pfam_fams.len(),
        manifest.hub_cap.hub_capped_cath_h_keys.len()
    );
    println!(
        "  Telemetry:           total={:.2}s (phaseA={:.2}s, phaseB={:.2}s, verify={:.2}s) | {:.1} clusters/s | {:.2} GiB | VmHWM={:.1} MiB | RssAnon={:.1} MiB",
        manifest.telemetry.total_elapsed_secs,
        manifest.telemetry.phase_a_secs,
        manifest.telemetry.phase_b_secs,
        manifest.telemetry.verify_secs,
        manifest.telemetry.clusters_per_sec,
        (manifest.telemetry.total_shard_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        manifest.telemetry.peak_rss_mib.unwrap_or(0.0),
        manifest.telemetry.anon_rss_mib.unwrap_or(0.0)
    );
}
