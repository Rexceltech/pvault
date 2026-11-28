//! CLI handler for `pvault score-dms`: dual-mode zero-shot DMS & Clinical variant scoring
//! (`standalone` `.a2m`+`.pdb` vs `vault` live `.pvault`+`.p3d`).

use crate::ScoreDmsArgs;
use pvault_query::dms_scoring::{
    DmsScoreConfig, DmsScoringMode, DmsVaultBundle, run_dms_scoring_benchmark,
};
use pvault_query::service::MpnnModelSet;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use std::path::Path;
use std::sync::Arc;

fn open_optional_vault(
    path: Option<&Path>,
) -> anyhow::Result<Option<Arc<VaultReader<LocalMmapStorage>>>> {
    match path {
        Some(p) => {
            let storage = LocalMmapStorage::open(p)?;
            Ok(Some(Arc::new(VaultReader::open(storage)?)))
        }
        None => Ok(None),
    }
}

pub(crate) fn cmd_score_dms(
    args: &ScoreDmsArgs,
    explicit_p3d: Option<&Path>,
    explicit_mpnn_dir: Option<&Path>,
) -> anyhow::Result<()> {
    let mode: DmsScoringMode = args.mode.into();
    match mode {
        DmsScoringMode::Standalone => {
            anyhow::ensure!(
                args.msa_dir.is_some(),
                "--msa-dir is required when --mode standalone is selected"
            );
        }
        DmsScoringMode::Vault => {
            anyhow::ensure!(
                args.vault.is_some() || args.sprot_vault.is_some() || args.pfam_vault.is_some(),
                "At least one of --vault, --sprot-vault, or --pfam-vault is required when --mode vault is selected"
            );
        }
    }

    let primary_vault = open_optional_vault(args.vault.as_deref())?;
    let fallback_vault = open_optional_vault(args.sprot_vault.as_deref())?;
    let pfam_vault = open_optional_vault(args.pfam_vault.as_deref())?;
    let env_vault = open_optional_vault(args.env_vault.as_deref())?;

    let effective_p3d = args.p3d_override.as_deref().or(explicit_p3d);
    let p3d = match effective_p3d {
        Some(p) => {
            let storage = LocalP3dMmapStorage::open(p)?;
            Some(Arc::new(StructureVaultReader::open(storage)?))
        }
        None => None,
    };

    let effective_mpnn = args.mpnn_weights.as_deref().or(explicit_mpnn_dir);
    let mpnn_models = if let Some(mpnn_dir) = effective_mpnn {
        MpnnModelSet::discover_from_dir_strict(mpnn_dir)?.into_opt_arc()
    } else if let Some(vpath) = args.vault.as_deref() {
        MpnnModelSet::discover_for_vault_path(vpath, None)?.into_opt_arc()
    } else {
        None
    };

    let vaults = DmsVaultBundle {
        primary_vault,
        fallback_vault,
        pfam_vault,
        env_vault,
        p3d,
        mpnn_models,
    };
    let cfg = DmsScoreConfig {
        mode,
        track: args.track.into(),
        reference_csv: args.reference.clone(),
        assays_dir: args.assays_dir.clone(),
        out_dir: args.out_dir.clone(),
        msa_dir: args.msa_dir.clone(),
        pdb_dir: args.pdb_dir.clone(),
        pdb_source: args.pdb_source.into(),
        score_column: args.score_column.clone(),
        msa_only_column: args.msa_only_column.clone(),
        limit: args.limit,
        dms_id_filter: args.dms_id.clone(),
    };

    let summary = run_dms_scoring_benchmark(&cfg, &vaults)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "pvault score-dms [{} / {}]: scored {}/{} assays (missing_csv={}, with_msa={}, with_3d={}), {} variants ({} fallback) in {:.2}s",
            summary.mode,
            summary.track,
            summary.assays_scored,
            summary.assays_total,
            summary.assays_missing_csv,
            summary.assays_with_msa,
            summary.assays_with_3d,
            summary.total_variants_written,
            summary.total_fallback_variants,
            summary.elapsed_secs
        );
    }
    Ok(())
}
