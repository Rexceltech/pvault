//! CLI handler for `pvault score-dms`: dual-mode zero-shot DMS & Clinical variant scoring
//! (`standalone` `.a2m`+`.pdb` vs `vault` live `.pvault`+`.p3d`).

use crate::ScoreDmsArgs;
use pvault_query::dms_scoring::{
    DmsScoreConfig, DmsScoringMode, DmsVaultBundle, run_dms_scoring_benchmark,
};
use pvault_query::service::{
    Mpnn3dSourcePresence, MpnnLoadPolicy, PVAULT_ALLOW_NO_MPNN_ENV, PVAULT_MPNN_DIR_ENV,
    ResolvedMpnnBundle, resolve_mpnn_bundle_with_env_and_probe_dirs,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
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

fn score_dms_implicit_probe_dirs(
    mode: DmsScoringMode,
    args: &ScoreDmsArgs,
    effective_p3d: Option<&Path>,
) -> Vec<PathBuf> {
    match mode {
        DmsScoringMode::Vault => {
            let first_vault = args
                .vault
                .as_deref()
                .or(args.sprot_vault.as_deref())
                .or(args.pfam_vault.as_deref())
                .or(effective_p3d);
            let base_dir = first_vault
                .and_then(Path::parent)
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            vec![base_dir.join("mpnn"), base_dir.to_path_buf()]
        }
        DmsScoringMode::Standalone => args
            .pdb_dir
            .as_deref()
            .map_or_default(|pdb_dir| vec![pdb_dir.join("mpnn")]),
    }
}

/// Validates symmetric mode / 3D-source isolation (`INV-SCORE-DMS-MODALITY-ISOLATION-1`) and
/// executes the Total Resolution Precedence Table (`INV-MPNN-FAIL-CLOSED-1`) purely against
/// caller-provided environment values (enabling deterministic zero-env-mutation unit tests).
pub(crate) fn resolve_score_dms_preflight_with_env(
    args: &ScoreDmsArgs,
    explicit_p3d: Option<&Path>,
    explicit_mpnn_dir: Option<&Path>,
    env_mpnn_dir: Option<&Path>,
    env_allow_no_mpnn: Option<&OsStr>,
) -> anyhow::Result<(DmsScoringMode, Option<PathBuf>, ResolvedMpnnBundle)> {
    let mode: DmsScoringMode = args.mode.into();
    let effective_p3d = args.p3d_override.as_deref().or(explicit_p3d);
    let effective_mpnn = args.mpnn_weights.as_deref().or(explicit_mpnn_dir);

    match mode {
        DmsScoringMode::Standalone => {
            anyhow::ensure!(
                args.msa_dir.is_some(),
                "--msa-dir is required when --mode standalone is selected"
            );
            if let Some(p3d_path) = effective_p3d {
                anyhow::bail!(
                    "--p3d-vault / --p3d '{}' is not permitted when --mode standalone is selected (standalone mode only accepts --pdb-dir for 3D structures; use --mode vault for .p3d vaults)",
                    p3d_path.display()
                );
            }
        }
        DmsScoringMode::Vault => {
            anyhow::ensure!(
                args.vault.is_some() || args.sprot_vault.is_some() || args.pfam_vault.is_some(),
                "At least one of --vault, --sprot-vault, or --pfam-vault is required when --mode vault is selected"
            );
            if let Some(pdb_dir) = args.pdb_dir.as_deref() {
                anyhow::bail!(
                    "--pdb-dir '{}' is not permitted when --mode vault is selected (vault mode only accepts --p3d-vault / --p3d for 3D structures; use --mode standalone for external .pdb files)",
                    pdb_dir.display()
                );
            }
        }
    }

    // Strictly mode-scoped 3D source presence (`INV-SCORE-DMS-MODALITY-ISOLATION-1`).
    let has_3d_source = match mode {
        DmsScoringMode::Standalone => args.pdb_dir.is_some(),
        DmsScoringMode::Vault => effective_p3d.is_some(),
    };

    // Total Resolution Precedence Table Rows 1b & 2 (`INV-MPNN-FAIL-CLOSED-1`):
    // - Explicit `--mpnn-weights` without any mode-appropriate 3D source fails closed at preflight.
    // - Pure-MSA run (`!has_3d_source`, no explicit `--mpnn-weights`) unconditionally returns
    //   `NotRequiredNo3d` (`0 B` mapped, ignoring ambient `PVAULT_MPNN_DIR` / `PVAULT_ALLOW_NO_MPNN`).
    if let Some(dir) = effective_mpnn
        && !has_3d_source
    {
        let required_3d_flag = match mode {
            DmsScoringMode::Standalone => "--pdb-dir (in --mode standalone)",
            DmsScoringMode::Vault => "--p3d-vault / --p3d (in --mode vault)",
        };
        anyhow::bail!(
            "Explicit --mpnn-weights / --mpnn-dir '{}' requires a 3D structure source: {required_3d_flag}",
            dir.display()
        );
    }

    let mpnn_bundle = if has_3d_source {
        let mpnn_policy =
            MpnnLoadPolicy::from_cli_and_env_val(args.allow_no_mpnn, env_allow_no_mpnn);
        let probe_dirs = score_dms_implicit_probe_dirs(mode, args, effective_p3d);
        resolve_mpnn_bundle_with_env_and_probe_dirs(
            effective_mpnn,
            env_mpnn_dir,
            mpnn_policy,
            Mpnn3dSourcePresence::Present,
            &probe_dirs,
        )
        .map_err(|err| {
            if mode == DmsScoringMode::Standalone && effective_mpnn.is_none() {
                anyhow::anyhow!(
                    "{err} (for standalone `score-dms`, pass `--mpnn-weights <DIR>` or set `PVAULT_MPNN_DIR=<DIR>`)"
                )
            } else {
                err
            }
        })?
    } else {
        ResolvedMpnnBundle::not_required_no_3d()
    };

    Ok((mode, effective_p3d.map(Path::to_path_buf), mpnn_bundle))
}

pub(crate) fn cmd_score_dms(
    args: &ScoreDmsArgs,
    explicit_p3d: Option<&Path>,
    explicit_mpnn_dir: Option<&Path>,
) -> anyhow::Result<()> {
    let env_mpnn_dir = std::env::var_os(PVAULT_MPNN_DIR_ENV)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let env_allow_no_mpnn = std::env::var_os(PVAULT_ALLOW_NO_MPNN_ENV);
    let (mode, effective_p3d, mpnn_bundle) = resolve_score_dms_preflight_with_env(
        args,
        explicit_p3d,
        explicit_mpnn_dir,
        env_mpnn_dir.as_deref(),
        env_allow_no_mpnn.as_deref(),
    )?;

    let primary_vault = open_optional_vault(args.vault.as_deref())?;
    let fallback_vault = open_optional_vault(args.sprot_vault.as_deref())?;
    let pfam_vault = open_optional_vault(args.pfam_vault.as_deref())?;
    let env_vault = open_optional_vault(args.env_vault.as_deref())?;

    let p3d = match effective_p3d.as_deref() {
        Some(p) => {
            let storage = LocalP3dMmapStorage::open(p)?;
            Some(Arc::new(StructureVaultReader::open(storage)?))
        }
        None => None,
    };

    let vaults = DmsVaultBundle {
        primary_vault,
        fallback_vault,
        pfam_vault,
        env_vault,
        p3d,
        mpnn_models: mpnn_bundle.models,
        mpnn_status: mpnn_bundle.status,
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
        limit: args.limit,
        dms_id_filter: args.dms_id.clone(),
    };

    let summary = run_dms_scoring_benchmark(&cfg, &vaults)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "pvault score-dms [{} / {}]: scored {}/{} assays (missing_csv={}, with_msa={}, with_3d={}, mpnn={}), {} variants ({} fallback) in {:.2}s",
            summary.mode,
            summary.track,
            summary.assays_scored,
            summary.assays_total,
            summary.assays_missing_csv,
            summary.assays_with_msa,
            summary.assays_with_3d,
            summary.mpnn_status.as_status_str(),
            summary.total_variants_written,
            summary.total_fallback_variants,
            summary.elapsed_secs
        );
    }
    Ok(())
}
