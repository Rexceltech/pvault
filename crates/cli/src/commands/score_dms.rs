//! CLI handler for `pvault score-dms`: dual-mode zero-shot DMS & Clinical variant scoring
//! (`standalone` `.a2m`+`.pdb` vs `vault` live `.pvault`+`.p3d`), supporting both the legacy
//! GEMME + 4x MPNN default pipeline and the opt-in pure-Rust `PVVEP01` neural VEP engine
//! (`--vep-model <path.pvvep>` + optional `--msa-only`).

use crate::ScoreDmsArgs;
use pvault_query::dms_scoring::{
    DmsScoreConfig, DmsScoringBackend, DmsScoringMode, DmsVaultBundle, VepIndelScoringMode,
    VepModalityPolicy, run_dms_scoring_benchmark,
};
use pvault_query::p3d_join::{
    P3dJoinIndex, P3dJoinParentStamp, p3djoin_companion_path, try_load_p3djoin_sidecar,
};
use pvault_query::service::{
    MappedPvvepModel, Mpnn3dSourcePresence, MpnnLoadPolicy, PVAULT_ALLOW_NO_MPNN_ENV,
    PVAULT_MPNN_DIR_ENV, ResolvedMpnnBundle, resolve_mpnn_bundle_with_env_and_probe_dirs,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Validated preflight plan resolved for `pvault score-dms`.
pub(crate) struct ScoreDmsPreflight {
    pub(crate) mode: DmsScoringMode,
    pub(crate) effective_msa_dir: Option<PathBuf>,
    pub(crate) effective_p3d: Option<PathBuf>,
    pub(crate) effective_pdb_dir: Option<PathBuf>,
    pub(crate) mpnn_bundle: ResolvedMpnnBundle,
    pub(crate) vep_model: Option<Arc<MappedPvvepModel>>,
    pub(crate) vep_modality: VepModalityPolicy,
    pub(crate) vep_indel_mode: VepIndelScoringMode,
}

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

fn load_optional_p3djoin(
    vault_path: Option<&Path>,
    vault_reader: Option<&VaultReader<LocalMmapStorage>>,
    p3d_reader: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
) -> Option<Arc<P3dJoinIndex>> {
    let (vpath, vreader, preader) = (vault_path?, vault_reader?, p3d_reader?);
    let sidecar = p3djoin_companion_path(vpath);
    if !sidecar.exists() {
        return None;
    }
    let stamp = P3dJoinParentStamp::from_readers(vreader, preader);
    try_load_p3djoin_sidecar(&sidecar, &stamp).map(Arc::new)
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

fn validate_vep_mode_sources(
    mode: DmsScoringMode,
    vep_modality: VepModalityPolicy,
    args: &ScoreDmsArgs,
    raw_p3d: Option<&Path>,
) -> anyhow::Result<()> {
    match mode {
        DmsScoringMode::Standalone => {
            if let Some(p3d_path) = raw_p3d {
                anyhow::bail!(
                    "--p3d-vault / --p3d '{}' is not permitted when --mode standalone is selected (standalone mode only accepts --pdb-dir for 3D structures; use --mode vault for .p3d vaults)",
                    p3d_path.display()
                );
            }
            match vep_modality {
                VepModalityPolicy::ForceMsaOnly => anyhow::ensure!(
                    args.msa_dir.is_some(),
                    "--msa-dir is required when --mode standalone --vep-model --msa-only is selected"
                ),
                VepModalityPolicy::Force3dOnly => anyhow::ensure!(
                    args.pdb_dir.is_some(),
                    "--pdb-dir is required when --mode standalone --vep-model --3d-only is selected"
                ),
                VepModalityPolicy::Auto => anyhow::ensure!(
                    args.msa_dir.is_some() || args.pdb_dir.is_some(),
                    "At least one of --msa-dir or --pdb-dir is required when --mode standalone --vep-model is selected"
                ),
            }
        }
        DmsScoringMode::Vault => {
            if let Some(pdb_dir) = args.pdb_dir.as_deref() {
                anyhow::bail!(
                    "--pdb-dir '{}' is not permitted when --mode vault is selected (vault mode only accepts --p3d-vault / --p3d for 3D structures; use --mode standalone for external .pdb files)",
                    pdb_dir.display()
                );
            }
            let has_any_msa_vault =
                args.vault.is_some() || args.sprot_vault.is_some() || args.pfam_vault.is_some();
            match vep_modality {
                VepModalityPolicy::ForceMsaOnly => anyhow::ensure!(
                    has_any_msa_vault,
                    "At least one of --vault, --sprot-vault, or --pfam-vault is required when --mode vault --vep-model --msa-only is selected"
                ),
                VepModalityPolicy::Force3dOnly => anyhow::ensure!(
                    raw_p3d.is_some(),
                    "--p3d-vault / --p3d is required when --mode vault --vep-model --3d-only is selected"
                ),
                VepModalityPolicy::Auto => anyhow::ensure!(
                    has_any_msa_vault || raw_p3d.is_some(),
                    "At least one of --vault, --sprot-vault, --pfam-vault, or --p3d-vault is required when --mode vault --vep-model is selected"
                ),
            }
        }
    }
    Ok(())
}

/// Resolves `--vep-model` preflight (`INV-VEP-RUST-WIRE-1`, `INV-VEP-RUST-MODALITY-1`):
/// enforces mutual exclusion against explicit `--mpnn-weights` / global `--mpnn-dir`,
/// silently ignores ambient `PVAULT_MPNN_DIR` / `PVAULT_ALLOW_NO_MPNN` (`0 B` MPNN mapped),
/// preserves symmetric mode / 3D-source isolation, suppresses unused modality sources under
/// `--msa-only` / `--3d-only`, and validates the `.pvvep` file fail-closed upfront.
fn resolve_vep_model_preflight(
    args: &ScoreDmsArgs,
    vep_model_path: &Path,
    mode: DmsScoringMode,
    raw_p3d: Option<&Path>,
    explicit_mpnn: Option<&Path>,
) -> anyhow::Result<ScoreDmsPreflight> {
    if let Some(mpnn_dir) = explicit_mpnn {
        anyhow::bail!(
            "--vep-model '{}' cannot be combined with explicit --mpnn-weights / --mpnn-dir '{}' (mutual exclusion: INV-VEP-RUST-MODALITY-1)",
            vep_model_path.display(),
            mpnn_dir.display()
        );
    }
    anyhow::ensure!(
        !(args.msa_only && args.struct_3d_only),
        "--msa-only and --3d-only are mutually exclusive"
    );

    let vep_modality = if args.msa_only {
        VepModalityPolicy::ForceMsaOnly
    } else if args.struct_3d_only {
        VepModalityPolicy::Force3dOnly
    } else {
        VepModalityPolicy::Auto
    };
    validate_vep_mode_sources(mode, vep_modality, args, raw_p3d)?;

    // Fail-closed `.pvvep` open & full header/payload/CRC32C/SHA-256 validation upfront.
    let vep_model = Arc::new(MappedPvvepModel::open(vep_model_path)?);
    if vep_modality.is_force_msa_only() && !vep_model.has_evo() {
        anyhow::bail!(
            "--msa-only cannot be used with PVVEP05 model '{}' because it contains no EvoTower weights",
            vep_model_path.display()
        );
    }
    if vep_modality.is_force_3d_only() && !vep_model.has_struct3d() {
        anyhow::bail!(
            "--3d-only cannot be used with PVVEP05 model '{}' because it contains no Struct3dTower weights",
            vep_model_path.display()
        );
    }

    let vep_indel_mode = VepIndelScoringMode::resolve_for_model(
        args.vep_indel_mode.map(Into::into),
        vep_model.default_indel_mode(),
    );
    Ok(ScoreDmsPreflight {
        mode,
        effective_msa_dir: (!vep_modality.is_force_3d_only())
            .then(|| args.msa_dir.clone())
            .flatten(),
        effective_p3d: (!vep_modality.is_force_msa_only())
            .then(|| raw_p3d.map(Path::to_path_buf))
            .flatten(),
        effective_pdb_dir: (!vep_modality.is_force_msa_only())
            .then(|| args.pdb_dir.clone())
            .flatten(),
        mpnn_bundle: ResolvedMpnnBundle::not_required_no_3d(),
        vep_model: Some(vep_model),
        vep_modality,
        vep_indel_mode,
    })
}

/// Validates full `score-dms` preflight (both legacy GEMME + 4x MPNN and opt-in `--vep-model`)
/// purely against caller-provided environment values (enabling deterministic zero-env-mutation tests).
pub(crate) fn resolve_score_dms_full_preflight_with_env(
    args: &ScoreDmsArgs,
    explicit_p3d: Option<&Path>,
    explicit_mpnn_dir: Option<&Path>,
    env_mpnn_dir: Option<&Path>,
    env_allow_no_mpnn: Option<&OsStr>,
) -> anyhow::Result<ScoreDmsPreflight> {
    let mode: DmsScoringMode = args.mode.into();
    let effective_p3d = args.p3d_override.as_deref().or(explicit_p3d);
    let effective_mpnn = args.mpnn_weights.as_deref().or(explicit_mpnn_dir);

    if let Some(vep_path) = args.vep_model.as_deref() {
        return resolve_vep_model_preflight(args, vep_path, mode, effective_p3d, effective_mpnn);
    }

    anyhow::ensure!(
        !args.msa_only,
        "--msa-only is only valid when --vep-model <path.pvvep> is specified"
    );
    anyhow::ensure!(
        !args.struct_3d_only,
        "--3d-only is only valid when --vep-model <path.pvvep> is specified"
    );
    anyhow::ensure!(
        args.vep_indel_mode.is_none(),
        "--vep-indel-mode is only valid when --vep-model <path.pvvep> is specified"
    );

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

    Ok(ScoreDmsPreflight {
        mode,
        effective_msa_dir: args.msa_dir.clone(),
        effective_p3d: effective_p3d.map(Path::to_path_buf),
        effective_pdb_dir: args.pdb_dir.clone(),
        mpnn_bundle,
        vep_model: None,
        vep_modality: VepModalityPolicy::Auto,
        vep_indel_mode: VepIndelScoringMode::default(),
    })
}

/// Legacy tuple wrapper retained for backward compatibility with existing unit tests.
#[cfg(test)]
pub(crate) fn resolve_score_dms_preflight_with_env(
    args: &ScoreDmsArgs,
    explicit_p3d: Option<&Path>,
    explicit_mpnn_dir: Option<&Path>,
    env_mpnn_dir: Option<&Path>,
    env_allow_no_mpnn: Option<&OsStr>,
) -> anyhow::Result<(DmsScoringMode, Option<PathBuf>, ResolvedMpnnBundle)> {
    let pre = resolve_score_dms_full_preflight_with_env(
        args,
        explicit_p3d,
        explicit_mpnn_dir,
        env_mpnn_dir,
        env_allow_no_mpnn,
    )?;
    Ok((pre.mode, pre.effective_p3d, pre.mpnn_bundle))
}

fn open_dms_vault_bundle(
    args: &ScoreDmsArgs,
    pre: ScoreDmsPreflight,
) -> anyhow::Result<(DmsVaultBundle, DmsScoreConfig)> {
    let (primary_vault, fallback_vault, pfam_vault, env_vault) =
        if pre.vep_modality.is_force_3d_only() {
            (None, None, None, None)
        } else {
            (
                open_optional_vault(args.vault.as_deref())?,
                open_optional_vault(args.sprot_vault.as_deref())?,
                open_optional_vault(args.pfam_vault.as_deref())?,
                open_optional_vault(args.env_vault.as_deref())?,
            )
        };

    let p3d = match pre.effective_p3d.as_deref() {
        Some(p) => {
            let storage = LocalP3dMmapStorage::open(p)?;
            Some(Arc::new(StructureVaultReader::open(storage)?))
        }
        None => None,
    };

    let (primary_p3d_join, fallback_p3d_join, pfam_p3d_join) = if pre.vep_model.is_some() {
        (
            load_optional_p3djoin(
                args.vault.as_deref(),
                primary_vault.as_deref(),
                p3d.as_deref(),
            ),
            load_optional_p3djoin(
                args.sprot_vault.as_deref(),
                fallback_vault.as_deref(),
                p3d.as_deref(),
            ),
            load_optional_p3djoin(
                args.pfam_vault.as_deref(),
                pfam_vault.as_deref(),
                p3d.as_deref(),
            ),
        )
    } else {
        (None, None, None)
    };

    let backend = match pre.vep_model {
        Some(model) => DmsScoringBackend::NeuralPvvep {
            model,
            modality: pre.vep_modality,
            indel_mode: Some(pre.vep_indel_mode),
        },
        None => DmsScoringBackend::LegacyGemmeMpnn,
    };

    let vaults = DmsVaultBundle {
        primary_vault,
        fallback_vault,
        pfam_vault,
        env_vault,
        primary_p3d_join,
        fallback_p3d_join,
        pfam_p3d_join,
        p3d,
        mpnn_models: pre.mpnn_bundle.models,
        mpnn_status: pre.mpnn_bundle.status,
        backend,
    };
    let cfg = DmsScoreConfig {
        mode: pre.mode,
        track: args.track.into(),
        reference_csv: args.reference.clone(),
        assays_dir: args.assays_dir.clone(),
        out_dir: args.out_dir.clone(),
        msa_dir: pre.effective_msa_dir,
        pdb_dir: pre.effective_pdb_dir,
        pdb_source: args.pdb_source.into(),
        score_column: args.score_column.clone(),
        limit: args.limit,
        dms_id_filter: args.dms_id.clone(),
    };
    Ok((vaults, cfg))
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
    let pre = resolve_score_dms_full_preflight_with_env(
        args,
        explicit_p3d,
        explicit_mpnn_dir,
        env_mpnn_dir.as_deref(),
        env_allow_no_mpnn.as_deref(),
    )?;

    let (vaults, cfg) = open_dms_vault_bundle(args, pre)?;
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
