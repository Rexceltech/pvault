//! CLI handler for `pvault score-dms`: dual-mode zero-shot DMS & Clinical variant scoring
//! (`standalone` `.a2m`+`.pdb` vs `vault` live `.pvault`+`.p3d`) powered by `PVVEP05` / `PVVEP01`
//! with fail-closed model auto-discovery (`--vep-model`, `PVAULT_VEP_MODEL`, or `<vault_dir>/models/`).

use crate::{CliModelOverrides, ScoreDmsArgs};
use pvault_query::dms_scoring::{
    DmsScoreConfig, DmsScoringBackend, DmsScoringMode, DmsVaultBundle, VepIndelScoringMode,
    VepModalityPolicy, run_dms_scoring_benchmark,
};
use pvault_query::p3d_join::{
    P3dJoinIndex, P3dJoinParentStamp, p3djoin_companion_path, try_load_p3djoin_sidecar,
};
use pvault_query::service::{
    PVAULT_ALLOW_NO_VEP_ENV, PVAULT_VEP_MODEL_ENV, ResolvedVepBundle, VepLoadPolicy,
    canonical_vep_probe_paths, resolve_vep_bundle_with_env_and_probe_paths,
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
    pub(crate) vep_bundle: ResolvedVepBundle,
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

fn score_dms_implicit_vep_probe_paths(
    mode: DmsScoringMode,
    args: &ScoreDmsArgs,
    effective_p3d: Option<&Path>,
) -> Vec<PathBuf> {
    let base_dirs: Vec<PathBuf> = match mode {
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
            vec![base_dir.to_path_buf()]
        }
        DmsScoringMode::Standalone => {
            let mut dirs = Vec::new();
            for candidate in [
                args.pdb_dir.as_deref(),
                args.msa_dir.as_deref(),
                args.reference.parent(),
            ]
            .into_iter()
            .flatten()
            {
                if !candidate.as_os_str().is_empty() && !dirs.iter().any(|d| d == candidate) {
                    dirs.push(candidate.to_path_buf());
                }
            }
            dirs
        }
    };
    canonical_vep_probe_paths(&base_dirs)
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
                    "--msa-dir is required when --mode standalone --msa-only is selected"
                ),
                VepModalityPolicy::Force3dOnly => anyhow::ensure!(
                    args.pdb_dir.is_some(),
                    "--pdb-dir is required when --mode standalone --3d-only is selected"
                ),
                VepModalityPolicy::Auto => anyhow::ensure!(
                    args.msa_dir.is_some() || args.pdb_dir.is_some(),
                    "At least one of --msa-dir or --pdb-dir is required when --mode standalone is selected"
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
                    "At least one of --vault, --sprot-vault, or --pfam-vault is required when --mode vault --msa-only is selected"
                ),
                VepModalityPolicy::Force3dOnly => anyhow::ensure!(
                    raw_p3d.is_some(),
                    "--p3d-vault / --p3d is required when --mode vault --3d-only is selected"
                ),
                VepModalityPolicy::Auto => anyhow::ensure!(
                    has_any_msa_vault || raw_p3d.is_some(),
                    "At least one of --vault, --sprot-vault, --pfam-vault, or --p3d-vault is required when --mode vault is selected"
                ),
            }
        }
    }
    Ok(())
}

/// Validates full `score-dms` preflight purely against caller-provided environment values
/// (enabling deterministic zero-env-mutation tests).
pub(crate) fn resolve_score_dms_full_preflight_with_env(
    args: &ScoreDmsArgs,
    explicit_p3d: Option<&Path>,
    explicit_vep_model: Option<&Path>,
    env_vep_model: Option<&Path>,
    env_allow_no_vep: Option<&OsStr>,
) -> anyhow::Result<ScoreDmsPreflight> {
    let mode: DmsScoringMode = args.mode.into();
    let raw_p3d = args.p3d_override.as_deref().or(explicit_p3d);
    anyhow::ensure!(
        !(args.msa_only && args.struct_3d_only),
        "--msa-only and --3d-only are mutually exclusive"
    );

    let vep_policy = VepLoadPolicy::from_cli_and_env_val(args.allow_no_vep, env_allow_no_vep);
    let vep_modality = if args.msa_only {
        VepModalityPolicy::ForceMsaOnly
    } else if args.struct_3d_only {
        VepModalityPolicy::Force3dOnly
    } else {
        VepModalityPolicy::Auto
    };

    if matches!(vep_policy, VepLoadPolicy::AllowMissingByFlag) {
        if let Some(p) = explicit_vep_model {
            anyhow::bail!(
                "Contradictory VEP model flags: explicit --vep-model '{}' cannot be combined with --allow-no-vep / PVAULT_ALLOW_NO_VEP",
                p.display()
            );
        }
        if let Some(p) = env_vep_model.filter(|p| !p.as_os_str().is_empty()) {
            anyhow::bail!(
                "Contradictory VEP model configuration: explicit PVAULT_VEP_MODEL='{}' cannot be combined with --allow-no-vep / PVAULT_ALLOW_NO_VEP",
                p.display()
            );
        }
        anyhow::ensure!(
            !args.struct_3d_only,
            "--3d-only requires a PVVEP05/PVVEP01 model and cannot be combined with --allow-no-vep"
        );
        anyhow::ensure!(
            args.vep_indel_mode.is_none(),
            "--vep-indel-mode requires a PVVEP05/PVVEP01 model and cannot be combined with --allow-no-vep"
        );
        validate_vep_mode_sources(mode, VepModalityPolicy::ForceMsaOnly, args, raw_p3d)?;
        return Ok(ScoreDmsPreflight {
            mode,
            effective_msa_dir: args.msa_dir.clone(),
            effective_p3d: raw_p3d.map(Path::to_path_buf),
            effective_pdb_dir: args.pdb_dir.clone(),
            vep_bundle: ResolvedVepBundle::disabled_by_flag(),
            vep_modality: VepModalityPolicy::ForceMsaOnly,
            vep_indel_mode: VepIndelScoringMode::default(),
        });
    }

    validate_vep_mode_sources(mode, vep_modality, args, raw_p3d)?;
    let probe_paths = score_dms_implicit_vep_probe_paths(mode, args, raw_p3d);
    let vep_bundle = resolve_vep_bundle_with_env_and_probe_paths(
        explicit_vep_model,
        env_vep_model,
        vep_policy,
        &probe_paths,
    )?;
    let vep_model = vep_bundle
        .model
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("PVVEP model resolved empty under FailClosed policy"))?;
    if vep_modality.is_force_msa_only() && !vep_model.has_evo() {
        anyhow::bail!(
            "--msa-only cannot be used with PVVEP05 model '{}' because it contains no EvoTower weights",
            vep_model.source_path().display()
        );
    }
    if vep_modality.is_force_3d_only() && !vep_model.has_struct3d() {
        anyhow::bail!(
            "--3d-only cannot be used with PVVEP05 model '{}' because it contains no Struct3dTower weights",
            vep_model.source_path().display()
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
        vep_bundle,
        vep_modality,
        vep_indel_mode,
    })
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

    let (primary_p3d_join, fallback_p3d_join, pfam_p3d_join) = if pre.vep_bundle.model.is_some() {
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

    let backend = pre
        .vep_bundle
        .model
        .map(|model| DmsScoringBackend::NeuralPvvep {
            model,
            modality: pre.vep_modality,
            indel_mode: Some(pre.vep_indel_mode),
        });

    let vaults = DmsVaultBundle {
        primary_vault,
        fallback_vault,
        pfam_vault,
        env_vault,
        primary_p3d_join,
        fallback_p3d_join,
        pfam_p3d_join,
        p3d,
        vep_status: pre.vep_bundle.status,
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
    overrides: CliModelOverrides<'_>,
) -> anyhow::Result<()> {
    let env_vep_model = std::env::var_os(PVAULT_VEP_MODEL_ENV)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let env_allow_no_vep = std::env::var_os(PVAULT_ALLOW_NO_VEP_ENV);
    let pre = resolve_score_dms_full_preflight_with_env(
        args,
        overrides.p3d,
        overrides.vep_model,
        env_vep_model.as_deref(),
        env_allow_no_vep.as_deref(),
    )?;

    let (vaults, cfg) = open_dms_vault_bundle(args, pre)?;
    let summary = run_dms_scoring_benchmark(&cfg, &vaults)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "pvault score-dms [{} / {}]: scored {}/{} assays (missing_csv={}, with_msa={}, with_3d={}, vep={}), {} variants ({} fallback) in {:.2}s",
            summary.mode,
            summary.track,
            summary.assays_scored,
            summary.assays_total,
            summary.assays_missing_csv,
            summary.assays_with_msa,
            summary.assays_with_3d,
            summary.vep_status.as_status_str(),
            summary.total_variants_written,
            summary.total_fallback_variants,
            summary.elapsed_secs
        );
    }
    Ok(())
}
