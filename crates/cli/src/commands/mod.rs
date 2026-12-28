//! Subcommand execution handlers for the `pvault` CLI.

mod analysis;
mod audit;
mod contrast;
mod converge;
mod ingest;
mod ingest_3d;
mod ingest_preflight;
mod inspect;
mod ms;
mod optimize_construct;
pub(crate) mod query;
mod score_dms;
mod score_variants;
#[cfg(test)]
mod tests;
mod topo;
mod topo_train;
mod vep_train;

pub(crate) use self::analysis::{cmd_asr, cmd_lookup, cmd_msa};
pub(crate) use self::audit::cmd_audit;
pub(crate) use self::contrast::cmd_contrast;
pub(crate) use self::converge::cmd_converge;
pub(crate) use self::ingest::{cmd_ingest, cmd_ingest_taxonomy, cmd_refresh_pdom};
pub(crate) use self::ingest_3d::{cmd_export_pdb, cmd_ingest_3d, cmd_merge_3d, cmd_train_3di};
pub(crate) use self::inspect::cmd_inspect;
pub(crate) use self::ms::cmd_ms;
#[cfg(test)]
pub(crate) use self::ms::evaluate_ms_args;
pub(crate) use self::optimize_construct::cmd_optimize_construct;
pub(crate) use self::query::cmd_query;
pub(crate) use self::score_dms::cmd_score_dms;
pub(crate) use self::score_variants::cmd_score_variants;
pub(crate) use self::topo::cmd_topo;
pub(crate) use self::topo_train::cmd_extract_topo_train;
pub(crate) use self::vep_train::{
    cmd_extract_gemme34_sidecar, cmd_extract_vep_targets, cmd_extract_vep_train,
};

use crate::ProvenanceCliOpts;
use pvault_core::types::{DatasetProvenance, OwnedLicensePolicy, ProvenancePreset};
use pvault_query::service::{VaultCatalog, VaultGroup, VaultProvenancePolicy, VaultService};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::{VaultReader, discover_sibling_domain_vaults};
use std::sync::Arc;

pub(super) fn read_proc_status_rss_and_hwm_mib() -> (f64, f64) {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return (0.0, 0.0);
    };
    let mut rss = None;
    let mut hwm = None;
    for line in status.lines() {
        if rss.is_none()
            && let Some(rest) = line.strip_prefix("VmRSS:")
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<u64>()
        {
            rss = Some((kb as f64) / 1024.0);
        } else if hwm.is_none()
            && let Some(rest) = line.strip_prefix("VmHWM:")
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<u64>()
        {
            hwm = Some((kb as f64) / 1024.0);
        }
        if rss.is_some() && hwm.is_some() {
            break;
        }
    }
    (rss.unwrap_or(0.0), hwm.unwrap_or(0.0))
}

pub(super) fn read_proc_status_mib(field_prefix: &str) -> f64 {
    let (rss, hwm) = read_proc_status_rss_and_hwm_mib();
    match field_prefix {
        "VmRSS:" => rss,
        "VmHWM:" => hwm,
        _ => 0.0,
    }
}

pub(crate) fn open_companion_p3d(
    vault_path: &std::path::Path,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>> {
    if let Some(p3d_path) = explicit_p3d {
        let storage = LocalP3dMmapStorage::open(p3d_path)?;
        return Ok(Some(Arc::new(StructureVaultReader::open(storage)?)));
    }
    let Some(p3d_path) = pvault_storage::p3d::resolve_companion_p3d_path(vault_path, None) else {
        return Ok(None);
    };
    let storage = LocalP3dMmapStorage::open(&p3d_path)?;
    Ok(Some(Arc::new(StructureVaultReader::open(storage)?)))
}

pub(crate) fn open_vault_service(
    vault_path: &std::path::Path,
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<VaultService<LocalMmapStorage>> {
    if !vault_path.exists()
        && let Some(file_name) = vault_path.file_name().and_then(|s| s.to_str())
        && let Some((parent_name, tier)) =
            VaultService::<LocalMmapStorage>::parse_pfam_tier_vault_alias(file_name)
    {
        let parent_path = vault_path.with_file_name(parent_name);
        if parent_path.exists() {
            let storage = LocalMmapStorage::open(&parent_path)?;
            let reader = Arc::new(VaultReader::open(storage)?);
            let mut service = VaultService::new(Arc::clone(&reader)).with_pfam_tier(tier)?;
            if let Some(p3d) = open_companion_p3d(&parent_path, explicit_p3d)? {
                service = service.with_structure_vault(p3d);
            }
            let domain_vaults = discover_sibling_domain_vaults(&parent_path, &reader);
            service = service.with_domain_vaults(domain_vaults);
            return Ok(service);
        }
    }
    if vault_path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("p3d"))
    {
        let p3d_storage = LocalP3dMmapStorage::open(vault_path)?;
        let p3d_reader = Arc::new(StructureVaultReader::open(p3d_storage)?);
        let p1d_reader = Arc::clone(p3d_reader.companion_p1d());
        let domain_vaults = discover_sibling_domain_vaults(vault_path, &p1d_reader);
        return Ok(VaultService::new(p1d_reader)
            .with_structure_vault(p3d_reader)
            .with_domain_vaults(domain_vaults));
    }
    let storage = LocalMmapStorage::open(vault_path)?;
    let reader = Arc::new(VaultReader::open(storage)?);
    let mut service = VaultService::new(Arc::clone(&reader));
    if let Some(p3d) = open_companion_p3d(vault_path, explicit_p3d)? {
        service = service.with_structure_vault(p3d);
    }
    let domain_vaults = discover_sibling_domain_vaults(vault_path, &reader);
    service = service.with_domain_vaults(domain_vaults);
    Ok(service)
}

/// Opens a [`VaultService`] and resolves both canonical `PVVEP08` and `PVTOPO01` neural models via
/// fail-closed auto-discovery (`INV-VEP-TOPO-FAIL-CLOSED-1`).
pub(crate) fn open_vault_service_with_models(
    vault_path: &std::path::Path,
    overrides: crate::CliModelOverrides<'_>,
    vep_policy: pvault_query::service::VepLoadPolicy,
    topo_policy: pvault_query::service::TopoLoadPolicy,
) -> anyhow::Result<VaultService<LocalMmapStorage>> {
    let mut service = open_vault_service(vault_path, overrides.p3d)?;
    let vep_bundle = pvault_query::service::resolve_vep_bundle_for_vault_path(
        vault_path,
        overrides.vep_model,
        vep_policy,
    )?;
    let topo_bundle = pvault_query::service::resolve_topo_bundle_for_vault_path(
        vault_path,
        overrides.topo_model,
        topo_policy,
    )?;
    service = service
        .with_vep_bundle(vep_bundle)
        .with_topo_bundle(topo_bundle);
    Ok(service)
}

pub(crate) fn open_vault_services(
    vault_paths: &[std::path::PathBuf],
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<Vec<(String, VaultService<LocalMmapStorage>)>> {
    if vault_paths.is_empty() {
        anyhow::bail!("At least one --vault path is required");
    }
    let mut services = Vec::with_capacity(vault_paths.len());
    let mut shared_domain_vaults: Vec<Arc<VaultReader<LocalMmapStorage>>> = Vec::new();
    for p in vault_paths {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("vault.pvault")
            .to_owned();
        let svc = open_vault_service(p, explicit_p3d)?;
        if svc.reader().domain_sidecar().is_some()
            && !shared_domain_vaults
                .iter()
                .any(|existing| Arc::ptr_eq(existing, svc.reader()))
        {
            shared_domain_vaults.push(Arc::clone(svc.reader()));
        }
        for dv in svc.domain_vaults() {
            if !shared_domain_vaults
                .iter()
                .any(|existing| Arc::ptr_eq(existing, dv))
            {
                shared_domain_vaults.push(Arc::clone(dv));
            }
        }
        services.push((name, svc));
    }
    let reviewed_ref = VaultCatalog::select_reviewed_reference_vault_from_slice(
        services.iter().map(|(n, s)| (n.as_str(), s.reader())),
    );
    if !shared_domain_vaults.is_empty() || reviewed_ref.is_some() {
        services = services
            .into_iter()
            .map(|(name, svc)| {
                let svc = if shared_domain_vaults.is_empty() {
                    svc
                } else {
                    svc.with_domain_vaults(shared_domain_vaults.iter().cloned())
                };
                (
                    name,
                    svc.with_optional_reviewed_reference_vault(reviewed_ref.clone()),
                )
            })
            .collect();
    }
    Ok(services)
}

pub(crate) fn open_vault_group(
    vault_paths: &[std::path::PathBuf],
    explicit_p3d: Option<&std::path::Path>,
) -> anyhow::Result<VaultGroup<LocalMmapStorage>> {
    let services = open_vault_services(vault_paths, explicit_p3d)?;
    let label = if services.len() == 1 {
        services[0].0.clone()
    } else {
        services
            .iter()
            .map(|(n, _)| n.as_str())
            .collect::<Vec<_>>()
            .join(",")
    };
    Ok(VaultGroup::new(label, services)
        .with_provenance_policy(VaultProvenancePolicy::OmitWhenSingleVault))
}

pub(crate) fn build_provenance_from_cli(
    opts: &ProvenanceCliOpts,
    fallback_name: &str,
) -> anyhow::Result<DatasetProvenance> {
    let (inferred_preset, inferred_rel) = ProvenancePreset::infer_from_filename(fallback_name)
        .unwrap_or((ProvenancePreset::Custom, "1.0"));
    let preset = match opts.source_preset.as_deref() {
        Some(raw) => ProvenancePreset::parse_cli(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid --source-preset '{raw}' (expected pfam-a, uniref30, uniprot-swissprot, colabfold-envdb, wwpdb, afdb-v4, afdb-v6, or custom)"
            )
        })?,
        None => inferred_preset,
    };
    let release = opts
        .release
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(inferred_rel);
    let mut prov = DatasetProvenance::from_preset(preset, release);
    if let Some(ref url) = opts.source_url
        && !url.trim().is_empty()
    {
        url.trim().clone_into(&mut prov.source_url);
    }
    if let Some(ref lic) = opts.license {
        let lower = lic.trim().to_ascii_lowercase();
        prov.license_policy = match lower.as_str() {
            "cc0" | "cc0-1.0" | "cc0_1_0" | "public_domain" => {
                OwnedLicensePolicy::PublicDomainCc0 {
                    license_url: "https://creativecommons.org/publicdomain/zero/1.0/".to_owned(),
                }
            }
            "cc-by" | "cc-by-4" | "cc-by-4.0" | "cc_by_4" | "cc_by_4_0" => {
                OwnedLicensePolicy::AttributionCcBy4 {
                    license_url: "https://creativecommons.org/licenses/by/4.0/".to_owned(),
                    citation: opts
                        .citation
                        .clone()
                        .unwrap_or_else(|| prov.license_policy.as_borrowed().citation().to_owned()),
                    modification_notice:
                        "Indexed and rANS-delta encoded into .pvault/.p3d format by pvault."
                            .to_owned(),
                }
            }
            "cc-by-sa" | "cc-by-sa-4" | "cc-by-sa-4.0" | "cc_by_sa_4" | "cc_by_sa_4_0" => {
                OwnedLicensePolicy::ShareAlikeCcBySa4 {
                    license_url: "https://creativecommons.org/licenses/by-sa/4.0/".to_owned(),
                    citation: opts
                        .citation
                        .clone()
                        .unwrap_or_else(|| prov.license_policy.as_borrowed().citation().to_owned()),
                    modification_notice:
                        "Indexed and rANS-delta encoded into .pvault/.p3d format by pvault."
                            .to_owned(),
                }
            }
            "mit" | "apache-2.0" | "apache_2_0" | "permissive" => {
                OwnedLicensePolicy::PermissiveOpenSource {
                    spdx_id: lic.trim().to_uppercase(),
                    license_url: "https://opensource.org/licenses/Apache-2.0".to_owned(),
                }
            }
            "proprietary" | "custom" => OwnedLicensePolicy::ProprietaryCustomer {
                tenant_scope: "customer".to_owned(),
            },
            "non-commercial" | "non_commercial" | "cc-by-nc" | "cc-by-nc-sa"
            | "cc-by-nc-sa-4.0" => OwnedLicensePolicy::NonCommercialRestricted {
                spdx_id: "CC-BY-NC-SA-4.0".to_owned(),
                restriction_reason: "Non-commercial research use only".to_owned(),
            },
            _ => anyhow::bail!(
                "Invalid --license '{lic}' (expected cc0-1.0, cc-by-4.0, cc-by-sa-4.0, mit, apache-2.0, proprietary, or non-commercial)"
            ),
        };
    } else if let Some(ref cit) = opts.citation
        && let OwnedLicensePolicy::AttributionCcBy4 { citation, .. } = &mut prov.license_policy
    {
        cit.trim().clone_into(citation);
    }
    Ok(prov)
}
