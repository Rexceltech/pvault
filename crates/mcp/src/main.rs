//! Standalone JSON-RPC 2.0 Model Context Protocol (MCP) stdio server binary (`pvault-mcp`).

use pvault_mcp::McpServer;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use pvault_storage::runtime::verify_host_cpu_features;
use std::path::PathBuf;
use std::sync::Arc;

#[cfg(not(target_env = "msvc"))]
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

fn main() -> anyhow::Result<()> {
    verify_host_cpu_features("pvault-mcp");
    let mut vault_path: Option<PathBuf> = None;
    let mut p3d_path: Option<PathBuf> = None;
    let mut mpnn_dir: Option<PathBuf> = None;
    let mut allow_no_mpnn = false;

    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-v" | "--vault") => {
                vault_path =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        anyhow::anyhow!("Missing value for --vault")
                    })?));
            }
            Some("--p3d") => {
                p3d_path = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| anyhow::anyhow!("Missing value for --p3d"))?,
                ));
            }
            Some("--mpnn-dir") => {
                mpnn_dir =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        anyhow::anyhow!("Missing value for --mpnn-dir")
                    })?));
            }
            Some("--allow-no-mpnn") => {
                allow_no_mpnn = true;
            }
            Some("-h" | "--help") => {
                println!(
                    "Usage: pvault-mcp --vault <PATH> [--p3d <PATH>] [--mpnn-dir <DIR>] [--allow-no-mpnn]"
                );
                return Ok(());
            }
            Some("-V" | "--version") => {
                println!("pvault-mcp {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            _ => {
                if vault_path.is_none() {
                    vault_path = Some(PathBuf::from(arg));
                } else {
                    anyhow::bail!("Unexpected argument: {}", arg.to_string_lossy());
                }
            }
        }
    }

    let mut vault = vault_path
        .ok_or_else(|| anyhow::anyhow!("Usage: pvault-mcp --vault <PATH> [--p3d <PATH>]"))?;
    let mut default_vault_alias: Option<String> = None;
    if !vault.exists()
        && let Some(file_name) = vault.file_name().and_then(|s| s.to_str())
        && let Some((parent_name, _tier)) =
            pvault_query::service::VaultService::<LocalMmapStorage>::parse_pfam_tier_vault_alias(
                file_name,
            )
    {
        let parent_path = vault.with_file_name(parent_name);
        if parent_path.exists() {
            default_vault_alias = Some(file_name.to_owned());
            vault = parent_path;
        }
    }
    let default_vault_alias = default_vault_alias.or_else(|| {
        pvault_audit::VaultLabel::from_path(&vault).map(pvault_audit::VaultLabel::into_string)
    });
    let storage = LocalMmapStorage::open(&vault)?;
    let reader = VaultReader::open(storage)?;
    let mut server = McpServer::new(reader);
    if let Some(alias) = default_vault_alias {
        server = server.with_default_vault_name(alias);
    }

    let resolved_p3d =
        p3d_path.or_else(|| pvault_storage::p3d::resolve_companion_p3d_path(&vault, None));
    let has_3d = resolved_p3d.is_some();
    if let Some(p3d) = resolved_p3d {
        let p3d_storage = LocalP3dMmapStorage::open(&p3d)?;
        let p3d_reader = Arc::new(StructureVaultReader::open(p3d_storage)?);
        server = server.with_structure_vault(p3d_reader);
    }
    let mpnn_policy = pvault_query::service::MpnnLoadPolicy::from_cli_and_env(allow_no_mpnn);
    let mpnn_bundle = pvault_query::service::resolve_mpnn_bundle_for_vault_path(
        &vault,
        mpnn_dir.as_deref(),
        mpnn_policy,
        pvault_query::service::Mpnn3dSourcePresence::from_bool(has_3d),
    )?;
    server = server.with_mpnn_bundle(mpnn_bundle);

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    server.serve_stdio(stdin.lock(), stdout.lock())
}
