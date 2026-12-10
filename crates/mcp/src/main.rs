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

struct McpCliArgs {
    vault_path: PathBuf,
    p3d_path: Option<PathBuf>,
    vep_model: Option<PathBuf>,
    topo_model: Option<PathBuf>,
    allow_no_vep: bool,
    allow_no_topo: bool,
}

fn parse_mcp_cli_args() -> anyhow::Result<Option<McpCliArgs>> {
    let mut vault_path: Option<PathBuf> = None;
    let mut p3d_path: Option<PathBuf> = None;
    let mut vep_model: Option<PathBuf> = None;
    let mut topo_model: Option<PathBuf> = None;
    let mut allow_no_vep = false;
    let mut allow_no_topo = false;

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
            Some("--vep-model") => {
                vep_model =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        anyhow::anyhow!("Missing value for --vep-model")
                    })?));
            }
            Some("--topo-model") => {
                topo_model =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        anyhow::anyhow!("Missing value for --topo-model")
                    })?));
            }
            Some("--allow-no-vep") => allow_no_vep = true,
            Some("--allow-no-topo") => allow_no_topo = true,
            Some("-h" | "--help") => {
                println!(
                    "Usage: pvault-mcp --vault <PATH> [--p3d <PATH>] [--vep-model <PATH>] [--topo-model <PATH>] [--allow-no-vep] [--allow-no-topo]"
                );
                return Ok(None);
            }
            Some("-V" | "--version") => {
                println!("pvault-mcp {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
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

    let vault_path = vault_path
        .ok_or_else(|| anyhow::anyhow!("Usage: pvault-mcp --vault <PATH> [--p3d <PATH>]"))?;
    Ok(Some(McpCliArgs {
        vault_path,
        p3d_path,
        vep_model,
        topo_model,
        allow_no_vep,
        allow_no_topo,
    }))
}

fn main() -> anyhow::Result<()> {
    verify_host_cpu_features("pvault-mcp");
    let Some(cli) = parse_mcp_cli_args()? else {
        return Ok(());
    };
    let mut vault = cli.vault_path;
    let p3d_path = cli.p3d_path;
    let vep_model = cli.vep_model;
    let topo_model = cli.topo_model;
    let allow_no_vep = cli.allow_no_vep;
    let allow_no_topo = cli.allow_no_topo;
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
    if let Some(p3d) = resolved_p3d {
        let p3d_storage = LocalP3dMmapStorage::open(&p3d)?;
        let p3d_reader = Arc::new(StructureVaultReader::open(p3d_storage)?);
        server = server.with_structure_vault(p3d_reader);
    }
    let vep_policy = pvault_query::service::VepLoadPolicy::from_cli_and_env(allow_no_vep);
    let vep_bundle = pvault_query::service::resolve_vep_bundle_for_vault_path(
        &vault,
        vep_model.as_deref(),
        vep_policy,
    )?;
    let topo_policy = pvault_query::service::TopoLoadPolicy::from_cli_and_env(allow_no_topo);
    let topo_bundle = pvault_query::service::resolve_topo_bundle_for_vault_path(
        &vault,
        topo_model.as_deref(),
        topo_policy,
    )?;
    server = server
        .with_vep_bundle(vep_bundle)
        .with_topo_bundle(topo_bundle);

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    server.serve_stdio(stdin.lock(), stdout.lock())
}
