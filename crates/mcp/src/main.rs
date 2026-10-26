//! Standalone JSON-RPC 2.0 Model Context Protocol (MCP) stdio server binary (`pvault-mcp`).

use pvault_mcp::McpServer;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use std::path::PathBuf;
use std::sync::Arc;

#[cfg(not(target_env = "msvc"))]
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

fn main() -> anyhow::Result<()> {
    let mut vault_path: Option<PathBuf> = None;
    let mut p3d_path: Option<PathBuf> = None;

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
            Some("-h" | "--help") => {
                println!("Usage: pvault-mcp --vault <PATH> [--p3d <PATH>]");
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

    let vault = vault_path
        .ok_or_else(|| anyhow::anyhow!("Usage: pvault-mcp --vault <PATH> [--p3d <PATH>]"))?;
    let storage = LocalMmapStorage::open(&vault)?;
    let reader = VaultReader::open(storage)?;
    let mut server = McpServer::new(reader);

    let resolved_p3d = p3d_path.or_else(|| {
        let candidate = vault.with_extension("p3d");
        candidate.exists().then_some(candidate)
    });
    if let Some(p3d) = resolved_p3d {
        let p3d_storage = LocalP3dMmapStorage::open(&p3d)?;
        let p3d_reader = Arc::new(StructureVaultReader::open(p3d_storage)?);
        server = server.with_structure_vault(p3d_reader);
    }

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    server.serve_stdio(stdin.lock(), stdout.lock())
}
