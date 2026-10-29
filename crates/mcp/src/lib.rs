//! Agentic Model Context Protocol (MCP) Server for `pvault`.
//!
//! Architecture & Invariants://! 1. No MCP tool call may ever return unbounded raw sequence lists, full FASTA dumps, or raw 3D
//!    coordinate arrays exceeding **4096 bytes** (`MAX_MCP_RESPONSE_BYTES`) into the LLM context window.
//! 2. Multi-record queries return:
//!    - A lightweight `ResultSetHandleId` (backed by a bounded `ResultSetStore` of `RoaringBitmap`s,
//!      capped at `MAX_ACTIVE_HANDLES = 256` with FIFO eviction),
//!    - Aggregate statistical summaries (count, length histogram, taxonomy distribution, per-column
//!      Shannon entropy), and
//!    - Local file paths for materialized `.a3m` artifacts written to disk on demand.

pub mod handle_store;
pub mod protocol;
pub mod tools;

pub use handle_store::{MAX_ACTIVE_HANDLES, ResultSetEntry, ResultSetHandleId, ResultSetStore};
pub use protocol::{
    JsonRpcError, JsonRpcRequest, JsonRpcResponse, McpDispatchOutcome, McpProtocolVersion,
};
pub use pvault_query::service::StoredEnsemble3D;

use crate::protocol::list_tools_payload;
use pvault_query::service::VaultService;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use roaring::RoaringBitmap;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::sync::Arc;

/// Hard upper bound on any serialized MCP JSON-RPC response.
pub const MAX_MCP_RESPONSE_BYTES: usize = 4096;

/// Callback invoked when `pvault_materialize_msa` or `pvault_synthesize_multimer_msa` omits `output_path`
/// over remote Streamable HTTP MCP, returning a downloadable relative URL (`/result/download/{ticket_id}`).
pub type ArtifactUrlSink = Arc<dyn Fn(Vec<u8>) -> String + Send + Sync>;

/// Stateful MCP Server wrapping an `Arc<VaultReader<S>>` (`VaultService<S>`), optional named vaults,
/// and bounded `ResultSetStore`.
pub struct McpServer<S: VaultStorage> {
    pub reader: Arc<VaultReader<S>>,
    pub(crate) default_vault_name: String,
    pub(crate) p3d_reader: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
    pub(crate) p3d_join_cache: Arc<std::sync::OnceLock<pvault_query::service::P3dJoinIndex>>,
    pub(crate) named_vaults: HashMap<String, VaultService<S>>,
    pub(crate) vault_groups: HashMap<String, Vec<String>>,
    pub(crate) artifact_sink: Option<ArtifactUrlSink>,
    pub(crate) handles: ResultSetStore,
}

impl<S: VaultStorage> McpServer<S> {
    /// Creates a new `McpServer` backed by `VaultReader<S>`.
    #[must_use]
    pub fn new(reader: VaultReader<S>) -> Self {
        Self::with_shared(Arc::new(reader))
    }

    /// Creates a new `McpServer` backed by a shared `Arc<VaultReader<S>>`.
    #[must_use]
    pub fn with_shared(reader: Arc<VaultReader<S>>) -> Self {
        Self {
            reader,
            default_vault_name: "default".to_owned(),
            p3d_reader: None,
            p3d_join_cache: Arc::new(std::sync::OnceLock::new()),
            named_vaults: HashMap::new(),
            vault_groups: HashMap::new(),
            artifact_sink: None,
            handles: ResultSetStore::new(),
        }
    }

    /// Sets the active default vault or group identifier (`None` or `"default"` routes to this identifier).
    #[must_use]
    pub fn with_default_vault_name(mut self, name: impl Into<String>) -> Self {
        let raw = name.into();
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            trimmed.clone_into(&mut self.default_vault_name);
        }
        self
    }

    /// Attaches an optional companion `.p3d` `StructureVaultReader`.
    #[must_use]
    pub fn with_structure_vault(
        mut self,
        p3d_reader: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    ) -> Self {
        self.p3d_reader = Some(p3d_reader);
        self.p3d_join_cache = Arc::new(std::sync::OnceLock::new());
        self
    }

    /// Registers an additional named vault (multi-vault routing).
    #[must_use]
    pub fn with_named_vault(mut self, name: impl Into<String>, svc: VaultService<S>) -> Self {
        self.named_vaults.insert(name.into(), svc);
        self
    }

    /// Registers a named vault grouping (`<group_name> -> Vec<member_vault_name>`).
    #[must_use]
    pub fn with_vault_group(mut self, group_name: impl Into<String>, members: Vec<String>) -> Self {
        if !members.is_empty() {
            self.vault_groups.insert(group_name.into(), members);
        }
        self
    }

    /// Attaches an artifact download sink for remote HTTP MCP clients that omit `output_path`.
    #[must_use]
    pub fn with_artifact_sink(mut self, sink: ArtifactUrlSink) -> Self {
        self.artifact_sink = Some(sink);
        self
    }

    /// Returns a canonical [`VaultService`] handle over the default `VaultReader<S>` and optional `.p3d` vault.
    #[inline]
    #[must_use]
    pub fn service(&self) -> VaultService<S> {
        let mut svc = VaultService::new(Arc::clone(&self.reader))
            .with_shared_join_cache(Arc::clone(&self.p3d_join_cache));
        if let Some(ref p3d) = self.p3d_reader {
            svc = svc.with_structure_vault(Arc::clone(p3d));
        }
        svc
    }

    fn resolve_single_named_vault(&self, raw_name: &str) -> Option<(String, VaultService<S>)> {
        let name = raw_name.trim();
        if let Some(svc) = self.named_vaults.get(name) {
            return Some((name.to_owned(), svc.clone()));
        }
        if !name.ends_with(".pvault") {
            let with_ext = format!("{name}.pvault");
            if let Some(svc) = self.named_vaults.get(&with_ext) {
                return Some((with_ext, svc.clone()));
            }
        }
        if let Some((parent_vault, tier)) = VaultService::<S>::parse_pfam_tier_vault_alias(name) {
            let base_svc = self
                .named_vaults
                .get(parent_vault)
                .or_else(|| self.named_vaults.get("pfam_a"))
                .cloned()
                .or_else(|| {
                    (self.default_vault_name == parent_vault
                        || self.default_vault_name == "pfam_a"
                        || self.reader.domain_sidecar().is_some())
                    .then(|| self.service())
                })?;
            if let Ok(tiered) = base_svc.with_pfam_tier(tier) {
                return Some((name.to_owned(), tiered));
            }
        }
        None
    }

    /// Resolves `vault_name` (`None`, `"default"`, concrete vault, group name, `"all"`, or `"v1,v2"`)
    /// into [`pvault_query::service::ResolvedVaultTargets`].
    pub fn resolve_vault_targets(
        &self,
        vault_name: Option<&str>,
    ) -> anyhow::Result<pvault_query::service::ResolvedVaultTargets<S>> {
        let effective = match vault_name.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("default") => self.default_vault_name.as_str(),
            Some(explicit) => explicit,
        };

        if effective == "default" && !self.named_vaults.contains_key("default") {
            return Ok(pvault_query::service::ResolvedVaultTargets {
                target_label: "default".to_owned(),
                targets: vec![("default".to_owned(), self.service())],
            });
        }

        // 1. Concrete single vault match
        if let Some((canonical, svc)) = self.resolve_single_named_vault(effective) {
            return Ok(pvault_query::service::ResolvedVaultTargets {
                target_label: canonical.clone(),
                targets: vec![(canonical, svc)],
            });
        }

        // 2. Configured group name match
        if let Some(members) = self.vault_groups.get(effective) {
            let mut out = Vec::with_capacity(members.len());
            for m in members {
                if let Some(pair) = self.resolve_single_named_vault(m) {
                    out.push(pair);
                }
            }
            if !out.is_empty() {
                return Ok(pvault_query::service::ResolvedVaultTargets {
                    target_label: effective.to_owned(),
                    targets: out,
                });
            }
        }

        // 3. Built-in `"all"` / `"*"` wildcard across all registered named vaults
        if (effective.eq_ignore_ascii_case("all") || effective == "*")
            && !self.named_vaults.is_empty()
        {
            let mut keys: Vec<&String> = self.named_vaults.keys().collect();
            keys.sort();
            let out: Vec<(String, VaultService<S>)> = keys
                .into_iter()
                .filter_map(|k| self.named_vaults.get(k).cloned().map(|s| (k.clone(), s)))
                .collect();
            return Ok(pvault_query::service::ResolvedVaultTargets {
                target_label: "all".to_owned(),
                targets: out,
            });
        }

        // 4. Comma-separated ad-hoc list `"v1,v2"`
        if effective.contains(',') {
            let mut out = Vec::new();
            for token in effective.split(',') {
                let t = token.trim();
                if t.is_empty() {
                    anyhow::bail!(
                        "Unknown vault '{effective}' (empty token in comma-separated list)"
                    );
                }
                let Some((canonical, svc)) = self.resolve_single_named_vault(t) else {
                    anyhow::bail!("Unknown vault '{t}'");
                };
                if !out.iter().any(|(existing, _)| existing == &canonical) {
                    out.push((canonical, svc));
                }
            }
            if !out.is_empty() {
                return Ok(pvault_query::service::ResolvedVaultTargets {
                    target_label: effective.to_owned(),
                    targets: out,
                });
            }
        }

        anyhow::bail!("Unknown vault '{effective}'")
    }

    /// Resolves a single concrete `(concrete_vault_name, VaultService<S>)` for stateful single-vault
    /// MCP tools (`INV-SINGLE-VAULT-BITMAP`). When `vault_name` refers to a group, selects the group's
    /// primary (first) member `.pvault` and attaches the remaining members as `env_vaults`.
    pub fn resolve_primary_vault(
        &self,
        vault_name: Option<&str>,
    ) -> anyhow::Result<(String, VaultService<S>)> {
        let mut targets = self.resolve_vault_targets(vault_name)?.targets;
        if targets.is_empty() {
            anyhow::bail!("No target vault resolved");
        }
        let (primary_name, mut primary_svc) = targets.remove(0);
        if !targets.is_empty() {
            let env_readers: Vec<Arc<VaultReader<S>>> = targets
                .into_iter()
                .map(|(_, s)| Arc::clone(s.reader()))
                .collect();
            primary_svc = primary_svc.with_env_vaults(env_readers);
        }
        Ok((primary_name, primary_svc))
    }

    /// Resolves a [`VaultService`] by optional vault name (`None` or `"default"` returns `self.service()`).
    pub fn service_for_vault(&self, vault_name: Option<&str>) -> anyhow::Result<VaultService<S>> {
        Ok(self.resolve_primary_vault(vault_name)?.1)
    }

    /// Allocates and stores a bounded `ResultSetEntry` tagged with `vault_name`.
    pub(crate) fn store_handle_for_vault(
        &mut self,
        reader: &VaultReader<S>,
        vault_name: Option<&str>,
        seq_bitmap: RoaringBitmap,
    ) -> ResultSetEntry {
        let vname = vault_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default")
            .to_string();
        self.handles
            .insert_from_sequences_for_vault(&vname, reader, seq_bitmap)
    }

    /// Dispatches a JSON-RPC 2.0 frame, discriminating notifications (`McpDispatchOutcome::NotificationAccepted`)
    /// from request-response frames (`McpDispatchOutcome::Response(String)` `< 4096` bytes).
    pub fn dispatch_jsonrpc(&mut self, req: JsonRpcRequest) -> anyhow::Result<McpDispatchOutcome> {
        if req.is_notification() {
            return Ok(McpDispatchOutcome::NotificationAccepted);
        }
        let resp_str = self.handle_jsonrpc(req)?;
        Ok(McpDispatchOutcome::Response(resp_str))
    }

    /// Dispatches a JSON-RPC 2.0 request and enforces the hard `< 4096 bytes` serialized payload gate.
    #[expect(
        clippy::too_many_lines,
        reason = "JSON-RPC method router with hard 4096-byte payload truncation gate"
    )]
    pub fn handle_jsonrpc(&mut self, req: JsonRpcRequest) -> anyhow::Result<String> {
        let resp = match req.method.as_str() {
            "initialize" => {
                let negotiated = McpProtocolVersion::negotiate(
                    req.params.get("protocolVersion").and_then(Value::as_str),
                );
                JsonRpcResponse {
                    jsonrpc: "2.0".to_string(),
                    id: req.id,
                    result: Some(json!({
                        "protocolVersion": negotiated.as_str(),
                        "serverInfo": {
                            "name": "pvault-mcp",
                            "version": env!("CARGO_PKG_VERSION"),
                        },
                        "capabilities": {
                            "tools": {}
                        }
                    })),
                    error: None,
                }
            }
            "ping" => JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id: req.id,
                result: Some(json!({})),
                error: None,
            },
            "tools/list" => JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id: req.id,
                result: Some(list_tools_payload()),
                error: None,
            },
            "tools/call" => {
                let tool_name = req
                    .params
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let args = req
                    .params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));

                match self.call_tool(tool_name, &args) {
                    Ok(tool_payload) => JsonRpcResponse {
                        jsonrpc: "2.0".to_string(),
                        id: req.id,
                        result: Some(json!({
                            "content": [{
                                "type": "text",
                                "text": serde_json::to_string(&tool_payload)?
                            }],
                            "structuredContent": tool_payload,
                            "isError": false
                        })),
                        error: None,
                    },
                    Err(e) => JsonRpcResponse {
                        jsonrpc: "2.0".to_string(),
                        id: req.id,
                        result: None,
                        error: Some(JsonRpcError {
                            code: -32000,
                            message: e.to_string(),
                        }),
                    },
                }
            }
            other => JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id: req.id,
                result: None,
                error: Some(JsonRpcError {
                    code: -32601,
                    message: format!("Unsupported MCP method: {other}"),
                }),
            },
        };

        let serialized = serde_json::to_string(&resp)?;
        if serialized.len() >= MAX_MCP_RESPONSE_BYTES {
            let truncated_resp = JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id: resp.id,
                result: Some(json!({
                    "content": [{
                        "type": "text",
                        "text": format!(
                            "Response payload ({} bytes) exceeded MAX_MCP_RESPONSE_BYTES ({MAX_MCP_RESPONSE_BYTES}); use a narrower limit or pvault_materialize_msa.",
                            serialized.len()
                        )
                    }],
                    "structuredContent": {
                        "truncated": true,
                        "original_bytes": serialized.len(),
                        "max_bytes": MAX_MCP_RESPONSE_BYTES
                    },
                    "isError": false
                })),
                error: None,
            };
            return Ok(serde_json::to_string(&truncated_resp)?);
        }
        Ok(serialized)
    }

    /// Executes one of the 11 `pvault_*` MCP tools.
    pub fn call_tool(&mut self, name: &str, args: &Value) -> anyhow::Result<Value> {
        match name {
            "pvault_vault_overview" => self.tool_vault_overview(args),
            "pvault_filter_metadata" => self.tool_filter_metadata(args),
            "pvault_lookup_accession" => self.tool_lookup_accession(args),
            "pvault_search_motif_or_homologs" => self.tool_search_motif_or_homologs(args),
            "pvault_inspect_cluster" => self.tool_inspect_cluster(args),
            "pvault_measure_3d_geometry" => self.tool_measure_3d_geometry(args),
            "pvault_materialize_msa" => self.tool_materialize_msa(args),
            "pvault_synthesize_multimer_msa" => self.tool_synthesize_multimer_msa(args),
            "pvault_evaluate_construct_violations" => self.tool_evaluate_construct_violations(args),
            "pvault_compute_epistatic_rescue" => self.tool_compute_epistatic_rescue(args),
            "pvault_slice_phylogenetic_subclade" => self.tool_slice_phylogenetic_subclade(args),
            _ => anyhow::bail!("Unknown tool: {name}"),
        }
    }

    /// Runs the JSON-RPC 2.0 MCP server loop over `BufRead` (stdin) and `Write` (stdout).
    pub fn serve_stdio<R: BufRead, W: Write>(
        &mut self,
        reader: R,
        mut writer: W,
    ) -> anyhow::Result<()> {
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let req: JsonRpcRequest = serde_json::from_str(&line)?;
            if let McpDispatchOutcome::Response(resp_json) = self.dispatch_jsonrpc(req)? {
                writeln!(writer, "{resp_json}")?;
                writer.flush()?;
            }
        }
        Ok(())
    }
}
