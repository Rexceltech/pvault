//! Agentic Model Context Protocol (MCP) Server for `pvault`.
//!
//! Architecture & Invariants:
//! 1. No MCP `tools/call` response may ever return unbounded raw sequence lists, full FASTA dumps, or raw 3D
//!    coordinate arrays exceeding **4096 bytes** (`MAX_MCP_RESPONSE_BYTES`) into the LLM context window.
//!    Static `tools/list` schema discovery is bounded by `MAX_MCP_TOOLS_LIST_BYTES` (`16,384` bytes).
//! 2. Multi-record queries return:
//!    - A lightweight `ResultSetHandleId` (backed by a bounded `ResultSetStore` of `RoaringBitmap`s,
//!      capped at `MAX_ACTIVE_HANDLES = 256` with FIFO eviction),
//!    - Aggregate statistical summaries (count, length histogram, taxonomy distribution, per-column
//!      Shannon entropy), and
//!    - Local file paths for materialized `.a3m` artifacts written to disk on demand.

pub mod compaction;
pub mod handle_store;
pub mod protocol;
pub mod tools;

pub use compaction::{MAX_MCP_RESPONSE_BYTES, MAX_MCP_TOOLS_LIST_BYTES, ToolEnvelopeMode};
pub use handle_store::{
    HandleStoreStats, MAX_ACTIVE_HANDLES, ResultSetEntry, ResultSetHandleId, ResultSetStore,
};
pub use protocol::{
    JsonRpcError, JsonRpcRequest, JsonRpcResponse, McpDispatchOutcome, McpProtocolVersion,
};
pub use pvault_query::service::StoredEnsemble3D;

use crate::protocol::list_tools_payload;
use pvault_core::types::{ByteBudget, ItemCountCeiling};
use pvault_query::dsl::{FieldPredicate, FilterExpr};
use pvault_query::reader::ClusterSelector;
use pvault_query::service::VaultService;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use roaring::RoaringBitmap;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::sync::Arc;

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

    /// Overrides the per-session `ResultSetStore` handle count and byte ceilings (`INV-MCP-DAU-MEM-BOUND`).
    #[must_use]
    pub fn with_handle_limits(
        mut self,
        max_handles: ItemCountCeiling,
        max_bytes: ByteBudget,
    ) -> Self {
        self.handles = ResultSetStore::with_limits(max_handles, max_bytes);
        self
    }

    /// Returns a snapshot of active `ResultSetHandleId` count and total byte usage in this session.
    #[inline]
    #[must_use]
    pub fn handle_store_stats(&self) -> HandleStoreStats {
        self.handles.stats()
    }

    /// Returns the configured default vault name.
    #[inline]
    #[must_use]
    pub fn default_vault_name(&self) -> &str {
        &self.default_vault_name
    }

    /// Returns a sorted, deduplicated list of registered canonical vault names (preferring bare stems
    /// over `.pvault` suffixed duplicates when both are registered).
    #[must_use]
    pub fn registered_vault_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .named_vaults
            .keys()
            .filter(|k| {
                if let Some(stem) = k.strip_suffix(".pvault") {
                    !self.named_vaults.contains_key(stem)
                } else {
                    true
                }
            })
            .cloned()
            .collect();
        if names.is_empty()
            || (self.default_vault_name != "default"
                && !names.iter().any(|n| {
                    n == &self.default_vault_name
                        || n.strip_suffix(".pvault") == Some(self.default_vault_name.as_str())
                }))
        {
            names.push(self.default_vault_name.clone());
        }
        names.sort();
        names.dedup();
        names
    }

    /// Returns the configured vault groups map.
    #[inline]
    #[must_use]
    pub const fn registered_vault_groups(&self) -> &HashMap<String, Vec<String>> {
        &self.vault_groups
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

    #[inline]
    pub(crate) fn is_default_vault_request(vault_name: Option<&str>) -> bool {
        vault_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_none_or(|s| s.eq_ignore_ascii_case("default"))
    }

    pub(crate) fn sorted_named_vault_candidates(&self) -> Vec<(String, VaultService<S>)> {
        let mut names = self.registered_vault_names();
        names.sort();
        names
            .into_iter()
            .filter_map(|name| self.resolve_single_named_vault(&name))
            .collect()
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
            let out = self.sorted_named_vault_candidates();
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

    /// Resolves a single concrete `(concrete_vault_name, VaultService<S>)`, automatically routing
    /// to the first registered vault with a `.pdom` domain sidecar when `vault_name` is omitted
    /// (`None` or `"default"`) and the default vault lacks `.pdom`.
    pub fn resolve_domain_capable_vault(
        &self,
        vault_name: Option<&str>,
    ) -> anyhow::Result<(String, VaultService<S>)> {
        let (primary_name, primary_svc) = self.resolve_primary_vault(vault_name)?;
        if Self::is_default_vault_request(vault_name)
            && primary_svc.reader().domain_sidecar().is_none()
        {
            for (cand_name, cand_svc) in self.sorted_named_vault_candidates() {
                if cand_svc.reader().domain_sidecar().is_some() {
                    return Ok((cand_name, cand_svc));
                }
            }
        }
        Ok((primary_name, primary_svc))
    }

    /// Resolves a single concrete `(concrete_vault_name, VaultService<S>)`, automatically routing
    /// to a registered vault when `vault_name` is omitted (`None` or `"default"`) and:
    /// - `family_name` is provided and resolves in a registered vault (e.g. `pfam_a`) when absent in default, or
    /// - `where_clause` references a `@h_xxxx` handle owned by a registered vault or a `family` / `tier` predicate
    ///   supported by a registered vault when unsupported by the default vault.
    pub fn resolve_smart_primary_vault(
        &self,
        vault_name: Option<&str>,
        family_name: Option<&str>,
        where_clause: Option<&str>,
    ) -> anyhow::Result<(String, VaultService<S>)> {
        let resolved_targets = self.resolve_vault_targets(vault_name)?.targets;
        let is_default_req = Self::is_default_vault_request(vault_name);
        let (primary_name, primary_svc) = self.resolve_primary_vault(vault_name)?;
        if !is_default_req && resolved_targets.len() <= 1 {
            return Ok((primary_name, primary_svc));
        }

        let candidates: Vec<(String, VaultService<S>)> = if resolved_targets.len() > 1 {
            resolved_targets
        } else {
            self.sorted_named_vault_candidates()
        };

        if let Some(fam) = family_name.map(str::trim).filter(|s| !s.is_empty())
            && primary_svc
                .reader()
                .resolve_cluster(ClusterSelector::ByFamily(fam))
                .is_err()
        {
            for (cand_name, cand_svc) in &candidates {
                if cand_svc
                    .reader()
                    .resolve_cluster(ClusterSelector::ByFamily(fam))
                    .is_ok()
                {
                    return Ok((cand_name.clone(), cand_svc.clone()));
                }
            }
        }

        if let Some(w_str) = where_clause.map(str::trim).filter(|s| !s.is_empty())
            && let Ok(expr) = FilterExpr::parse(w_str)
        {
            if let Some(handle_vault) = self.find_handle_vault_in_expr(&expr)
                && handle_vault != primary_name
                && let Some(resolved) = self.resolve_single_named_vault(&handle_vault)
            {
                return Ok(resolved);
            }
            if Self::expr_has_tier_pred(&expr) && primary_svc.reader().domain_sidecar().is_none() {
                for (cand_name, cand_svc) in &candidates {
                    if cand_svc.reader().domain_sidecar().is_some() {
                        return Ok((cand_name.clone(), cand_svc.clone()));
                    }
                }
            }
            if let Some(fam_pred) = Self::first_family_pred(&expr)
                && let Ok(primary_bm) = primary_svc.evaluate_filter_expr(&fam_pred)
                && primary_bm.is_empty()
            {
                for (cand_name, cand_svc) in &candidates {
                    if cand_svc
                        .evaluate_filter_expr(&fam_pred)
                        .is_ok_and(|bm| !bm.is_empty())
                    {
                        return Ok((cand_name.clone(), cand_svc.clone()));
                    }
                }
            }
        }

        Ok((primary_name, primary_svc))
    }

    pub(crate) fn find_handle_vault_in_expr(&self, expr: &FilterExpr) -> Option<String> {
        match expr {
            FilterExpr::Handle(raw) => self
                .handles
                .get_by_str(raw)
                .map(|entry| entry.vault_name.clone()),
            FilterExpr::ClustersOf(inner) | FilterExpr::Not(inner) => {
                self.find_handle_vault_in_expr(inner)
            }
            FilterExpr::And(children) | FilterExpr::Or(children) => children
                .iter()
                .find_map(|c| self.find_handle_vault_in_expr(c)),
            FilterExpr::All | FilterExpr::Empty | FilterExpr::Pred(_) | FilterExpr::Bitmap(_) => {
                None
            }
        }
    }

    fn expr_has_tier_pred(expr: &FilterExpr) -> bool {
        match expr {
            FilterExpr::Pred(FieldPredicate::Tier { .. }) => true,
            FilterExpr::ClustersOf(inner) | FilterExpr::Not(inner) => {
                Self::expr_has_tier_pred(inner)
            }
            FilterExpr::And(children) | FilterExpr::Or(children) => {
                children.iter().any(Self::expr_has_tier_pred)
            }
            _ => false,
        }
    }

    fn first_family_pred(expr: &FilterExpr) -> Option<FilterExpr> {
        match expr {
            FilterExpr::Pred(p @ (FieldPredicate::FamilyName(_) | FieldPredicate::FamilyId(_))) => {
                Some(FilterExpr::Pred(p.clone()))
            }
            FilterExpr::ClustersOf(inner) | FilterExpr::Not(inner) => {
                Self::first_family_pred(inner)
            }
            FilterExpr::And(children) | FilterExpr::Or(children) => {
                children.iter().find_map(Self::first_family_pred)
            }
            _ => None,
        }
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
    /// from request-response frames (`McpDispatchOutcome::Response(String)`).
    pub fn dispatch_jsonrpc(&mut self, req: JsonRpcRequest) -> anyhow::Result<McpDispatchOutcome> {
        if req.is_notification() {
            return Ok(McpDispatchOutcome::NotificationAccepted);
        }
        let resp_str = self.handle_jsonrpc(req)?;
        Ok(McpDispatchOutcome::Response(resp_str))
    }

    fn handle_tools_call(&mut self, id: Value, params: &Value) -> anyhow::Result<String> {
        let tool_name = params
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));

        match self.call_tool(tool_name, &args) {
            Ok(tool_payload) => compaction::fit_tool_call_response(id, tool_payload),
            Err(e) => {
                let err_resp = JsonRpcResponse {
                    jsonrpc: "2.0".to_string(),
                    id,
                    result: None,
                    error: Some(JsonRpcError {
                        code: -32000,
                        message: e.to_string(),
                    }),
                };
                compaction::enforce_frame_budget(err_resp, MAX_MCP_RESPONSE_BYTES)
            }
        }
    }

    /// Dispatches a JSON-RPC 2.0 request, enforcing `< MAX_MCP_RESPONSE_BYTES` (`4096 B`) on `tools/call`
    /// and `< MAX_MCP_TOOLS_LIST_BYTES` (`16384 B`) on static `tools/list` schema discovery.
    pub fn handle_jsonrpc(&mut self, req: JsonRpcRequest) -> anyhow::Result<String> {
        match req.method.as_str() {
            "initialize" => {
                let negotiated = McpProtocolVersion::negotiate(
                    req.params.get("protocolVersion").and_then(Value::as_str),
                );
                let resp = JsonRpcResponse {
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
                };
                compaction::enforce_frame_budget(resp, MAX_MCP_RESPONSE_BYTES)
            }
            "ping" => {
                let resp = JsonRpcResponse {
                    jsonrpc: "2.0".to_string(),
                    id: req.id,
                    result: Some(json!({})),
                    error: None,
                };
                compaction::enforce_frame_budget(resp, MAX_MCP_RESPONSE_BYTES)
            }
            "tools/list" => {
                let resp = JsonRpcResponse {
                    jsonrpc: "2.0".to_string(),
                    id: req.id,
                    result: Some(list_tools_payload()),
                    error: None,
                };
                compaction::enforce_frame_budget(resp, MAX_MCP_TOOLS_LIST_BYTES)
            }
            "tools/call" => self.handle_tools_call(req.id, &req.params),
            other => {
                let resp = JsonRpcResponse {
                    jsonrpc: "2.0".to_string(),
                    id: req.id,
                    result: None,
                    error: Some(JsonRpcError {
                        code: -32601,
                        message: format!("Unsupported MCP method: {other}"),
                    }),
                };
                compaction::enforce_frame_budget(resp, MAX_MCP_RESPONSE_BYTES)
            }
        }
    }

    /// Executes one of the 8 consolidated `pvault_*` MCP tools (`INV-MCP-SURFACE-8`).
    pub fn call_tool(&mut self, name: &str, args: &Value) -> anyhow::Result<Value> {
        match name {
            "pvault_vault_overview" => self.tool_vault_overview(args),
            "pvault_lookup_accession" => self.tool_lookup_accession(args),
            "pvault_filter_metadata" => self.tool_filter_metadata(args),
            "pvault_search_homologs" => self.tool_search_homologs(args),
            "pvault_inspect_cluster" => self.tool_inspect_cluster(args),
            "pvault_measure_3d_geometry" => self.tool_measure_3d_geometry(args),
            "pvault_materialize_msa" => self.tool_materialize_msa(args),
            "pvault_evaluate_construct" => self.tool_evaluate_construct(args),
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
