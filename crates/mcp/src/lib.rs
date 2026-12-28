//! Agentic Model Context Protocol (MCP) Server for `pvault`.
//!
//! Architecture & Invariants:
//! 1. No MCP `tools/call` response may ever return unbounded raw sequence lists, full FASTA dumps, or raw 3D
//!    coordinate arrays exceeding **16,384 bytes** (`MAX_MCP_RESPONSE_BYTES`) into the LLM context window.
//!    Static `tools/list` schema discovery is bounded by `MAX_MCP_TOOLS_LIST_BYTES` (`16,384` bytes).
//! 2. Multi-record queries return:
//!    - A lightweight `ResultSetHandleId` (backed by a bounded `ResultSetStore` of `RoaringBitmap`s,
//!      capped at `MAX_ACTIVE_HANDLES = 256` with FIFO eviction),
//!    - Aggregate statistical summaries (count, length histogram, taxonomy distribution, per-column
//!      Shannon entropy), and
//!    - Local file paths for materialized `.a3m` artifacts written to disk on demand.

pub mod compaction;
pub mod handle_store;
pub mod prompts;
pub mod protocol;
pub mod resources;
pub mod tools;

pub use compaction::{
    MAX_MCP_AUDIT_RESOURCE_BYTES, MAX_MCP_AUDIT_SUMMARY_BYTES, MAX_MCP_CONSTRUCT_AUDIT_BYTES,
    MAX_MCP_RESPONSE_BYTES, MAX_MCP_TOOLS_LIST_BYTES, ToolEnvelopeMode,
};
pub use handle_store::{
    AuditHandlePolicy, AuditReportHandleId, AuditReportStore, DualHandleInsert, HandleStoreStats,
    MAX_ACTIVE_ARTIFACT_HANDLES, MAX_ACTIVE_AUDIT_HANDLES, MAX_ACTIVE_HANDLES,
    MAX_TOTAL_ARTIFACT_HANDLE_BYTES, MAX_TOTAL_AUDIT_HANDLE_BYTES, ResultSetBinding,
    ResultSetEntry, ResultSetHandleId, ResultSetStore, StoredAuditReport, StoredTextArtifact,
    StructureHandleBinding, TextArtifactHandleId, TextArtifactStore, VaultSeqHandleBinding,
};
pub use prompts::{
    MAX_MCP_PROMPT_RESPONSE_BYTES, McpPromptId, PromptGetError, get_prompt_payload,
    list_prompts_payload,
};
pub use protocol::{
    JsonRpcError, JsonRpcRequest, JsonRpcResponse, McpDispatchOutcome, McpProtocolVersion,
    McpTransportKind, list_tools_payload, list_tools_payload_for_transport,
};
pub use pvault_query::service::StoredEnsemble3D;

use crate::protocol::{
    list_resource_templates_payload, list_resources_payload, read_resource_payload,
};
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

/// Compact metadata receipt returned by a remote HTTP [`ArtifactUrlSink`] after persisting a
/// spilled MCP artifact (`INV-CF-MCP-ARTIFACT-SPLIT-3`, `INV-MCP-ARTIFACT-TTL-4`,
/// `INV-MCP-ARTIFACT-RECEIPT-PARITY-5`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SunkArtifactReceipt {
    /// Relative (`/result/download/mcp_...`) or absolute HTTP(S) download URL.
    #[serde(rename = "download_url")]
    pub url: String,
    /// Configured wall-clock time-to-live in whole seconds when enforced by the backing store.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl_seconds: Option<u64>,
    /// RFC-3339 UTC expiration timestamp (`YYYY-MM-DDTHH:MM:SSZ`) when enforced by the backing store.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
}

impl SunkArtifactReceipt {
    /// Constructs a receipt carrying only a download URL (omitting optional TTL/expiry metadata).
    #[must_use]
    pub fn from_url(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            ttl_seconds: None,
            expires_at: None,
        }
    }

    /// Constructs a receipt carrying a download URL together with its wall-clock TTL and RFC-3339
    /// UTC expiry timestamp.
    #[must_use]
    pub fn with_ttl(
        url: impl Into<String>,
        ttl_seconds: u64,
        expires_at: impl Into<String>,
    ) -> Self {
        Self {
            url: url.into(),
            ttl_seconds: Some(ttl_seconds),
            expires_at: Some(expires_at.into()),
        }
    }

    /// Qualifies a relative `/...` URL with `base_origin` when provided.
    #[must_use]
    pub fn with_resolved_origin(mut self, base_origin: Option<&str>) -> Self {
        if let Some(origin) = base_origin
            && self.url.starts_with('/')
        {
            self.url = format!("{origin}{}", self.url);
        }
        self
    }
}

/// Callback invoked when an MCP tool sinks a downloadable artifact over remote Streamable HTTP MCP,
/// returning `Some(SunkArtifactReceipt)` on success or `None` when persistence fails closed.
pub type ArtifactUrlSink = Arc<dyn Fn(Vec<u8>) -> Option<SunkArtifactReceipt> + Send + Sync>;

/// Closed domain ADT separating local `stdio` filesystem exports from remote Streamable HTTP MCP
/// artifact downloads (`INV-MCP-REMOTE-ARTIFACT-ISOLATION-1`).
pub enum ArtifactTransport {
    /// Local `stdio` transport: client-supplied `output_path` writes directly to the local host.
    LocalFilesystem,
    /// Remote HTTP transport: client-supplied `output_path` is fail-closed rejected (`0` server-host
    /// writes), while omitted `output_path` sinks bytes via `sink` and upgrades relative `/...` URLs
    /// with validated `base_origin` when available.
    RemoteHttpSink {
        sink: ArtifactUrlSink,
        base_origin: Option<String>,
    },
}

/// Closed 1-byte reason explaining why a session `@h_xxxx` result-set handle was not minted
/// (`Option<HandleOmittedReason>` is 1 byte via niche optimization; `INV-G5-HANDLE-NONEMPTY-HYGIENE`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum HandleOmittedReason {
    /// Zero matched sequences in the result bitmap (silently omits `handle_id`).
    EmptyResultSet = 1,
    /// Non-empty result bitmap exceeded the session handle store's `max_bytes` memory cap.
    ExceedsSessionMemoryCap = 2,
    /// Session handle minting is disabled by active `AuditHandlePolicy::Disabled`.
    HandlesDisabled = 3,
}

const _: () = assert!(core::mem::size_of::<Option<HandleOmittedReason>>() == 1);

impl HandleOmittedReason {
    /// Returns an actionable wire explanation when handle omission is non-trivial (giant bitmap
    /// exceeding session memory cap or disabled handle policy), or `None` for empty result sets.
    #[must_use]
    pub(crate) fn wire_message(self, matched_seq_count: u64) -> Option<String> {
        match self {
            Self::EmptyResultSet => None,
            Self::ExceedsSessionMemoryCap => Some(format!(
                "Result set ({matched_seq_count} sequences) exceeds session handle memory cap; narrow the WHERE filter or refine inline with ORDER BY / LIMIT / SELECT."
            )),
            Self::HandlesDisabled => Some(
                "Session result-set handles are disabled for this transport/policy.".to_owned(),
            ),
        }
    }
}

/// Cohesive outcome returned by [`McpServer::store_handle_for_service_outcome`].
pub(crate) enum HandleMintOutcome {
    Minted(ResultSetEntry),
    Omitted(HandleOmittedReason),
}

/// Compact session-level MCP `initialize.instructions` guidance injected once into client agents.
/// Directs agents to read `pvault://guides/scientific-accuracy` and encodes the highest-impact
/// interpretation guardrails inline so clients that skip resource reads still avoid common traps.
pub const MCP_INITIALIZE_INSTRUCTIONS: &str = "Read 'pvault://guides/scientific-accuracy' and 'pvault://schema/where-dsl' before interpreting filters/audits. Guardrails: (1) coiled_coils counts distinct segments (single continuous coils like tropomyosin/GCN4 score 1); =0 is high-NPV globular exclusion, bare >=1 has ~6-10% FPR, and >=2 targets multi-segment coils only (use ORDER BY coiled_coils_desc or @3di_coiled_coil_long); (2) DSL longest_idr is SEG-20 only (use min_plddt or unmodeled_3d_spans for 3D disorder); (3) pvault_evaluate_construct emits evidence_coverage, audit_scope, audit_checks (8 core + optional quaternary_and_assembly on multimers: no_modeled_flags|observation|conflict|partial|not_evaluated), template_caveats[], and disjoint conflicts[], observations[], skipped[] (partial/not_evaluated always have >=1 skipped[] witness; conflict dominates, so skipped_count>=partial_checks+not_evaluated_checks); host (e_coli|mammalian|insect|yeast) is optional (no 'auto') and governs codon tables & canonical leaders only.";

/// Stateful MCP Server wrapping an `Arc<VaultReader<S>>` (`VaultService<S>`), shared [`pvault_query::service::VaultCatalog`],
/// and bounded `ResultSetStore`.
pub struct McpServer<S: VaultStorage> {
    pub reader: Arc<VaultReader<S>>,
    pub(crate) p3d_reader: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
    pub(crate) p3d_join_cache: Arc<std::sync::OnceLock<pvault_query::service::P3dJoinIndex>>,
    pub(crate) vep_model: Option<Arc<pvault_query::service::MappedPvvepModel>>,
    pub(crate) vep_status: pvault_query::service::VepRuntimeStatus,
    pub(crate) topo_model: Option<Arc<pvault_query::service::MappedPvTopoModel>>,
    pub(crate) topo_status: pvault_query::service::TopoRuntimeStatus,
    pub(crate) domain_vaults: Vec<Arc<VaultReader<S>>>,
    pub(crate) catalog: pvault_query::service::VaultCatalog<S>,
    pub(crate) artifact_transport: ArtifactTransport,
    pub(crate) staged_structure_resolver:
        Option<Arc<dyn pvault_query::service::StagedStructureResolver>>,
    pub(crate) git_sha: Option<String>,
    pub(crate) handles: ResultSetStore,
    pub(crate) audit_handles: AuditReportStore,
    pub(crate) artifact_handles: TextArtifactStore,
    pub(crate) audit_handle_policy: AuditHandlePolicy,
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
        let p3d_join_cache = Arc::new(std::sync::OnceLock::new());
        let mut domain_vaults = Vec::new();
        if reader.domain_sidecar().is_some() {
            domain_vaults.push(Arc::clone(&reader));
        }
        let default_svc = VaultService::new(Arc::clone(&reader))
            .with_shared_join_cache(Arc::clone(&p3d_join_cache))
            .with_domain_vaults(domain_vaults.iter().cloned());
        let mut catalog = pvault_query::service::VaultCatalog::new("default", default_svc);
        for dv in &domain_vaults {
            catalog.register_domain_vault(Arc::clone(dv));
        }
        Self {
            reader,
            p3d_reader: None,
            p3d_join_cache,
            vep_model: None,
            vep_status: pvault_query::service::VepRuntimeStatus::default(),
            topo_model: None,
            topo_status: pvault_query::service::TopoRuntimeStatus::default(),
            domain_vaults,
            catalog,
            artifact_transport: ArtifactTransport::LocalFilesystem,
            staged_structure_resolver: None,
            git_sha: resolve_default_git_sha(),
            handles: ResultSetStore::new(),
            audit_handles: AuditReportStore::new(),
            artifact_handles: TextArtifactStore::new(),
            audit_handle_policy: AuditHandlePolicy::Enabled,
        }
    }

    /// Attaches an optional tenant-scoped [`pvault_query::service::StagedStructureResolver`]
    /// for resolving `@s_<16-hex>[#<chain>]` staged 3D structure handles over Remote HTTP MCP
    /// without upward dependencies on HTTP host crates (`INV-SPLIT-DAG-1`, `INV-STAGED-STRUCT-TENANT-BOUND-4`).
    #[must_use]
    pub fn with_staged_structure_resolver(
        mut self,
        resolver: Arc<dyn pvault_query::service::StagedStructureResolver>,
    ) -> Self {
        self.staged_structure_resolver = Some(resolver);
        self
    }

    /// Attaches an optional build commit SHA (`git_sha`) surfaced in `pvault_vault_overview`
    /// responses (`INV-SPLIT-DAG-1`: HTTP hosts inject build metadata downward into OSS `McpServer`).
    /// Empty or `"unknown"` values normalize to `None` so unavailable SHAs are cleanly omitted.
    #[must_use]
    pub fn with_git_sha(mut self, sha: impl Into<String>) -> Self {
        self.git_sha = normalize_git_sha(&sha.into());
        self
    }

    /// Resolves a structure argument (`pvault_search_homologs.query` in `structural_3di` mode or
    /// `pvault_evaluate_construct.parent`) according to transport policy:
    /// - `LocalStdio`: reads local `.pdb`/`.cif`/`.mmcif`/`.ent[.gz][#<chain>]` files bounded by
    ///   `MAX_INLINE_STRUCTURE_BYTES` (`4 MiB`).
    /// - `RemoteHttp`: rejects local filesystem paths pre-dispatch (`0` host filesystem I/O) with
    ///   an actionable hint pointing to inline coordinates or `POST /api/v1/structures/stage`.
    pub(crate) fn resolve_mcp_structure_input<'a>(
        &self,
        raw: &'a str,
        field_name: &str,
    ) -> anyhow::Result<(std::borrow::Cow<'a, str>, Option<String>)> {
        let trimmed = pvault_core::epistasis::trim_bom_and_whitespace(raw);
        if pvault_query::service::looks_like_local_structure_path(trimmed) {
            if self.is_remote_http_transport() {
                anyhow::bail!(
                    "Local structure file path '{trimmed}' in '{field_name}' is not accessible over remote HTTP MCP; pass inline .pdb/.cif coordinate text or stage the structure via POST /api/v1/structures/stage and pass the returned '@s_<16-hex>[#<chain>]' handle"
                );
            }
            let loaded = pvault_query::service::read_local_structure_file_bounded(trimmed)?;
            return Ok((std::borrow::Cow::Owned(loaded.text), loaded.chain_suffix));
        }
        Ok((std::borrow::Cow::Borrowed(trimmed), None))
    }

    /// Sets the active default vault or group identifier (`None` or `"default"` routes to this identifier).
    #[must_use]
    pub fn with_default_vault_name(mut self, name: impl Into<String>) -> Self {
        let raw = name.into();
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            self.catalog.set_default_vault_name(trimmed);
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
        // Clear the catalog-derived reviewed_reference_vault before replacing default_service so
        // `set_default_service` never pins a live named vault into `explicit_reviewed_reference_vault`
        // (`INV-S1B-CATALOG-PERMUTATION-INVARIANCE-5`); `reconcile_reviewed_reference_vault`
        // immediately re-attaches the live winner.
        let svc = self.service().with_optional_reviewed_reference_vault(None);
        self.catalog.set_default_service(svc);
        self
    }

    /// Attaches a zero-copy `mmap`'d `.pvvep` (`PVVEP07` / `PVVEP01`) neural VEP model to both the
    /// default service and every vault registered in the internal [`VaultCatalog`].
    #[must_use]
    pub fn with_vep_model(
        mut self,
        vep_model: Arc<pvault_query::service::MappedPvvepModel>,
    ) -> Self {
        let bundle = pvault_query::service::ResolvedVepBundle::loaded(vep_model);
        self = self.with_vep_bundle(bundle);
        self
    }

    /// Attaches a complete fail-closed [`pvault_query::service::ResolvedVepBundle`] across the
    /// default service and internal [`VaultCatalog`] (`INV-VEP-TOPO-FAIL-CLOSED-1`).
    #[must_use]
    pub fn with_vep_bundle(mut self, bundle: pvault_query::service::ResolvedVepBundle) -> Self {
        self.vep_model.clone_from(&bundle.model);
        self.vep_status.clone_from(&bundle.status);
        self.catalog.register_vep_bundle(bundle);
        self
    }

    /// Returns the closed [`pvault_query::service::VepRuntimeStatus`] configured on this MCP server.
    #[inline]
    #[must_use]
    pub const fn vep_status(&self) -> &pvault_query::service::VepRuntimeStatus {
        &self.vep_status
    }

    /// Attaches a zero-copy `mmap`'d `.pvtopo` (`PVTOPO01 v2`) neural topology model to both the
    /// default service and every vault registered in the internal [`VaultCatalog`].
    #[must_use]
    pub fn with_topo_model(
        mut self,
        topo_model: Arc<pvault_query::service::MappedPvTopoModel>,
    ) -> Self {
        let bundle = pvault_query::service::ResolvedTopoBundle::loaded(topo_model);
        self = self.with_topo_bundle(bundle);
        self
    }

    /// Attaches a complete fail-closed [`pvault_query::service::ResolvedTopoBundle`] across the
    /// default service and internal [`VaultCatalog`] (`INV-VEP-TOPO-FAIL-CLOSED-1`).
    #[must_use]
    pub fn with_topo_bundle(mut self, bundle: pvault_query::service::ResolvedTopoBundle) -> Self {
        self.topo_model.clone_from(&bundle.model);
        self.topo_status.clone_from(&bundle.status);
        self.catalog.register_topo_bundle(bundle);
        self
    }

    /// Returns the closed [`pvault_query::service::TopoRuntimeStatus`] configured on this MCP server.
    #[inline]
    #[must_use]
    pub const fn topo_status(&self) -> &pvault_query::service::TopoRuntimeStatus {
        &self.topo_status
    }

    /// Registers a `.pdom`-equipped companion domain vault for cross-vault linker auditing without
    /// adding it to `named_vaults` (`INV-AUDIT-CROSS-VAULT-PDOM-6`).
    #[must_use]
    pub fn with_domain_vault(mut self, domain_vault: Arc<VaultReader<S>>) -> Self {
        if domain_vault.domain_sidecar().is_some()
            && !self
                .domain_vaults
                .iter()
                .any(|existing| Arc::ptr_eq(existing, &domain_vault))
        {
            self.domain_vaults.push(Arc::clone(&domain_vault));
            self.catalog.register_domain_vault(domain_vault);
        }
        self
    }

    /// Registers multiple `.pdom`-equipped companion domain vaults without adding them to
    /// `named_vaults` (`INV-AUDIT-CROSS-VAULT-PDOM-6`).
    #[must_use]
    pub fn with_domain_vaults(
        mut self,
        domain_vaults: impl IntoIterator<Item = Arc<VaultReader<S>>>,
    ) -> Self {
        for dv in domain_vaults {
            self = self.with_domain_vault(dv);
        }
        self
    }

    /// Registers a reviewed Swiss-Prot reference vault across this server's catalog for
    /// opportunistic curated `FT SIGNAL`, compartment, and `.pdom` bridging on unreviewed vaults.
    #[must_use]
    pub fn with_reviewed_reference_vault(mut self, ref_vault: Arc<VaultReader<S>>) -> Self {
        self.catalog
            .register_reviewed_reference_vault(None, ref_vault);
        self
    }

    /// Registers an additional named vault (multi-vault routing).
    #[must_use]
    pub fn with_named_vault(mut self, name: impl Into<String>, svc: VaultService<S>) -> Self {
        if svc.reader().domain_sidecar().is_some()
            && !self
                .domain_vaults
                .iter()
                .any(|existing| Arc::ptr_eq(existing, svc.reader()))
        {
            self.domain_vaults.push(Arc::clone(svc.reader()));
        }
        for dv in svc.domain_vaults() {
            if !self
                .domain_vaults
                .iter()
                .any(|existing| Arc::ptr_eq(existing, dv))
            {
                self.domain_vaults.push(Arc::clone(dv));
            }
        }
        self.catalog.insert_named_vault(name, svc);
        self
    }

    /// Registers a named vault grouping (`<group_name> -> Vec<member_vault_name>`).
    #[must_use]
    pub fn with_vault_group(mut self, group_name: impl Into<String>, members: Vec<String>) -> Self {
        self.catalog.insert_vault_group(group_name, members);
        self
    }

    /// Attaches a remote HTTP artifact download sink, switching this server to
    /// [`ArtifactTransport::RemoteHttpSink`] (`INV-MCP-REMOTE-ARTIFACT-ISOLATION-1`).
    #[must_use]
    pub fn with_artifact_sink(mut self, sink: ArtifactUrlSink) -> Self {
        self.artifact_transport = ArtifactTransport::RemoteHttpSink {
            sink,
            base_origin: None,
        };
        self
    }

    /// Updates the validated public HTTP origin (e.g. `"https://pvault.example.com"`) prepended to
    /// relative `/result/download/{ticket_id}` URLs on [`ArtifactTransport::RemoteHttpSink`].
    pub fn set_artifact_base_origin(&mut self, origin: Option<String>) {
        if let ArtifactTransport::RemoteHttpSink {
            ref mut base_origin,
            ..
        } = self.artifact_transport
        {
            *base_origin = origin;
        }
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

    /// Overrides the per-session `AuditReportStore` (`@a_xxxx`) handle count and byte ceilings
    /// (`INV-MCP-AUDIT-HANDLE-ISOLATION-5`).
    #[must_use]
    pub fn with_audit_handle_limits(
        mut self,
        max_handles: ItemCountCeiling,
        max_bytes: ByteBudget,
    ) -> Self {
        self.audit_handles = AuditReportStore::with_limits(max_handles, max_bytes);
        self
    }

    /// Overrides the per-session `TextArtifactStore` (`r_xxxx`) handle count and byte ceilings
    /// (`INV-MCP-ARTIFACT-RESOURCE-2`).
    #[must_use]
    pub fn with_artifact_handle_limits(
        mut self,
        max_handles: ItemCountCeiling,
        max_bytes: ByteBudget,
    ) -> Self {
        self.artifact_handles = TextArtifactStore::with_limits(max_handles, max_bytes);
        self
    }

    /// Registers a UTF-8 text artifact in this session's bounded [`TextArtifactStore`] under the
    /// active [`AuditHandlePolicy`], returning its canonical paged `pvault://artifact/<id>` URI
    /// when permitted and within budget (`INV-MCP-ARTIFACT-RESOURCE-2`).
    pub(crate) fn register_text_artifact(
        &mut self,
        kind: &'static str,
        mime_type: &'static str,
        text: String,
    ) -> Option<String> {
        let id = self.artifact_handles.insert_with_policy(
            self.audit_handle_policy,
            kind,
            mime_type,
            Arc::from(text),
        )?;
        Some(format!("pvault://artifact/{id}?offset=0&limit=12000"))
    }

    /// Sets the session's [`AuditHandlePolicy`] (`Enabled` for `stdio` and stateful HTTP sessions;
    /// `RandomCapability` for stateless HTTP sessions; `Disabled` for ephemeral/ghost probes).
    #[must_use]
    pub const fn with_audit_handle_policy(mut self, policy: AuditHandlePolicy) -> Self {
        self.audit_handle_policy = policy;
        self
    }

    /// Updates the session's [`AuditHandlePolicy`] in place.
    pub const fn set_audit_handle_policy(&mut self, policy: AuditHandlePolicy) {
        self.audit_handle_policy = policy;
    }

    /// Returns a combined snapshot of active handle count and total byte usage across
    /// `ResultSetStore` (`@h_*`), `AuditReportStore` (`@a_*`), and `TextArtifactStore` (`r_*`)
    /// (`INV-MCP-LOCK-ORDER`, `INV-MCP-ARTIFACT-RESOURCE-2`).
    #[inline]
    #[must_use]
    pub fn handle_store_stats(&self) -> HandleStoreStats {
        let rs = self.handles.stats();
        let au = self.audit_handles.stats();
        let ar = self.artifact_handles.stats();
        HandleStoreStats {
            active_handles: rs
                .active_handles
                .saturating_add(au.active_handles)
                .saturating_add(ar.active_handles),
            total_bytes: rs
                .total_bytes
                .saturating_add(au.total_bytes)
                .saturating_add(ar.total_bytes),
        }
    }

    /// Returns the configured default vault name.
    #[inline]
    #[must_use]
    pub fn default_vault_name(&self) -> &str {
        self.catalog.default_vault_name()
    }

    /// Returns a sorted, deduplicated list of registered canonical vault names (preferring bare stems
    /// over `.pvault` suffixed duplicates when both are registered).
    #[must_use]
    pub fn registered_vault_names(&self) -> Vec<String> {
        self.catalog.registered_vault_names()
    }

    /// Returns the configured vault groups map.
    #[inline]
    #[must_use]
    pub const fn registered_vault_groups(
        &self,
    ) -> &HashMap<pvault_core::types::VaultGroupName, Vec<pvault_core::types::VaultIdentifier>>
    {
        self.catalog.vault_groups()
    }

    /// Returns a canonical [`VaultService`] handle over the default `VaultReader<S>` and optional `.p3d` vault.
    #[inline]
    #[must_use]
    pub fn service(&self) -> VaultService<S> {
        let mut svc = VaultService::new(Arc::clone(&self.reader))
            .with_vault_name(self.default_vault_name())
            .with_shared_join_cache(Arc::clone(&self.p3d_join_cache))
            .with_domain_vaults(self.domain_vaults.iter().cloned())
            .with_optional_reviewed_reference_vault(
                self.catalog.reviewed_reference_vault().cloned(),
            );
        if let Some(ref p3d) = self.p3d_reader {
            svc = svc.with_structure_vault(Arc::clone(p3d));
        }
        svc = svc
            .with_vep_bundle(pvault_query::service::ResolvedVepBundle {
                model: self.vep_model.clone(),
                status: self.vep_status.clone(),
            })
            .with_topo_bundle(pvault_query::service::ResolvedTopoBundle {
                model: self.topo_model.clone(),
                status: self.topo_status.clone(),
            });
        svc
    }

    #[inline]
    pub(crate) fn is_default_vault_request(vault_name: Option<&str>) -> bool {
        pvault_query::service::VaultTargetQuery::parse(vault_name).is_default()
    }

    pub(crate) fn sorted_named_vault_candidates(&self) -> Vec<(String, VaultService<S>)> {
        self.catalog.sorted_named_vault_candidates()
    }

    fn resolve_single_named_vault(&self, raw_name: &str) -> Option<(String, VaultService<S>)> {
        self.catalog.resolve_single_named_vault(raw_name)
    }

    /// Resolves `vault_name` (`None`, `"default"`, concrete vault, group name, `"all"`, or `"v1,v2"`)
    /// into [`pvault_query::service::ResolvedVaultTargets`].
    pub fn resolve_vault_targets(
        &self,
        vault_name: Option<&str>,
    ) -> anyhow::Result<pvault_query::service::ResolvedVaultTargets<S>> {
        self.catalog.resolve_targets(vault_name)
    }

    /// Resolves a single concrete `(concrete_vault_name, VaultService<S>)` for stateful single-vault
    /// MCP tools (`INV-SINGLE-VAULT-BITMAP`). When `vault_name` refers to a group, selects the group's
    /// primary (first) member `.pvault` and attaches the remaining members as `env_vaults`.
    pub fn resolve_primary_vault(
        &self,
        vault_name: Option<&str>,
    ) -> anyhow::Result<(String, VaultService<S>)> {
        self.resolve_vault_targets(vault_name)?
            .into_primary_service_with_env()
    }

    /// Resolves a single concrete `(concrete_vault_name, VaultService<S>)`, automatically routing
    /// to the first registered domain-architecture vault (`is_domain_architecture_vault`) when
    /// `vault_name` is omitted (`None` or `"default"`) and the default vault is not domain-capable.
    pub fn resolve_domain_capable_vault(
        &self,
        vault_name: Option<&str>,
    ) -> anyhow::Result<(String, VaultService<S>)> {
        let (primary_name, primary_svc) = self.resolve_primary_vault(vault_name)?;
        if Self::is_default_vault_request(vault_name)
            && !pvault_query::service::is_domain_architecture_vault(primary_svc.reader())
        {
            for (cand_name, cand_svc) in self.sorted_named_vault_candidates() {
                if pvault_query::service::is_domain_architecture_vault(cand_svc.reader()) {
                    return Ok((cand_name, cand_svc));
                }
            }
        }
        Ok((primary_name, primary_svc))
    }

    /// Resolves `(concrete_vault_name, VaultService<S>, ClusterId)` for `pvault_evaluate_construct`
    /// enforcing `INV-GROUP-CLUSTER-DISAMBIGUATE-1` and sequence-only auto-cluster discovery.
    pub fn resolve_construct_vault_and_cluster(
        &self,
        vault_name: Option<&str>,
        cluster_id: Option<u32>,
        family_name: Option<&str>,
        construct_seq: Option<&str>,
        where_clause: Option<&str>,
    ) -> anyhow::Result<(String, VaultService<S>, pvault_core::types::ClusterId)> {
        let handle_vault_hint = match where_clause.map(str::trim).filter(|s| !s.is_empty()) {
            Some(w) => match FilterExpr::parse(w) {
                Ok(expr) => self.resolve_single_handle_vault_in_expr(&expr)?,
                Err(_) => None,
            },
            None => None,
        };

        let mut group = self.resolve_vault_targets(vault_name)?;
        let is_default_req = Self::is_default_vault_request(vault_name);
        if is_default_req && group.len() <= 1 {
            if family_name.is_none() {
                let (vname, svc) =
                    self.resolve_smart_primary_vault(vault_name, family_name, where_clause)?;
                group = pvault_query::service::ResolvedVaultTargets::single(vname, svc);
            } else {
                let all_cands = self.sorted_named_vault_candidates();
                if !all_cands.is_empty() {
                    group = pvault_query::service::ResolvedVaultTargets::new("default", all_cands);
                }
            }
        }

        group.resolve_construct_cluster_target(
            cluster_id,
            family_name,
            construct_seq,
            handle_vault_hint.as_deref(),
        )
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
        let resolved_group = self.resolve_vault_targets(vault_name)?;
        let resolved_targets = resolved_group.targets;
        let group_label = resolved_group.target_label;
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
            if let Some(handle_vault) = self.resolve_single_handle_vault_in_expr(&expr)? {
                if !is_default_req {
                    if let Some((m_name, m_svc)) = candidates
                        .iter()
                        .find(|(n, _)| n.eq_ignore_ascii_case(&handle_vault))
                    {
                        return Ok((m_name.clone(), m_svc.clone()));
                    }
                    anyhow::bail!(
                        "Cross-vault handle mismatch: handle belongs to vault '{handle_vault}', which is not a member of requested vault target '{group_label}'"
                    );
                }
                if handle_vault != primary_name
                    && let Some(resolved) = self.resolve_single_named_vault(&handle_vault)
                {
                    return Ok(resolved);
                }
                return Ok((primary_name, primary_svc));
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

    /// Fallible, policy-enforcing pre-routing handle resolver over `expr`
    /// (`INV-MCP-CROSS-TOOL-HANDLE-1`):
    /// - Returns `Ok(None)` when `expr` contains zero `FilterExpr::Handle` nodes.
    /// - Fails closed immediately if any `FilterExpr::Handle` fails `ResultSetHandleId` parsing,
    ///   is forbidden by `self.audit_handle_policy`, or is missing/evicted from `self.handles`
    ///   (preventing optimizer `FilterExpr::Empty` short-circuiting or unnecessary federated fan-out).
    /// - Fails closed if `expr` references handles owned by `>= 2` distinct concrete vaults.
    /// - Returns `Ok(Some(vault_name))` when all handles resolve to one single concrete vault.
    pub(crate) fn resolve_single_handle_vault_in_expr(
        &self,
        expr: &FilterExpr,
    ) -> anyhow::Result<Option<String>> {
        let mut found: Option<(usize, String)> = None;
        self.collect_handle_vault_in_expr_rec(expr, &mut found)?;
        Ok(found.map(|(_, name)| name))
    }

    fn collect_handle_vault_in_expr_rec(
        &self,
        expr: &FilterExpr,
        found: &mut Option<(usize, String)>,
    ) -> anyhow::Result<()> {
        match expr {
            FilterExpr::Handle(raw) => {
                let id: ResultSetHandleId = raw.as_str().parse().map_err(|_| {
                    anyhow::anyhow!(
                        "Invalid result-set handle '@{raw}'; expected '@h_0001' or '@h_<16-hex>'"
                    )
                })?;
                let entry = self
                    .handles
                    .get_with_policy(self.audit_handle_policy, id)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Unknown, expired, or unauthorized result-set handle '{id}' in this MCP session"
                        )
                    })?;
                let Some(seq) = entry.seq_binding() else {
                    anyhow::bail!(
                        "Handle {id} is structure-only (no sequence-vault bitmap) and cannot be used in a sequence-vault query or WHERE filter; query it with 'FROM structures WHERE {id} ...'"
                    );
                };
                if let Some((prev_ptr, ref prev_name)) = *found {
                    if prev_ptr != seq.vault_ptr {
                        anyhow::bail!(
                            "Cross-vault handle mismatch: expression combines handles from different vaults ('{prev_name}' and '{}')",
                            seq.vault_name
                        );
                    }
                } else {
                    *found = Some((seq.vault_ptr, seq.vault_name.clone()));
                }
                Ok(())
            }
            FilterExpr::ClustersOf(inner)
            | FilterExpr::Chain(inner)
            | FilterExpr::Protein(inner)
            | FilterExpr::Not(inner) => self.collect_handle_vault_in_expr_rec(inner, found),
            FilterExpr::And(children) | FilterExpr::Or(children) => {
                for c in children {
                    self.collect_handle_vault_in_expr_rec(c, found)?;
                }
                Ok(())
            }
            FilterExpr::All
            | FilterExpr::Empty
            | FilterExpr::Pred(_)
            | FilterExpr::Abs(_)
            | FilterExpr::Bitmap(_) => Ok(()),
        }
    }

    fn expr_has_tier_pred(expr: &FilterExpr) -> bool {
        match expr {
            FilterExpr::Pred(FieldPredicate::Tier { .. } | FieldPredicate::DomainArch(_)) => true,
            FilterExpr::ClustersOf(inner)
            | FilterExpr::Chain(inner)
            | FilterExpr::Protein(inner)
            | FilterExpr::Not(inner) => Self::expr_has_tier_pred(inner),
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
            FilterExpr::ClustersOf(inner)
            | FilterExpr::Chain(inner)
            | FilterExpr::Protein(inner)
            | FilterExpr::Not(inner) => Self::first_family_pred(inner),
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

    /// Allocates and stores a bounded `ResultSetEntry` tagged with `vault_name` and the
    /// [`HandleUniverseScope`] matching `svc.universe_mask()` under the session's active
    /// [`AuditHandlePolicy`] (`INV-MCP-HANDLE-TIER-ISOLATION-2`, `INV-MCP-CROSS-TOOL-HANDLE-1`,
    /// `INV-G5-HANDLE-NONEMPTY-HYGIENE`).
    ///
    /// Never mints a dead `@h_xxxx` handle on an empty bitmap (`seq_bitmap.is_empty()`).
    pub(crate) fn store_handle_for_service_outcome(
        &mut self,
        svc: &VaultService<S>,
        vault_name: Option<&str>,
        seq_bitmap: RoaringBitmap,
    ) -> HandleMintOutcome {
        self.store_handle_for_service_outcome_with_provenance(svc, vault_name, seq_bitmap, None)
    }

    /// Allocates and stores a bounded `ResultSetEntry` with optional [`crate::handle_store::HandleQueryProvenance`].
    pub(crate) fn store_handle_for_service_outcome_with_provenance(
        &mut self,
        svc: &VaultService<S>,
        vault_name: Option<&str>,
        seq_bitmap: RoaringBitmap,
        query_provenance: Option<std::sync::Arc<crate::handle_store::HandleQueryProvenance>>,
    ) -> HandleMintOutcome {
        self.store_dual_handle_outcome(svc, vault_name, seq_bitmap, query_provenance, None)
    }

    /// Allocates and stores a bounded `StructureOnly` [`ResultSetEntry`] scoped to `p3d_ptr`
    /// (`INV-W2A-DUAL-HANDLE-1`, `INV-G5-HANDLE-NONEMPTY-HYGIENE`).
    pub(crate) fn store_structure_handle_outcome(
        &mut self,
        p3d_ptr: usize,
        chain_bitmap: RoaringBitmap,
    ) -> HandleMintOutcome {
        if chain_bitmap.is_empty() {
            return HandleMintOutcome::Omitted(HandleOmittedReason::EmptyResultSet);
        }
        if !self.audit_handle_policy.permits_handles() {
            return HandleMintOutcome::Omitted(HandleOmittedReason::HandlesDisabled);
        }
        match self.handles.insert_from_structures_with_policy(
            self.audit_handle_policy,
            p3d_ptr,
            chain_bitmap,
        ) {
            Some(entry) => HandleMintOutcome::Minted(entry),
            None => HandleMintOutcome::Omitted(HandleOmittedReason::ExceedsSessionMemoryCap),
        }
    }

    /// Allocates and stores a bounded `SeqOnly`, `StructureOnly`, or `Dual` [`ResultSetEntry`]
    /// depending on which bitmaps are non-empty (`INV-W2A-DUAL-HANDLE-1`).
    pub(crate) fn store_dual_handle_outcome(
        &mut self,
        svc: &VaultService<S>,
        vault_name: Option<&str>,
        seq_bitmap: RoaringBitmap,
        query_provenance: Option<std::sync::Arc<crate::handle_store::HandleQueryProvenance>>,
        structure_chains: Option<(usize, RoaringBitmap)>,
    ) -> HandleMintOutcome {
        let has_struct = structure_chains
            .as_ref()
            .is_some_and(|(_, b)| !b.is_empty());
        if seq_bitmap.is_empty() && !has_struct {
            return HandleMintOutcome::Omitted(HandleOmittedReason::EmptyResultSet);
        }
        if !self.audit_handle_policy.permits_handles() {
            return HandleMintOutcome::Omitted(HandleOmittedReason::HandlesDisabled);
        }
        let vname = vault_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default");
        let scope = if svc.universe_mask().is_some() {
            crate::handle_store::HandleUniverseScope::TierMasked
        } else {
            crate::handle_store::HandleUniverseScope::Unmasked
        };
        let (p3d_ptr, structure_chain_bitmap) = match structure_chains {
            Some((ptr, bm)) if !bm.is_empty() => (Some(ptr), Some(bm)),
            _ => (None, None),
        };
        match self.handles.insert_dual_with_policy(
            self.audit_handle_policy,
            DualHandleInsert {
                vault_name: vname,
                reader: svc.reader(),
                universe_scope: scope,
                seq_bitmap,
                query_provenance,
                p3d_ptr,
                structure_chain_bitmap,
            },
        ) {
            Some(entry) => HandleMintOutcome::Minted(entry),
            None => HandleMintOutcome::Omitted(HandleOmittedReason::ExceedsSessionMemoryCap),
        }
    }

    /// Convenience wrapper over [`Self::store_handle_for_service_outcome`] returning `Option<ResultSetEntry>`.
    pub(crate) fn store_handle_for_service(
        &mut self,
        svc: &VaultService<S>,
        vault_name: Option<&str>,
        seq_bitmap: RoaringBitmap,
    ) -> Option<ResultSetEntry> {
        match self.store_handle_for_service_outcome(svc, vault_name, seq_bitmap) {
            HandleMintOutcome::Minted(entry) => Some(entry),
            HandleMintOutcome::Omitted(_) => None,
        }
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

    fn jsonrpc_ok(id: Value, result: Value, max_bytes: usize) -> anyhow::Result<String> {
        compaction::enforce_frame_budget(
            JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id,
                result: Some(result),
                error: None,
            },
            max_bytes,
        )
    }

    fn jsonrpc_ok_inclusive(id: Value, result: Value, max_bytes: usize) -> anyhow::Result<String> {
        compaction::enforce_inclusive_frame_budget(
            JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id,
                result: Some(result),
                error: None,
            },
            max_bytes,
        )
    }

    fn jsonrpc_err(id: Value, code: i32, message: impl Into<String>) -> anyhow::Result<String> {
        compaction::enforce_frame_budget(
            JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id,
                result: None,
                error: Some(JsonRpcError {
                    code,
                    message: message.into(),
                }),
            },
            MAX_MCP_RESPONSE_BYTES,
        )
    }

    /// Returns the active [`McpTransportKind`] (`LocalStdio` vs `RemoteHttp`) governing
    /// transport-scoped `tools/list` schemas and remote filesystem isolation
    /// (`INV-MCP-TRANSPORT-SCOPED-SCHEMA-2`).
    #[inline]
    #[must_use]
    pub const fn transport_kind(&self) -> McpTransportKind {
        match self.artifact_transport {
            ArtifactTransport::LocalFilesystem => McpTransportKind::LocalStdio,
            ArtifactTransport::RemoteHttpSink { .. } => McpTransportKind::RemoteHttp,
        }
    }

    /// Centralized $O(1)$ pre-dispatch guard rejecting any non-null `output_path` over remote HTTP
    /// MCP strictly before tool parameter deserialization or compute (`INV-MCP-TRANSPORT-SCOPED-SCHEMA-2`).
    fn reject_remote_http_output_path(&self, args: &Value) -> anyhow::Result<()> {
        if self.transport_kind() != McpTransportKind::RemoteHttp {
            return Ok(());
        }
        if let Some(raw_val) = args.as_object().and_then(|obj| obj.get("output_path"))
            && !raw_val.is_null()
        {
            anyhow::bail!(
                "output_path is not permitted on remote HTTP MCP because the server cannot write to your local filesystem; omit output_path to receive a download_url or session drill-down handle"
            );
        }
        Ok(())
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

        if let Err(e) = self.reject_remote_http_output_path(&args) {
            return Self::jsonrpc_err(id, -32000, e.to_string());
        }

        if tool_name == "pvault_evaluate_construct" {
            return match self.tool_evaluate_construct_wire_for_id(&args, &id) {
                Ok(audit_payload) => {
                    let max_bytes = audit_payload.max_envelope_bytes();
                    let mut val = audit_payload.into_value();
                    compaction::normalize_mcp_json_floats(&mut val);
                    match compaction::wrap_lossless_tool_call_response(id.clone(), val, max_bytes)?
                    {
                        Some(frame) => Ok(frame),
                        None => Self::jsonrpc_err(
                            id,
                            -32000,
                            format!(
                                "Construct audit response exceeded MCP wire budget ({max_bytes} B)"
                            ),
                        ),
                    }
                }
                Err(e) => Self::jsonrpc_err(id, -32000, e.to_string()),
            };
        }

        match self.call_tool_for_id(tool_name, &args, &id) {
            Ok(tool_payload) => compaction::fit_tool_call_response(id, tool_payload),
            Err(e) => Self::jsonrpc_err(id, -32000, e.to_string()),
        }
    }

    fn handle_resources_read(&mut self, id: Value, params: &Value) -> anyhow::Result<String> {
        let uri = params
            .get("uri")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if resources::is_audit_resource_uri(uri) {
            if !self.audit_handle_policy.permits_handles() {
                return Self::jsonrpc_err(
                    id,
                    -32602,
                    "Audit report drill-down handle is unavailable for this session; re-run pvault_evaluate_construct or use download_url",
                );
            }
            return match resources::read_audit_resource_payload_with_policy(
                &mut self.audit_handles,
                self.audit_handle_policy,
                uri,
            ) {
                Ok(payload) => {
                    Self::jsonrpc_ok_inclusive(id, payload, MAX_MCP_AUDIT_RESOURCE_BYTES)
                }
                Err(e) => Self::jsonrpc_err(id, -32602, e.to_string()),
            };
        }
        if resources::is_artifact_resource_uri(uri) {
            if !self.audit_handle_policy.permits_handles() {
                return Self::jsonrpc_err(
                    id,
                    -32602,
                    "Text artifact handle is unavailable for this session; re-run pvault_materialize_msa or pvault_inspect_cluster(slice_subclade=true) or use download_url",
                );
            }
            return match resources::read_artifact_resource_payload_with_policy(
                &mut self.artifact_handles,
                self.audit_handle_policy,
                uri,
            ) {
                Ok(payload) => {
                    Self::jsonrpc_ok_inclusive(id, payload, MAX_MCP_AUDIT_RESOURCE_BYTES)
                }
                Err(e) => Self::jsonrpc_err(id, -32602, e.to_string()),
            };
        }
        match read_resource_payload(uri) {
            Ok(payload) => Self::jsonrpc_ok(id, payload, MAX_MCP_RESPONSE_BYTES),
            Err(e) => Self::jsonrpc_err(id, -32602, e.to_string()),
        }
    }

    fn handle_prompts_get(id: Value, params: &Value) -> anyhow::Result<String> {
        let payload = match get_prompt_payload(params) {
            Ok(p) => p,
            Err(e) => return Self::jsonrpc_err(id, -32602, e.to_string()),
        };
        let frame = serde_json::to_string(&JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id: id.clone(),
            result: Some(payload),
            error: None,
        })?;
        if frame.len() >= MAX_MCP_PROMPT_RESPONSE_BYTES {
            return Self::jsonrpc_err(
                id,
                -32602,
                format!(
                    "Invalid params: rendered prompt response ({} B) exceeds {MAX_MCP_PROMPT_RESPONSE_BYTES} B wire budget; shorten argument values",
                    frame.len()
                ),
            );
        }
        Ok(frame)
    }

    /// Dispatches a JSON-RPC 2.0 request, enforcing `< MAX_MCP_RESPONSE_BYTES` (`16384 B`) on `tools/call`
    /// and `< MAX_MCP_TOOLS_LIST_BYTES` (`16384 B`) on static `tools/list` schema discovery.
    pub fn handle_jsonrpc(&mut self, req: JsonRpcRequest) -> anyhow::Result<String> {
        if serde_json::to_string(&req.id).map_or(usize::MAX, |s| s.len()) > 512 {
            return Self::jsonrpc_err(
                Value::Null,
                -32600,
                "Invalid Request: JSON-RPC id exceeds 512 bytes",
            );
        }
        match req.method.as_str() {
            "initialize" => {
                let negotiated = McpProtocolVersion::negotiate(
                    req.params.get("protocolVersion").and_then(Value::as_str),
                );
                Self::jsonrpc_ok(
                    req.id,
                    json!({
                        "protocolVersion": negotiated.as_str(),
                        "serverInfo": {
                            "name": "pvault-mcp",
                            "title": "RexCelTech pvault",
                            "version": env!("CARGO_PKG_VERSION"),
                        },
                        "capabilities": {
                            "tools": {},
                            "resources": {},
                            "prompts": {}
                        },
                        "instructions": MCP_INITIALIZE_INSTRUCTIONS
                    }),
                    MAX_MCP_RESPONSE_BYTES,
                )
            }
            "ping" => Self::jsonrpc_ok(req.id, json!({}), MAX_MCP_RESPONSE_BYTES),
            "tools/list" => Self::jsonrpc_ok(
                req.id,
                list_tools_payload_for_transport(self.transport_kind()),
                MAX_MCP_TOOLS_LIST_BYTES,
            ),
            "tools/call" => self.handle_tools_call(req.id, &req.params),
            "resources/list" => {
                Self::jsonrpc_ok(req.id, list_resources_payload(), MAX_MCP_RESPONSE_BYTES)
            }
            "resources/templates/list" => Self::jsonrpc_ok(
                req.id,
                list_resource_templates_payload(),
                MAX_MCP_RESPONSE_BYTES,
            ),
            "resources/read" => self.handle_resources_read(req.id, &req.params),
            "prompts/list" => Self::jsonrpc_ok(
                req.id,
                list_prompts_payload(),
                MAX_MCP_PROMPT_RESPONSE_BYTES,
            ),
            "prompts/get" => Self::handle_prompts_get(req.id, &req.params),
            other => Self::jsonrpc_err(req.id, -32601, format!("Unsupported MCP method: {other}")),
        }
    }

    /// Executes one of the 9 consolidated `pvault_*` MCP tools (`INV-MCP-SURFACE-9`).
    pub fn call_tool(&mut self, name: &str, args: &Value) -> anyhow::Result<Value> {
        self.call_tool_for_id(name, args, &json!(1))
    }

    fn call_tool_for_id(
        &mut self,
        name: &str,
        args: &Value,
        req_id: &Value,
    ) -> anyhow::Result<Value> {
        self.reject_remote_http_output_path(args)?;
        let mut val = match name {
            "pvault_vault_overview" => self.tool_vault_overview(args),
            "pvault_lookup_accession" => self.tool_lookup_accession(args),
            "pvault_query" => self.tool_query(args),
            "pvault_search_homologs" => self.tool_search_homologs(args),
            "pvault_inspect_cluster" => self.tool_inspect_cluster(args),
            "pvault_measure_3d_geometry" => self.tool_measure_3d_geometry(args),
            "pvault_materialize_msa" => self.tool_materialize_msa(args),
            "pvault_evaluate_construct" => self.tool_evaluate_construct_for_id(args, req_id),
            "pvault_optimize_construct" => self.tool_optimize_construct_for_id(args, req_id),
            _ => anyhow::bail!("Unknown tool: {name}"),
        }?;
        compaction::normalize_mcp_json_floats(&mut val);
        Ok(val)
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
            let req: JsonRpcRequest = match serde_json::from_str(&line) {
                Ok(r) => r,
                Err(e) => {
                    let raw_err = format!("Parse error: {e}");
                    let mut end = raw_err.len().min(512);
                    while !raw_err.is_char_boundary(end) {
                        end -= 1;
                    }
                    let resp_json = Self::jsonrpc_err(Value::Null, -32700, &raw_err[..end])?;
                    writeln!(writer, "{resp_json}")?;
                    writer.flush()?;
                    continue;
                }
            };
            if let McpDispatchOutcome::Response(resp_json) = self.dispatch_jsonrpc(req)? {
                writeln!(writer, "{resp_json}")?;
                writer.flush()?;
            }
        }
        Ok(())
    }
}

fn normalize_git_sha(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("unknown") {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn resolve_default_git_sha() -> Option<String> {
    if let Ok(val) = std::env::var("PVAULT_BUILD_SHA")
        && let Some(norm) = normalize_git_sha(&val)
    {
        return Some(norm);
    }
    option_env!("PVAULT_BUILD_SHA").and_then(normalize_git_sha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    fn build_minimal_test_server()
    -> anyhow::Result<(tempfile::TempDir, McpServer<LocalMmapStorage>)> {
        let sto = concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID Fam1\n",
            "#=GF AC PF00001.1\n",
            "S1/1-10 ACDEFGHIKL\n",
            "//\n"
        );
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("mcp_unit.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        writer.finish(&vault_path)?;
        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        Ok((tmp, McpServer::new(reader)))
    }

    #[test]
    fn initialize_returns_compact_scientific_accuracy_instructions() -> anyhow::Result<()> {
        let (_tmp, mut server) = build_minimal_test_server()?;
        let resp_str = server.handle_jsonrpc(JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: json!(1),
            method: "initialize".to_string(),
            params: json!({ "protocolVersion": "2025-03-26" }),
        })?;
        assert!(
            resp_str.len() < 2_048,
            "initialize frame should stay compact (< 2 KiB), got {} B",
            resp_str.len()
        );
        let parsed: Value = serde_json::from_str(&resp_str)?;
        let instructions = parsed["result"]["instructions"]
            .as_str()
            .expect("initialize.instructions must be present");
        assert_eq!(instructions, MCP_INITIALIZE_INSTRUCTIONS);
        assert!(instructions.contains("pvault://guides/scientific-accuracy"));
        assert!(instructions.len() <= 1_024);
        Ok(())
    }

    #[test]
    fn initialize_negotiates_2025_06_18_and_exposes_title_and_prompts_capability()
    -> anyhow::Result<()> {
        let (_tmp, mut server) = build_minimal_test_server()?;
        let cases = [
            (Some("2024-11-05"), "2024-11-05"),
            (Some("2025-03-26"), "2025-03-26"),
            (Some("2025-06-18"), "2025-06-18"),
            (Some(" 2025-06-18 "), "2025-06-18"),
            (Some("2025-11-25"), "2025-06-18"),
            (Some("1999-01-01"), "2025-06-18"),
            (None, "2025-06-18"),
        ];
        for (req_ver, expected_ver) in cases {
            let params = match req_ver {
                Some(v) => json!({ "protocolVersion": v }),
                None => json!({}),
            };
            let resp_str = server.handle_jsonrpc(JsonRpcRequest {
                jsonrpc: "2.0".to_string(),
                id: json!(1),
                method: "initialize".to_string(),
                params,
            })?;
            assert!(
                resp_str.len() < 2_048,
                "initialize frame should stay compact (< 2 KiB), got {} B",
                resp_str.len()
            );
            let parsed: Value = serde_json::from_str(&resp_str)?;
            assert_eq!(parsed["result"]["protocolVersion"], json!(expected_ver));
            assert_eq!(parsed["result"]["serverInfo"]["name"], json!("pvault-mcp"));
            assert_eq!(
                parsed["result"]["serverInfo"]["title"],
                json!("RexCelTech pvault")
            );
            assert_eq!(parsed["result"]["capabilities"]["tools"], json!({}));
            assert_eq!(parsed["result"]["capabilities"]["resources"], json!({}));
            assert_eq!(parsed["result"]["capabilities"]["prompts"], json!({}));
        }
        Ok(())
    }

    #[test]
    fn prompts_list_and_get_enforce_4k_budget_and_fail_closed_errors() -> anyhow::Result<()> {
        let (_tmp, mut server) = build_minimal_test_server()?;

        let list_raw = server.handle_jsonrpc(JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: json!(10),
            method: "prompts/list".to_string(),
            params: json!({}),
        })?;
        assert!(list_raw.len() < MAX_MCP_PROMPT_RESPONSE_BYTES);
        let list_val: Value = serde_json::from_str(&list_raw)?;
        assert_eq!(
            list_val["result"]["prompts"].as_array().map(Vec::len),
            Some(4)
        );

        let get_raw = server.handle_jsonrpc(JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: json!(11),
            method: "prompts/get".to_string(),
            params: json!({
                "name": "audit-construct",
                "arguments": {
                    "sequence_or_accession": "P04637",
                    "intent": "cytosolic",
                    "host": "e_coli"
                }
            }),
        })?;
        assert!(get_raw.len() < MAX_MCP_PROMPT_RESPONSE_BYTES);
        let get_val: Value = serde_json::from_str(&get_raw)?;
        assert_eq!(get_val["result"]["messages"][0]["role"], json!("user"));

        // Unknown prompt -> -32602
        let err_raw = server.handle_jsonrpc(JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: json!(12),
            method: "prompts/get".to_string(),
            params: json!({ "name": "does-not-exist" }),
        })?;
        let err_val: Value = serde_json::from_str(&err_raw)?;
        assert_eq!(err_val["error"]["code"], json!(-32602));

        // JSON-escape amplification (2,048 quotes -> 4,096+ escaped bytes) fails closed with -32602
        let quote_bomb = "\"".repeat(2_048);
        let bomb_raw = server.handle_jsonrpc(JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: json!(13),
            method: "prompts/get".to_string(),
            params: json!({
                "name": "audit-construct",
                "arguments": { "sequence_or_accession": quote_bomb }
            }),
        })?;
        assert!(bomb_raw.len() < MAX_MCP_PROMPT_RESPONSE_BYTES);
        let bomb_val: Value = serde_json::from_str(&bomb_raw)?;
        assert_eq!(bomb_val["error"]["code"], json!(-32602));
        Ok(())
    }

    #[test]
    fn handle_jsonrpc_rejects_oversized_req_id_uniformly_across_methods() -> anyhow::Result<()> {
        let (_tmp, mut server) = build_minimal_test_server()?;
        let huge_id = Value::String("x".repeat(600));
        for method in [
            "ping",
            "initialize",
            "tools/list",
            "tools/call",
            "prompts/list",
            "prompts/get",
        ] {
            let resp_str = server.handle_jsonrpc(JsonRpcRequest {
                jsonrpc: "2.0".to_string(),
                id: huge_id.clone(),
                method: method.to_string(),
                params: json!({}),
            })?;
            assert!(
                resp_str.len() < MAX_MCP_RESPONSE_BYTES,
                "{method} response exceeded MAX_MCP_RESPONSE_BYTES"
            );
            let parsed: Value = serde_json::from_str(&resp_str)?;
            assert_eq!(parsed["id"], Value::Null);
            assert_eq!(parsed["error"]["code"], json!(-32600));
        }
        Ok(())
    }

    #[test]
    fn serve_stdio_emits_parse_error_and_continues_serving_subsequent_requests()
    -> anyhow::Result<()> {
        let (_tmp, mut server) = build_minimal_test_server()?;
        let input = concat!(
            "{not valid json\n",
            "\n",
            "{\"jsonrpc\":\"2.0\",\"id\":42,\"method\":\"ping\",\"params\":{}}\n"
        );
        let mut output = Vec::new();
        server.serve_stdio(Cursor::new(input.as_bytes()), &mut output)?;
        let out_str = String::from_utf8(output)?;
        let lines: Vec<&str> = out_str.lines().collect();
        assert_eq!(lines.len(), 2);

        assert!(lines[0].len() < MAX_MCP_RESPONSE_BYTES);
        let err_frame: Value = serde_json::from_str(lines[0])?;
        assert_eq!(err_frame["id"], Value::Null);
        assert_eq!(err_frame["error"]["code"], json!(-32700));

        assert!(lines[1].len() < MAX_MCP_RESPONSE_BYTES);
        let ok_frame: Value = serde_json::from_str(lines[1])?;
        assert_eq!(ok_frame["id"], json!(42));
        assert_eq!(ok_frame["result"], json!({}));
        Ok(())
    }

    fn build_named_test_reader(
        dir: &std::path::Path,
        file_name: &str,
        curated_sp: bool,
    ) -> anyhow::Result<Arc<VaultReader<LocalMmapStorage>>> {
        let sto = concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID RefFam\n",
            "#=GF AC PF00002.1\n",
            "P01308.1/1-10 ACDEFGHIKL\n",
            "//\n"
        );
        let path = dir.join(file_name);
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        if curated_sp {
            writer = writer.with_curated_signal_peptide_mode(
                pvault_storage::writer::CuratedSignalPeptideMode::SwissProtFtSignal,
            );
        }
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        writer.finish(&path)?;
        Ok(Arc::new(VaultReader::open(LocalMmapStorage::open(&path)?)?))
    }

    fn build_minimal_test_p3d(
        dir: &std::path::Path,
    ) -> anyhow::Result<Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
        let residues: Vec<pvault_core::types::Residue> = "ACDEFGHIKL"
            .bytes()
            .filter_map(pvault_core::types::Residue::from_ascii)
            .collect();
        let angles = vec![(-1.05_f32, -0.78_f32, core::f32::consts::PI); residues.len()];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
        let frame = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
        let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
        let p3d_path = dir.join("mcp_unit.p3d");
        let mut pw = pvault_storage::p3d::StructureVaultWriter::new();
        pw.add_chain(pvault_storage::p3d::P3dChainInput {
            accession: "1ABC_A".to_owned(),
            secondary_accession: None,
            description: "Minimal test chain".to_owned(),
            tax_id: pvault_core::types::TaxId::new(9606),
            residues,
            span: pvault_core::types::CanonicalSpan0::from_raw(0, 10)
                .ok_or_else(|| anyhow::anyhow!("span"))?,
            resolution: None,
            source: pvault_core::types::StructureSource::WwPdb,
            col0_quality_q: 20,
            col1_worst_quality_q: 20,
            states_3di,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
        pw.finish(&p3d_path)?;
        Ok(Arc::new(StructureVaultReader::open(
            LocalP3dMmapStorage::open(&p3d_path)?,
        )?))
    }

    #[test]
    fn with_structure_vault_does_not_pin_live_named_reviewed_vault_across_replacement()
    -> anyhow::Result<()> {
        let (tmp, base_server) = build_minimal_test_server()?;
        let sprot_reader = build_named_test_reader(tmp.path(), "sprot_b.pvault", true)?;
        let unreviewed_reader = build_named_test_reader(tmp.path(), "other_b.pvault", false)?;
        let p3d = build_minimal_test_p3d(tmp.path())?;

        // Order A: register curated named vault -> attach p3d -> replace named vault with unreviewed
        let server_a = base_server
            .with_named_vault("sprot_b", VaultService::new(Arc::clone(&sprot_reader)))
            .with_structure_vault(Arc::clone(&p3d))
            .with_named_vault("sprot_b", VaultService::new(Arc::clone(&unreviewed_reader)));
        // Order B: attach p3d first -> register curated named vault -> replace with unreviewed
        let (_, base_b) = build_minimal_test_server()?;
        let server_b = base_b
            .with_structure_vault(p3d)
            .with_named_vault("sprot_b", VaultService::new(Arc::clone(&sprot_reader)))
            .with_named_vault("sprot_b", VaultService::new(Arc::clone(&unreviewed_reader)));

        // Both orders must resolve to the replacement `unreviewed_reader` (matched only by stem
        // "sprot_b"), NEVER retaining the removed `sprot_reader` as a pinned phantom winner!
        let ref_a = server_a
            .service()
            .reviewed_reference_vault()
            .cloned()
            .expect("stem sprot_b resolves to replacement");
        let ref_b = server_b
            .service()
            .reviewed_reference_vault()
            .cloned()
            .expect("stem sprot_b resolves to replacement");
        assert!(
            Arc::ptr_eq(&ref_a, &unreviewed_reader),
            "with_structure_vault must not pin removed curated vault into explicit_reviewed_reference_vault"
        );
        assert!(Arc::ptr_eq(&ref_b, &unreviewed_reader));

        // And when the slot name itself is non-sprot (e.g., "curated_slot") and replaced with an
        // unreviewed vault, both orders must clear reviewed_reference_vault to None!
        let (_, base_c) = build_minimal_test_server()?;
        let p3d_c = build_minimal_test_p3d(tmp.path())?;
        let server_c = base_c
            .with_named_vault("curated_slot", VaultService::new(Arc::clone(&sprot_reader)))
            .with_structure_vault(p3d_c)
            .with_named_vault("curated_slot", VaultService::new(unreviewed_reader));
        assert!(
            server_c.service().reviewed_reference_vault().is_none(),
            "replacing curated_slot with unreviewed vault must clear reviewed_reference_vault to None"
        );
        Ok(())
    }

    #[test]
    fn wave6_mcp_initialize_instructions_match_wave5b_epistemic_contract() {
        for retired in ["no_issues_found", "severity=", "'unverified'"] {
            assert!(
                !MCP_INITIALIZE_INSTRUCTIONS.contains(retired),
                "MCP_INITIALIZE_INSTRUCTIONS must not contain retired token '{retired}'"
            );
        }
        for required in [
            "evidence_coverage",
            "conflicts[]",
            "observations[]",
            "skipped[]",
            "pvault://guides/scientific-accuracy",
        ] {
            assert!(
                MCP_INITIALIZE_INSTRUCTIONS.contains(required),
                "MCP_INITIALIZE_INSTRUCTIONS missing required epistemic contract token '{required}'"
            );
        }
    }
}
