//! Domain Tool Implementations for `McpServer<S>` (`pvault_mcp::tools`).
//!
//! All 8 consolidated MCP tools delegate core query, difference-array cluster inspection, metadata & motif
//! filtering, monomer/multimer MSA synthesis, local `NeRF` 3D segment geometry, construct violation scanning,
//! co-evolutionary epistasis, and phylogenetic subclade slicing to [`VaultService<S>`] while keeping
//! stateful `ResultSetStore` handle registration in the MCP session layer.

pub(crate) mod construct_wire;
mod contrast;
mod export_formats;
mod filter_overview;
mod formatting;
mod msa_construct;
mod optimize_construct;
mod search_lookup;
mod structure_3d;
#[cfg(test)]
mod tests;

use crate::McpServer;
use crate::protocol::MAX_INLINE_SEQ_CHARS;
use pvault_core::types::SeqId;
use pvault_query::dsl::FilterExpr;
use pvault_query::service::{MetadataFilterSpec, VaultService};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

/// Resolved session handle target with vault-scoped, universe-masked, `WHERE`-intersected
/// sequence/cluster bitmaps and optional originating-query provenance
/// (`INV-E59-CROSS-CLUSTER-BOUNDS-4`).
pub(super) struct ResolvedHandleTarget<S: VaultStorage> {
    pub(super) vault_name: String,
    pub(super) vault_ptr: usize,
    pub(super) universe_scope: crate::handle_store::HandleUniverseScope,
    pub(super) svc: VaultService<S>,
    pub(super) effective_seq_bitmap: RoaringBitmap,
    pub(super) effective_cluster_bitmap: RoaringBitmap,
    pub(super) query_provenance: Option<Arc<crate::handle_store::HandleQueryProvenance>>,
}

/// Pure-ASCII stack check matching Pfam family accessions (`PF00071`, `pf00071.25`).
pub(super) fn is_pfam_family_token(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.len() < 6 || !trimmed.as_bytes()[..2].eq_ignore_ascii_case(b"PF") {
        return false;
    }
    let rest = &trimmed[2..];
    let (digits, version) = match rest.split_once('.') {
        Some((d, v)) => (d, Some(v)),
        None => (rest, None),
    };
    digits.len() >= 4
        && digits.bytes().all(|b| b.is_ascii_digit())
        && version.is_none_or(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
}

pub(super) fn is_pvault_lookup_record<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    rec: &pvault_query::service::SequenceLookupRecordDto,
) -> bool {
    SeqId::new(rec.seq_id).is_some_and(|sid| {
        reader.seq_entry(sid).is_some()
            && reader
                .metadata()
                .get_accession(sid)
                .is_ok_and(|a| a == rec.accession)
    })
}

#[inline]
pub(super) fn cap_inline_sequence(seq: String) -> String {
    if seq.len() > MAX_INLINE_SEQ_CHARS {
        format!("{}...", &seq[..MAX_INLINE_SEQ_CHARS])
    } else {
        seq
    }
}

pub(super) fn decode_seq_string<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    sid: SeqId,
) -> String {
    reader.decode_sequence(sid).map_or_else(
        |_| String::new(),
        |residues| {
            residues
                .into_iter()
                .map(|r| char::from(r.to_ascii_upper()))
                .collect()
        },
    )
}

pub(super) fn decode_p3d_chain_seq_string<S: VaultStorage>(
    p1d: &pvault_storage::reader::VaultReader<S>,
    chain_id: pvault_core::types::P3dChainId,
) -> String {
    SeqId::new(chain_id.get()).map_or_else(String::new, |sid| decode_seq_string(p1d, sid))
}

impl<S: VaultStorage> McpServer<S> {
    pub(super) fn resolve_where_spec(
        &self,
        where_clause: Option<&str>,
        reader: &pvault_storage::reader::VaultReader<S>,
        concrete_vault_opt: Option<&str>,
    ) -> anyhow::Result<(
        MetadataFilterSpec,
        Option<crate::handle_store::ResultSetHandleId>,
    )> {
        let expr = FilterExpr::parse_opt(where_clause)?;
        if expr.is_all() {
            return Ok((MetadataFilterSpec::new(FilterExpr::All), None));
        }
        let bare_handle = match &expr {
            FilterExpr::Handle(raw) => raw
                .as_str()
                .parse::<crate::handle_store::ResultSetHandleId>()
                .ok()
                .filter(|&id| self.audit_handle_policy.allows_result_set_read(id)),
            _ => None,
        };
        let resolved = expr.resolve_handles(&mut |raw_handle| {
            let seq = self
                .handles
                .get_by_str_for_vault_with_policy(
                    self.audit_handle_policy,
                    raw_handle,
                    reader,
                    concrete_vault_opt,
                )?
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Unknown, expired, or unauthorized ResultSetHandleId: {raw_handle}"
                    )
                })?;
            Ok(pvault_query::dsl::ScopedBitmap::vault_seqs(
                concrete_vault_opt.map(std::sync::Arc::from),
                seq.seq_bitmap.clone(),
            ))
        })?;
        Ok((MetadataFilterSpec::new(resolved), bare_handle))
    }

    pub(super) fn resolve_optional_where_bitmap(
        &self,
        where_clause: Option<&str>,
        svc: &VaultService<S>,
        concrete_vault_opt: Option<&str>,
    ) -> anyhow::Result<Option<RoaringBitmap>> {
        let (spec, _) = self.resolve_where_spec(where_clause, svc.reader(), concrete_vault_opt)?;
        svc.resolve_candidate_bitmap(&spec)
    }

    /// Shared resolved target for a `@h_xxxx` handle across `pvault_inspect_cluster` and
    /// `pvault_materialize_msa` (`INV-E59-CROSS-CLUSTER-BOUNDS-4`).
    pub(super) fn resolve_handle_target_for_vault(
        &self,
        requested_vault: Option<&str>,
        target_trimmed: &str,
        where_clause: Option<&str>,
    ) -> anyhow::Result<ResolvedHandleTarget<S>> {
        let id: crate::handle_store::ResultSetHandleId = target_trimmed.parse().map_err(|_| {
            anyhow::anyhow!(
                "Invalid result-set handle '{target_trimmed}'; expected '@h_0001' or '@h_<16-hex>'"
            )
        })?;
        let entry = self
            .handles
            .get_with_policy(self.audit_handle_policy, id)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Unknown, expired, or unauthorized result-set handle '{target_trimmed}' in this MCP session; re-run pvault_query, pvault_search_homologs, pvault_lookup_accession, or pvault_inspect_cluster(slice_subclade=true) to obtain a fresh handle"
                )
            })?
            .clone();
        let Some(seq_binding) = entry.seq_binding().cloned() else {
            anyhow::bail!(
                "Handle {target_trimmed} is structure-only (no sequence-vault bitmap) and cannot be used as a sequence-cluster target; query it with 'FROM structures WHERE {id} ...'"
            );
        };

        let (concrete_vname, svc) =
            self.resolve_vault_for_handle_entry(requested_vault, &seq_binding, id, where_clause)?;

        // Enforce strict pointer-level cross-vault handle isolation.
        let _ = self.handles.get_for_vault_with_policy(
            self.audit_handle_policy,
            id,
            svc.reader(),
            Some(concrete_vname.as_str()),
        )?;

        let vault_ptr = seq_binding.vault_ptr;
        let universe_scope = seq_binding.universe_scope;
        let mut effective_seq_bitmap = seq_binding.seq_bitmap;
        if let Some(umask) = svc.universe_mask() {
            effective_seq_bitmap &= umask;
        }
        if let Some(where_bm) =
            self.resolve_optional_where_bitmap(where_clause, &svc, Some(concrete_vname.as_str()))?
        {
            effective_seq_bitmap &= &where_bm;
        }
        if effective_seq_bitmap.is_empty() {
            anyhow::bail!(
                "Handle {target_trimmed} has 0 surviving sequences after applying vault/WHERE filters"
            );
        }
        let effective_cluster_bitmap = svc.reader().clusters_for_bitmap(&effective_seq_bitmap);
        if effective_cluster_bitmap.is_empty() {
            anyhow::bail!("Handle {target_trimmed} has no matched clusters");
        }
        Ok(ResolvedHandleTarget {
            vault_name: concrete_vname,
            vault_ptr,
            universe_scope,
            svc,
            effective_seq_bitmap,
            effective_cluster_bitmap,
            query_provenance: seq_binding.query_provenance,
        })
    }

    fn resolve_vault_for_handle_entry(
        &self,
        requested_vault: Option<&str>,
        seq_binding: &crate::handle_store::VaultSeqHandleBinding,
        id: crate::handle_store::ResultSetHandleId,
        where_clause: Option<&str>,
    ) -> anyhow::Result<(String, VaultService<S>)> {
        let handle_vault = seq_binding.vault_name.as_str();
        if let Some(w_str) = where_clause.map(str::trim).filter(|s| !s.is_empty()) {
            let expr = pvault_query::dsl::FilterExpr::parse(w_str)?;
            if let Some(where_vault) = self.resolve_single_handle_vault_in_expr(&expr)?
                && !where_vault.eq_ignore_ascii_case(handle_vault)
            {
                anyhow::bail!(
                    "Cross-vault handle mismatch: target handle {id} belongs to vault '{handle_vault}', while where clause references vault '{where_vault}'"
                );
            }
        }
        if Self::is_default_vault_request(requested_vault) {
            if let Some(resolved) = self.catalog.resolve_single_named_vault(handle_vault) {
                return Ok(resolved);
            }
            return self.resolve_primary_vault(None);
        }
        let resolved_group = self.resolve_vault_targets(requested_vault)?;
        if resolved_group.targets.len() > 1 {
            if let Some((m_name, m_svc)) = resolved_group
                .targets
                .iter()
                .find(|(n, _)| n.eq_ignore_ascii_case(handle_vault))
            {
                return Ok((m_name.clone(), m_svc.clone()));
            }
            anyhow::bail!(
                "Cross-vault handle mismatch: handle {id} belongs to vault '{handle_vault}', which is not a member of requested vault target '{}'",
                resolved_group.target_label
            );
        }
        resolved_group.into_primary_service_with_env()
    }

    /// Bounds inline per-cluster alignment & abstention detail arrays to `8` entries on MCP
    /// responses while preserving exact aggregate abstention counts (`INV-5.1`,
    /// `INV-E64-MCP-ZERO-PARAM-CEILING-6`).
    pub(super) fn truncate_cross_cluster_telemetry_for_mcp(
        alignments: &mut Vec<pvault_query::service::CrossClusterClusterAlignmentDto>,
        abstained: &mut Option<pvault_query::service::CrossClusterAbstentionSummaryDto>,
    ) {
        const MAX_MCP_INLINE_CLUSTER_TELEMETRY: usize = 8;
        alignments.truncate(MAX_MCP_INLINE_CLUSTER_TELEMETRY);
        if let Some(summary) = abstained.as_mut() {
            *summary = summary.truncated_for_wire(MAX_MCP_INLINE_CLUSTER_TELEMETRY);
        }
    }

    #[inline]
    pub(super) const fn is_remote_http_transport(&self) -> bool {
        matches!(
            self.artifact_transport,
            crate::ArtifactTransport::RemoteHttpSink { .. }
        )
    }

    /// Truncates a UTF-8 text artifact to `<= max_bytes` on a clean line or char boundary.
    #[must_use]
    pub(super) fn truncate_utf8_preview(bytes: &[u8], max_bytes: usize) -> (String, bool) {
        let text = String::from_utf8_lossy(bytes);
        if text.len() <= max_bytes {
            return (text.into_owned(), false);
        }
        let mut end = max_bytes;
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        let prefix = &text[..end];
        let cut = prefix
            .rfind('\n')
            .filter(|&nl| nl >= end / 2)
            .map_or(end, |nl| nl + 1);
        (text[..cut].to_owned(), true)
    }
}

/// Closed outcome of [`McpServer::write_or_sink_artifact`] eliminating parallel-option blindness
/// between local `stdio` filesystem writes and remote HTTP artifact spills
/// (`INV-MCP-REMOTE-ARTIFACT-ISOLATION-1`, `INV-MCP-ARTIFACT-RECEIPT-PARITY-5`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ArtifactDestination {
    /// Written to a local host path over `stdio`.
    LocalPath(String),
    /// Sunk into the remote HTTP artifact store with URL and optional TTL/expiry metadata.
    Remote(crate::SunkArtifactReceipt),
    /// Remote HTTP sink declined or failed to persist (e.g. oversize payload handled by turn guard).
    Unavailable,
}

impl ArtifactDestination {
    /// Splits this destination into `(output_path, remote_receipt)` for DTO/envelope assembly.
    #[must_use]
    pub(super) fn into_parts(self) -> (Option<String>, Option<crate::SunkArtifactReceipt>) {
        match self {
            Self::LocalPath(path) => (Some(path), None),
            Self::Remote(receipt) => (None, Some(receipt)),
            Self::Unavailable => (None, None),
        }
    }
}

/// Atomically stamps `"download_url"`, `"ttl_seconds"`, and `"expires_at"` onto `obj` iff a remote
/// [`crate::SunkArtifactReceipt`] is present; omits all three keys when `None` (`0 B` bloat on
/// `stdio` or non-spilled inline responses; `INV-MCP-ARTIFACT-RECEIPT-PARITY-5`).
pub(super) fn stamp_sunk_artifact_fields(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    receipt: Option<&crate::SunkArtifactReceipt>,
) {
    let Some(r) = receipt else {
        return;
    };
    obj.insert("download_url".to_owned(), serde_json::json!(r.url));
    if let Some(ttl) = r.ttl_seconds {
        obj.insert("ttl_seconds".to_owned(), serde_json::json!(ttl));
    }
    if let Some(ref exp) = r.expires_at {
        obj.insert("expires_at".to_owned(), serde_json::json!(exp));
    }
}

impl<S: VaultStorage> McpServer<S> {
    pub(super) fn write_or_sink_artifact(
        &self,
        output_path: Option<&str>,
        bytes: Vec<u8>,
    ) -> anyhow::Result<ArtifactDestination> {
        let trimmed_path = output_path.map(str::trim).filter(|s| !s.is_empty());
        match &self.artifact_transport {
            crate::ArtifactTransport::RemoteHttpSink { sink, base_origin } => {
                if let Some(path_str) = trimmed_path {
                    anyhow::bail!(
                        "Client-supplied output_path ('{path_str}') is not supported over remote HTTP MCP because the server cannot write to your local filesystem. Omit output_path to receive a downloadable download_url (and bounded inline preview where supported)."
                    );
                }
                let Some(receipt) = sink(bytes) else {
                    return Ok(ArtifactDestination::Unavailable);
                };
                if receipt.url.is_empty() {
                    return Ok(ArtifactDestination::Unavailable);
                }
                Ok(ArtifactDestination::Remote(
                    receipt.with_resolved_origin(base_origin.as_deref()),
                ))
            }
            crate::ArtifactTransport::LocalFilesystem => {
                let Some(path_str) = trimmed_path else {
                    anyhow::bail!(
                        "output_path is required when no remote HTTP artifact sink is attached"
                    );
                };
                if let Some(parent) = Path::new(path_str).parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)?;
                }
                let file = std::fs::File::create(path_str)?;
                let mut out_writer = BufWriter::with_capacity(256 * 1024, file);
                out_writer.write_all(&bytes)?;
                out_writer.flush()?;
                Ok(ArtifactDestination::LocalPath(path_str.to_string()))
            }
        }
    }
}
