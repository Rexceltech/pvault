//! Domain Tool Implementations for `McpServer<S>` (`pvault_mcp::tools`).
//!
//! All 8 consolidated MCP tools delegate core query, difference-array cluster inspection, metadata & motif
//! filtering, monomer/multimer MSA synthesis, local `NeRF` 3D segment geometry, construct violation scanning,
//! co-evolutionary epistasis, and phylogenetic subclade slicing to [`VaultService<S>`] while keeping
//! stateful `ResultSetStore` handle registration in the MCP session layer.

pub(crate) mod construct_wire;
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
use pvault_core::types::{ClusterId, SeqId};
use pvault_query::dsl::FilterExpr;
use pvault_query::reader::ClusterSelector;
use pvault_query::service::{MetadataFilterSpec, VaultService};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use std::io::{BufWriter, Write};
use std::path::Path;

pub(super) fn is_pvault_lookup_record<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    rec: &pvault_query::service::SequenceLookupRecordDto,
) -> bool {
    rec.cluster_id > 0
        || rec.is_centroid
        || SeqId::new(rec.seq_id).is_some_and(|sid| {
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
            let entry = self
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
                entry.seq_bitmap.clone(),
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

    pub(super) fn resolve_mcp_cluster_ids(
        &self,
        svc: &VaultService<S>,
        target_vault_name: Option<&str>,
        target: &str,
    ) -> anyhow::Result<Vec<ClusterId>> {
        let reader = svc.reader();
        if crate::handle_store::ResultSetHandleId::looks_like_handle_token(target) {
            let id: crate::handle_store::ResultSetHandleId = target.parse().map_err(|_| {
                anyhow::anyhow!(
                    "Invalid result-set handle '{target}'; expected '@h_0001' or '@h_<16-hex>'"
                )
            })?;
            let entry = self
                .handles
                .get_for_vault_with_policy(
                    self.audit_handle_policy,
                    id,
                    reader,
                    target_vault_name,
                )
                .map_err(|e| {
                    if e.to_string().contains("Cross-vault handle mismatch") {
                        e
                    } else {
                        anyhow::anyhow!(
                            "Unknown, expired, or unauthorized result-set handle '{target}' in this MCP session; re-run pvault_query, pvault_search_homologs, pvault_lookup_accession, or pvault_inspect_cluster(slice_subclade=true) to obtain a fresh handle"
                        )
                    }
                })?;
            let cluster_bm = if let Some(umask) = svc.universe_mask()
                && !(entry.universe_scope == crate::handle_store::HandleUniverseScope::TierMasked
                    && target_vault_name
                        .is_some_and(|tv| entry.vault_name.eq_ignore_ascii_case(tv))
                    && entry.seq_bitmap.is_subset(umask))
            {
                let masked = &entry.seq_bitmap & umask;
                std::borrow::Cow::Owned(reader.clusters_for_bitmap(&masked))
            } else {
                std::borrow::Cow::Borrowed(&entry.cluster_bitmap)
            };
            let cids: Vec<ClusterId> = cluster_bm.iter().filter_map(ClusterId::new).collect();
            if cids.is_empty() {
                anyhow::bail!("Handle {target} has no matched clusters");
            }
            return Ok(cids);
        }
        if let Ok(raw_c) = target.trim_start_matches("cluster_").parse::<u32>() {
            let cid = ClusterId::new(raw_c).ok_or_else(|| anyhow::anyhow!("Invalid cluster_id"))?;
            Ok(vec![reader.resolve_cluster(ClusterSelector::ById(cid))?])
        } else {
            Ok(vec![
                reader.resolve_cluster(ClusterSelector::ByFamily(target))?,
            ])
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

    pub(super) fn write_or_sink_artifact(
        &self,
        output_path: Option<&str>,
        bytes: Vec<u8>,
    ) -> anyhow::Result<(Option<String>, Option<String>)> {
        let trimmed_path = output_path.map(str::trim).filter(|s| !s.is_empty());
        match &self.artifact_transport {
            crate::ArtifactTransport::RemoteHttpSink { sink, base_origin } => {
                if let Some(path_str) = trimmed_path {
                    anyhow::bail!(
                        "Client-supplied output_path ('{path_str}') is not supported over remote HTTP MCP because the server cannot write to your local filesystem. Omit output_path to receive a downloadable download_url (and bounded inline preview where supported)."
                    );
                }
                let raw_url = sink(bytes);
                let resolved_url = match base_origin {
                    Some(origin) if raw_url.starts_with('/') => format!("{origin}{raw_url}"),
                    _ => raw_url,
                };
                Ok((None, Some(resolved_url)))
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
                Ok((Some(path_str.to_string()), None))
            }
        }
    }
}
