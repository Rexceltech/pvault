//! Lean 9th MCP Tool: `pvault_optimize_construct` (`RM-179`, `INV-PVVEP-OPTIMIZE-4SURFACE-1`,
//! `INV-5.1`).
//!
//! Executes single-pass `PVVEP08` Potts + Hopfield multi-mutant construct optimization with
//! `auto_lock_functional = true` and `check_developability = true` ON by default, deterministic
//! tenant-masked target resolution, fixed lean wire shape (omitting redundant per-candidate
//! `mutated_sequence` while preserving `wt_seq` + `mutations`), and exact wrapped-frame
//! `ToolEnvelopeMode::TextContentOnly` `< 16,384 B` (`INV-5.1`) compaction.

use crate::McpServer;
use crate::compaction::{MAX_MCP_RESPONSE_BYTES, ToolEnvelopeMode};
use crate::protocol::{
    McpTargetId, OptimizeConstructParams, deserialize_mcp_params, target_text_is_fasta_or_sequence,
};
use pvault_audit::ParentInputKind;
use pvault_audit::vep_landscape::{FunctionalLockSpanDto, VepDriverContext, VepTargetInput};
use pvault_audit::vep_optimize::{
    ConstructDevelopabilityDeltaDto, ConstructOptimizeResponseDto, DevelopabilityCheckMode,
    DevelopabilityConstraintPolicy, FunctionalLockPolicy, OptimizeMutationDto,
    OptimizeStrategyKind, PvvepOptimizeRequest, PvvepOptimizeService,
};
use pvault_core::epistasis::trim_bom_and_whitespace;
use pvault_core::types::{ClusterId, ConstructSpan1, SeqId};
use pvault_query::reader::ClusterSelector;
use pvault_query::service::VaultService;
use pvault_storage::backend::VaultStorage;
use serde::Serialize;
use serde_json::Value;

enum ResolvedMcpOptimizeTarget {
    SequenceOrFasta(String),
    Accession(String),
    StagedHandle {
        handle: String,
        chain: Option<String>,
    },
    InlineStructure {
        text: String,
        chain: Option<String>,
    },
}

impl ResolvedMcpOptimizeTarget {
    fn as_input(&self) -> VepTargetInput<'_> {
        match self {
            Self::SequenceOrFasta(s) => VepTargetInput::SequenceOrFasta(s),
            Self::Accession(a) => VepTargetInput::Accession(a),
            Self::StagedHandle { handle, chain } => VepTargetInput::StagedHandle {
                handle,
                chain: chain.as_deref(),
            },
            Self::InlineStructure { text, chain } => VepTargetInput::InlineStructure {
                text,
                chain: chain.as_deref(),
            },
        }
    }
}

#[derive(Clone, Serialize)]
struct McpOptimizeCandidateDto {
    rank: u16,
    mutations: Vec<OptimizeMutationDto>,
    mutation_summary: String,
    hamming_from_wt: u16,
    total_delta_e: f32,
    additive_delta_e: f32,
    epistatic_delta_e: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    evo_delta_e: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    struct3d_delta_e: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    developability: Option<ConstructDevelopabilityDeltaDto>,
}

#[derive(Clone, Serialize)]
struct McpOptimizePayloadDto {
    target_label: String,
    wt_seq: String,
    seq_len: usize,
    regime: pvault_audit::vep_landscape::VepLandscapeRegime,
    score_unit: String,
    objective: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    developability_span: Option<ConstructSpan1>,
    sigma_fused_nats: f32,
    neff: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    msa_neff: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    msa_neff_basis: Option<pvault_core::types::NeffBasisKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    msa_pool_rows: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cluster_neff: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cluster_neff_basis: Option<pvault_core::types::NeffBasisKind>,
    msa_source: pvault_audit::MsaSourceKind,
    vep_model_label: String,
    strategy: OptimizeStrategyKind,
    min_mutations: u16,
    max_mutations: u16,
    seed: u64,
    auto_lock_functional: bool,
    total_locked_sites: usize,
    mutable_sites_count: usize,
    functional_locks: Vec<FunctionalLockSpanDto>,
    functional_locks_truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    lock_coverage_note: Option<String>,
    total_candidates: usize,
    candidates_truncated: bool,
    candidates: Vec<McpOptimizeCandidateDto>,
}

fn resolve_cluster_to_target<S: VaultStorage>(
    svc: &VaultService<S>,
    cid: ClusterId,
    raw_label: &str,
) -> anyhow::Result<ResolvedMcpOptimizeTarget> {
    let reader = svc.reader();
    let entry = reader
        .cluster_meta(cid)
        .ok_or_else(|| anyhow::anyhow!("Unknown cluster '{raw_label}'"))?;
    let start_sid = entry.first_seq_id;
    let end_sid = start_sid.saturating_add(entry.member_count);
    let umask = svc.universe_mask();
    let permitted_sid = (start_sid..end_sid).find_map(|raw_id| {
        let sid = SeqId::new(raw_id)?;
        if umask.is_some_and(|m| !m.contains(raw_id)) {
            return None;
        }
        Some(sid)
    });
    let Some(sid) = permitted_sid else {
        anyhow::bail!("Cluster '{raw_label}' has no permitted sequences in this vault scope");
    };
    if let Ok(acc) = reader.metadata().get_accession(sid) {
        let trimmed = acc.trim();
        if !trimmed.is_empty() {
            return Ok(ResolvedMcpOptimizeTarget::Accession(trimmed.to_owned()));
        }
    }
    let residues = reader.decode_sequence(sid)?;
    let seq: String = residues
        .into_iter()
        .map(pvault_core::types::Residue::to_char)
        .collect();
    if seq.is_empty() {
        anyhow::bail!("Resolved sequence for cluster '{raw_label}' is empty");
    }
    Ok(ResolvedMcpOptimizeTarget::SequenceOrFasta(seq))
}

fn parse_staged_handle_and_chain(raw: &str) -> Option<(String, Option<String>)> {
    let trimmed = raw.trim();
    if !trimmed.starts_with("@s_") {
        return None;
    }
    let (h, chain_opt) = match trimmed.split_once('#') {
        Some((handle_part, chain_part)) => {
            let c = chain_part.trim();
            (handle_part.trim(), (!c.is_empty()).then(|| c.to_owned()))
        }
        None => (trimmed, None),
    };
    Some((h.to_owned(), chain_opt))
}

fn wrapped_text_content_len(req_id: &Value, payload: &Value) -> anyhow::Result<usize> {
    let resp = ToolEnvelopeMode::TextContentOnly.wrap_tool_payload(req_id.clone(), payload)?;
    Ok(serde_json::to_string(&resp)?.len())
}

fn build_mcp_optimize_value(
    report: ConstructOptimizeResponseDto,
    req_id: &Value,
) -> anyhow::Result<Value> {
    let total_lock_spans = report.functional_locks.len();
    let total_candidates = report.candidates.len();
    let mut dto = McpOptimizePayloadDto {
        target_label: report.target_label,
        wt_seq: report.wt_seq,
        seq_len: report.seq_len,
        regime: report.regime,
        score_unit: report.score_unit,
        objective: report.objective,
        developability_span: report.developability_span,
        sigma_fused_nats: report.sigma_fused_nats,
        neff: report.neff,
        msa_neff: report.msa_neff,
        msa_neff_basis: report.msa_neff_basis,
        msa_pool_rows: report.msa_pool_rows,
        cluster_neff: report.cluster_neff,
        cluster_neff_basis: report.cluster_neff_basis,
        msa_source: report.msa_source,
        vep_model_label: report.vep_model_label,
        strategy: report.strategy,
        min_mutations: report.min_mutations,
        max_mutations: report.max_mutations,
        seed: report.seed,
        auto_lock_functional: report.auto_lock_functional,
        total_locked_sites: report.total_locked_sites,
        mutable_sites_count: report.mutable_sites_count,
        functional_locks: report.functional_locks,
        functional_locks_truncated: false,
        lock_coverage_note: report.lock_coverage_note,
        total_candidates,
        candidates_truncated: false,
        candidates: report
            .candidates
            .into_iter()
            .map(|c| McpOptimizeCandidateDto {
                rank: c.rank,
                mutations: c.mutations,
                mutation_summary: c.mutation_summary,
                hamming_from_wt: c.hamming_from_wt,
                total_delta_e: c.total_delta_e,
                additive_delta_e: c.additive_delta_e,
                epistatic_delta_e: c.epistatic_delta_e,
                evo_delta_e: c.evo_delta_e,
                struct3d_delta_e: c.struct3d_delta_e,
                developability: c.developability,
            })
            .collect(),
    };

    let mut val = serde_json::to_value(&dto)?;
    crate::compaction::normalize_mcp_json_floats(&mut val);
    if wrapped_text_content_len(req_id, &val)? < MAX_MCP_RESPONSE_BYTES {
        return Ok(val);
    }

    // Deterministically shrink RLE functional_locks spans only when a pathological protein exceeds
    // the 16 KiB MCP ceiling (24 -> 8 -> 0) before popping candidates (`INV-W2B-MCP-BUDGET-2`).
    for cap in [24usize, 8usize, 0usize] {
        if dto.functional_locks.len() > cap {
            dto.functional_locks.truncate(cap);
            dto.functional_locks_truncated = total_lock_spans > cap;
            val = serde_json::to_value(&dto)?;
            crate::compaction::normalize_mcp_json_floats(&mut val);
            if wrapped_text_content_len(req_id, &val)? < MAX_MCP_RESPONSE_BYTES {
                return Ok(val);
            }
        }
    }

    // Pop trailing candidates until wrapped TextContentOnly frame is strictly < 16,384 B (INV-5.1).
    while !dto.candidates.is_empty() {
        dto.candidates.pop();
        dto.candidates_truncated = true;
        val = serde_json::to_value(&dto)?;
        crate::compaction::normalize_mcp_json_floats(&mut val);
        if wrapped_text_content_len(req_id, &val)? < MAX_MCP_RESPONSE_BYTES {
            return Ok(val);
        }
    }

    Ok(val)
}

fn resolve_single_token_optimize_target<S: VaultStorage>(
    svc: &VaultService<S>,
    trimmed: &str,
) -> anyhow::Result<ResolvedMcpOptimizeTarget> {
    let reader = svc.reader();
    let meta = reader.metadata();
    if let Some(sid) = meta.lookup_accession(trimmed) {
        if svc.universe_mask().is_some_and(|m| !m.contains(sid.get())) {
            anyhow::bail!("Accession '{trimmed}' is not accessible in this vault scope");
        }
        return Ok(ResolvedMcpOptimizeTarget::Accession(trimmed.to_owned()));
    }
    if let Some(lim) = std::num::NonZeroU32::new(16) {
        let stem_hits = meta.lookup_accession_stem_fast(trimmed, lim);
        if !stem_hits.is_empty() {
            if stem_hits
                .iter()
                .any(|(sid, _)| svc.universe_mask().is_none_or(|m| m.contains(sid.get())))
            {
                return Ok(ResolvedMcpOptimizeTarget::Accession(trimmed.to_owned()));
            }
            anyhow::bail!("Accession '{trimmed}' is not accessible in this vault scope");
        }
    }
    if svc.universe_mask().is_none()
        && svc.structure_vault().is_some_and(|p3d| {
            p3d.resolve_canonical_parent_for_token(trimmed)
                .ok()
                .flatten()
                .is_some()
        })
    {
        return Ok(ResolvedMcpOptimizeTarget::Accession(trimmed.to_owned()));
    }
    if let Ok(cid) = reader.resolve_cluster(ClusterSelector::ByFamily(trimmed)) {
        return resolve_cluster_to_target(svc, cid, trimmed);
    }
    if target_text_is_fasta_or_sequence(trimmed) {
        return Ok(ResolvedMcpOptimizeTarget::SequenceOrFasta(
            trimmed.to_owned(),
        ));
    }
    anyhow::bail!(
        "Unrecognized target '{trimmed}': provide a vault/.p3d accession, cluster ID/family, @s_<hex> staged structure, inline .pdb/.cif, or amino-acid sequence (>=15 canonical residues or FASTA)"
    )
}

impl<S: VaultStorage> McpServer<S> {
    fn resolve_mcp_optimize_target(
        &self,
        svc: &VaultService<S>,
        target: &McpTargetId,
    ) -> anyhow::Result<ResolvedMcpOptimizeTarget> {
        match target {
            McpTargetId::NumericId(raw_cid) => {
                let cid = ClusterId::new(*raw_cid)
                    .ok_or_else(|| anyhow::anyhow!("Invalid cluster_id {raw_cid}"))?;
                let resolved_cid = svc.reader().resolve_cluster(ClusterSelector::ById(cid))?;
                resolve_cluster_to_target(svc, resolved_cid, &raw_cid.to_string())
            }
            McpTargetId::Text(raw) => {
                let trimmed = trim_bom_and_whitespace(raw);
                if trimmed.is_empty() {
                    anyhow::bail!(
                        "target must not be empty (provide an accession, sequence/FASTA, @s_<hex>[#<chain>], or cluster ID/family)"
                    );
                }
                // Step 1: Transport-policy local structure file gate (`RemoteHttp` fails closed pre-dispatch).
                let (resolved_text, local_chain) =
                    self.resolve_mcp_structure_input(trimmed, "target")?;
                if matches!(resolved_text, std::borrow::Cow::Owned(_)) {
                    return Ok(ResolvedMcpOptimizeTarget::InlineStructure {
                        text: resolved_text.into_owned(),
                        chain: local_chain,
                    });
                }

                // Step 2: Staged structure handle (`@s_<16-hex>[#<chain>]`).
                if let Some((handle, chain)) = parse_staged_handle_and_chain(trimmed) {
                    return Ok(ResolvedMcpOptimizeTarget::StagedHandle { handle, chain });
                }

                // Step 3: Inline `.pdb`/`.cif` text or FASTA / multi-line sequence.
                match ParentInputKind::classify(trimmed) {
                    ParentInputKind::InlineStructureText(text) => {
                        return Ok(ResolvedMcpOptimizeTarget::InlineStructure {
                            text: text.to_owned(),
                            chain: None,
                        });
                    }
                    ParentInputKind::InlineFasta(fasta)
                    | ParentInputKind::BareRawSequence(fasta) => {
                        return Ok(ResolvedMcpOptimizeTarget::SequenceOrFasta(fasta.to_owned()));
                    }
                    ParentInputKind::StagedHandle(h) => {
                        let (handle, chain) =
                            parse_staged_handle_and_chain(h).unwrap_or((h.to_owned(), None));
                        return Ok(ResolvedMcpOptimizeTarget::StagedHandle { handle, chain });
                    }
                    ParentInputKind::SingleTokenAccession(_)
                    | ParentInputKind::LocalStructurePath { .. } => {}
                }

                // Step 4: Explicit numeric cluster ID or `"cluster_<N>"`.
                if let Some(cid_num_str) = trimmed.strip_prefix("cluster_")
                    && let Ok(raw_cid) = cid_num_str.parse::<u32>()
                {
                    let cid = ClusterId::new(raw_cid)
                        .ok_or_else(|| anyhow::anyhow!("Invalid cluster_id {raw_cid}"))?;
                    let resolved_cid = svc.reader().resolve_cluster(ClusterSelector::ById(cid))?;
                    return resolve_cluster_to_target(svc, resolved_cid, trimmed);
                }
                if trimmed.bytes().all(|b| b.is_ascii_digit())
                    && let Ok(raw_cid) = trimmed.parse::<u32>()
                {
                    let cid = ClusterId::new(raw_cid)
                        .ok_or_else(|| anyhow::anyhow!("Invalid cluster_id {raw_cid}"))?;
                    let resolved_cid = svc.reader().resolve_cluster(ClusterSelector::ById(cid))?;
                    return resolve_cluster_to_target(svc, resolved_cid, trimmed);
                }

                // Step 5: Single-token accession (exact + stem fallback with tenant mask, then .p3d) -> family cluster -> bare single-line AA sequence.
                resolve_single_token_optimize_target(svc, trimmed)
            }
        }
    }

    pub(crate) fn tool_optimize_construct_for_id(
        &mut self,
        args: &Value,
        req_id: &Value,
    ) -> anyhow::Result<Value> {
        let params: OptimizeConstructParams =
            deserialize_mcp_params("pvault_optimize_construct", args)?;
        let (min_mutations, max_mutations) = params.resolve_budget()?;
        let top_k = params.resolve_top_k()?;
        let intent = params.resolve_intent()?;
        let (_, svc) = self.resolve_primary_vault(params.vault.as_deref())?;
        let ctx = VepDriverContext::from_service(&svc)?;
        let resolved_target = self.resolve_mcp_optimize_target(&svc, &params.target)?;

        let mut req = PvvepOptimizeRequest::with_defaults(resolved_target.as_input());
        req.min_mutations = min_mutations;
        req.max_mutations = max_mutations;
        req.lock_policy = FunctionalLockPolicy::AutoLockFunctional;
        req.lock_sites = params.lock_sites.as_deref();
        req.strategy = OptimizeStrategyKind::BeamThenMcmc;
        req.top_k = top_k;
        req.min_pairwise_hamming = 1;
        req.seed = pvault_audit::vep_optimize::DEFAULT_OPTIMIZE_SEED;
        req.developability_mode = DevelopabilityCheckMode::Enabled;
        req.developability_constraints = DevelopabilityConstraintPolicy::from_bool(
            params.enforce_developability_constraints.unwrap_or(false),
        );
        req.intent = intent;
        req.staged_resolver = self.staged_structure_resolver.as_deref();

        let report = PvvepOptimizeService::optimize(&ctx, &req)?;
        build_mcp_optimize_value(report, req_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::JsonRpcRequest;
    use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};
    use pvault_core::types::{PfamTier, TopologyMode};
    use pvault_query::service::{MappedPvvepModel, VaultService};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use serde_json::json;
    use std::fmt::Write as _;
    use std::sync::Arc;

    fn build_tiny_vault_with_vep(
        dir: &std::path::Path,
        seed_tier_only: bool,
    ) -> McpServer<LocalMmapStorage> {
        let sto = concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID OptFam\n",
            "#=GF AC PF99001.1\n",
            "OPT_WT/1-30 ACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n",
            "OPT_H1/1-30 ACDEFGHIKLMNPQRSTVWYACDEFGHIKM\n",
            "OPT_H2/1-30 ACDEFGHIKLMNPQRSTVWYACDEFGHIKV\n",
            "//\n"
        );
        let vault_path = dir.join("opt.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        pvault_test_utils::parse_stockholm_stream(std::io::Cursor::new(sto.as_bytes()), |c| {
            writer.add_cluster(c)
        })
        .expect("parse stockholm");
        writer.finish(&vault_path).expect("finish vault");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open")).expect("reader"),
        );

        let model_buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
            s3d_hidden_dim: 16,
            evo_hidden_dim: 16,
            s3d_num_layers: 1,
            evo_num_layers: 1,
            evo_hopfield_rank: 2,
            ..SyntheticPvvep08Spec::default()
        });
        let model_path = dir.join("opt_mcp.pvvep");
        std::fs::write(&model_path, model_buf.as_bytes()).expect("write model");
        let vep = Arc::new(MappedPvvepModel::open(&model_path).expect("open vep"));

        let mut mcp = McpServer::with_shared(Arc::clone(&reader)).with_vep_model(Arc::clone(&vep));
        if seed_tier_only {
            let masked_svc = VaultService::new(Arc::clone(&reader))
                .with_vep_model(vep)
                .with_pfam_tier(PfamTier::Seed)
                .expect("with_pfam_tier");
            mcp = mcp
                .with_named_vault("masked", masked_svc)
                .with_default_vault_name("masked");
        }
        mcp
    }

    #[test]
    fn test_mcp_optimize_construct_bare_seq_cluster_and_frame_budget() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut mcp = build_tiny_vault_with_vep(dir.path(), false);

        // 1. Bare single-line canonical AA sequence target (previously broken via from_polymorphic).
        let bare_req = JsonRpcRequest {
            jsonrpc: "2.0".to_owned(),
            id: json!(1),
            method: "tools/call".to_owned(),
            params: json!({
                "name": "pvault_optimize_construct",
                "arguments": {
                    "target": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL",
                    "budget": "1-2",
                    "top_k": 3,
                    "lock_sites": "1-3"
                }
            }),
        };
        let frame_str = mcp.handle_jsonrpc(bare_req).expect("handle_jsonrpc");
        assert!(
            frame_str.len() < MAX_MCP_RESPONSE_BYTES,
            "MCP optimize frame ({} B) must stay < {MAX_MCP_RESPONSE_BYTES} B (INV-5.1)",
            frame_str.len()
        );
        let frame: Value = serde_json::from_str(&frame_str).expect("parse frame");
        assert!(frame["error"].is_null(), "unexpected error: {frame}");
        let inner_text = frame["result"]["content"][0]["text"]
            .as_str()
            .expect("content text");
        let payload: Value = serde_json::from_str(inner_text).expect("parse inner json");
        assert_eq!(payload["score_unit"], json!("calibrated_nats"));
        assert_eq!(payload["wt_seq"], json!("ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"));
        let cands = payload["candidates"].as_array().expect("candidates array");
        assert!(!cands.is_empty());
        // Lean MCP omits redundant mutated_sequence per candidate while keeping wt_seq + mutations.
        assert!(cands[0].get("mutated_sequence").is_none());
        assert!(cands[0]["mutations"].is_array());
        assert!(cands[0]["developability"].is_object());

        // 2. Numeric cluster ID and Pfam family name targets resolve cleanly.
        let by_cid = mcp
            .call_tool(
                "pvault_optimize_construct",
                &json!({ "target": 0, "budget": "1", "top_k": 2 }),
            )
            .expect("optimize by numeric cluster id");
        assert_eq!(by_cid["seq_len"], json!(30));
        let by_fam = mcp
            .call_tool(
                "pvault_optimize_construct",
                &json!({ "target": "PF99001.1", "budget": "1", "top_k": 2 }),
            )
            .expect("optimize by family name");
        assert_eq!(by_fam["seq_len"], json!(30));

        // 3. Bare accession stem ("OPT_WT" matching "OPT_WT/1-30") resolves identically to CLI/REST.
        let by_stem = mcp
            .call_tool(
                "pvault_optimize_construct",
                &json!({ "target": "OPT_WT", "budget": "1", "top_k": 2 }),
            )
            .expect("optimize by bare accession stem");
        assert_eq!(by_stem["seq_len"], json!(30));
        assert_eq!(by_stem["target_label"], json!("OPT_WT/1-30"));

        // 4. Opt-in `enforce_developability_constraints: true` switches objective and filters free Cys.
        let constrained = mcp
            .call_tool(
                "pvault_optimize_construct",
                &json!({
                    "target": "OPT_WT",
                    "budget": "1",
                    "top_k": 3,
                    "enforce_developability_constraints": true
                }),
            )
            .expect("optimize with hard developability constraints");
        assert_eq!(
            constrained["objective"],
            json!(pvault_audit::vep_optimize::OPTIMIZE_OBJECTIVE_CONSTRAINED_PVVEP08_NATS)
        );
        for cand in constrained["candidates"].as_array().expect("candidates") {
            assert_eq!(
                cand["developability"]["introduced_free_cys_count"],
                json!(0)
            );
        }
    }

    #[test]
    fn test_mcp_optimize_stem_respects_tenant_mask() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut masked_mcp = build_tiny_vault_with_vep(dir.path(), true);
        let err = masked_mcp
            .call_tool(
                "pvault_optimize_construct",
                &json!({ "target": "OPT_WT", "budget": "1", "top_k": 2 }),
            )
            .expect_err("masked bare stem must fail closed");
        assert!(
            err.to_string()
                .contains("not accessible in this vault scope"),
            "unexpected masked bare stem error: {err}"
        );
    }

    #[test]
    fn test_mcp_optimize_tenant_mask_and_remote_http_local_path_rejection() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Seed-only tier mask excludes all non-seed sequences in cluster 0 -> fail closed!
        let mut masked_mcp = build_tiny_vault_with_vep(dir.path(), true);
        let err_cid = masked_mcp
            .call_tool("pvault_optimize_construct", &json!({ "target": 0 }))
            .expect_err("masked cluster must fail closed");
        assert!(err_cid.to_string().contains("no permitted sequences"));
        let err_acc = masked_mcp
            .call_tool(
                "pvault_optimize_construct",
                &json!({ "target": "OPT_WT/1-30" }),
            )
            .expect_err("masked accession must fail closed");
        assert!(err_acc.to_string().contains("not accessible"));

        // RemoteHttp transport rejects local .pdb paths pre-dispatch.
        let mut remote_mcp =
            build_tiny_vault_with_vep(dir.path(), false).with_artifact_sink(Arc::new(|_| {
                Some(crate::SunkArtifactReceipt::from_url(
                    "/result/download/unused",
                ))
            }));
        let err_path = remote_mcp
            .call_tool(
                "pvault_optimize_construct",
                &json!({ "target": "/etc/passwd.pdb" }),
            )
            .expect_err("RemoteHttp must reject local .pdb path pre-dispatch");
        assert!(
            err_path
                .to_string()
                .contains("not accessible over remote HTTP MCP")
        );
    }

    fn build_worst_case_mcp_candidate(
        rank: u16,
        wt_seq: &str,
    ) -> pvault_audit::vep_optimize::OptimizedConstructCandidateDto {
        let muts: Vec<OptimizeMutationDto> = (0..10u16)
            .map(|j| {
                let p = 100 + rank * 12 + j;
                OptimizeMutationDto {
                    notation: format!("A{p}V"),
                    pos_1based: p,
                    wt_aa: "A".to_owned(),
                    mut_aa: "V".to_owned(),
                }
            })
            .collect();
        let mut summary = String::new();
        for (k, m) in muts.iter().enumerate() {
            if k > 0 {
                summary.push(':');
            }
            let _ = write!(summary, "{}", m.notation);
        }
        pvault_audit::vep_optimize::OptimizedConstructCandidateDto {
            rank,
            mutations: muts,
            mutation_summary: summary,
            hamming_from_wt: 10,
            total_delta_e: 2.5,
            additive_delta_e: 2.0,
            epistatic_delta_e: 0.5,
            evo_delta_e: Some(2.1),
            struct3d_delta_e: Some(1.8),
            mutated_sequence: wt_seq.to_owned(),
            developability: Some(ConstructDevelopabilityDeltaDto {
                pi_wt: 6.0,
                pi_mutant: 6.1,
                pi_delta: 0.1,
                net_charge_ph74_wt: -1.0,
                net_charge_ph74_mutant: -0.9,
                net_charge_ph74_delta: 0.1,
                gravy_wt: 0.1,
                gravy_mutant: 0.15,
                gravy_delta: 0.05,
                solubility_wt: 0.55,
                solubility_mutant: 0.54,
                solubility_delta: -0.01,
                introduced_free_cys_count: 0,
                introduced_free_cys_positions: Vec::new(),
                introduced_liabilities: Vec::new(),
                has_3d_surface: true,
                exposed_mutations_count: Some(6),
                boundary_mutations_count: Some(0),
                buried_mutations_count: Some(4),
                exposed_hydrophobic_gain_count: Some(2),
                max_mutated_site_wt_sap_8a: Some(0.42),
                surface_note: Some("6 exposed, 4 buried (max WT SAP-8A=0.42)".to_owned()),
                developability_warnings: Vec::new(),
            }),
        }
    }

    #[test]
    fn test_mcp_optimize_wrapped_frame_compaction_never_exceeds_16k() {
        // Construct a worst-case 1800-aa response with 20 candidates and 60 functional locks
        // and verify `build_mcp_optimize_value` trims deterministically so the wrapped
        // TextContentOnly JSON-RPC frame stays strictly < 16,384 B (INV-5.1) without Stage C.
        let wt_seq = "A".repeat(1800);
        // 60 disconnected single-residue lock spans (odd positions 1, 3, ..., 119) to stress-test
        // worst-case MCP compaction under RLE encoding.
        let locks: Vec<FunctionalLockSpanDto> = (0..60u16)
            .map(|k| {
                let p = k * 2 + 1;
                FunctionalLockSpanDto {
                    start: p,
                    end: p,
                    mask: 1,
                    reasons: vec![
                        pvault_audit::vep_landscape::FunctionalLockReason::CatalyticActiveSite,
                    ],
                    wt_aa: Some('A'),
                }
            })
            .collect();
        let candidates: Vec<pvault_audit::vep_optimize::OptimizedConstructCandidateDto> = (1
            ..=20u16)
            .map(|rank| build_worst_case_mcp_candidate(rank, &wt_seq))
            .collect();
        let report = ConstructOptimizeResponseDto {
            target_label: "giant_test".to_owned(),
            wt_seq,
            seq_len: 1800,
            regime: pvault_audit::vep_landscape::VepLandscapeRegime::Dual3dEvo,
            score_unit: "calibrated_nats".to_owned(),
            objective: pvault_audit::vep_optimize::OPTIMIZE_OBJECTIVE_PURE_PVVEP08_NATS.to_owned(),
            developability_span: ConstructSpan1::from_raw_1based(1, 1800),
            sigma_fused_nats: 1.0,
            neff: 120.0,
            msa_neff: Some(120.0),
            msa_pool_rows: Some(1024),
            msa_neff_basis: Some(pvault_core::types::NeffBasisKind::RawSampleEkebergPool),
            cluster_neff: Some(45.0),
            cluster_neff_basis: Some(pvault_core::types::NeffBasisKind::HorvitzThompsonCluster),
            msa_source: pvault_audit::MsaSourceKind::PooledMultiCluster,
            vep_model_label: "pvvep08".to_owned(),
            strategy: OptimizeStrategyKind::BeamThenMcmc,
            min_mutations: 1,
            max_mutations: 10,
            seed: 42,
            auto_lock_functional: true,
            total_locked_sites: 60,
            mutable_sites_count: 1740,
            functional_locks: locks,
            lock_coverage_note: None,
            candidates,
        };
        let req_id = json!("req-large-1");
        let val = build_mcp_optimize_value(report, &req_id).expect("compact");
        let frame_len = wrapped_text_content_len(&req_id, &val).expect("wrap");
        assert!(
            frame_len < MAX_MCP_RESPONSE_BYTES,
            "wrapped TextContentOnly frame ({frame_len} B) must be strictly < {MAX_MCP_RESPONSE_BYTES} B"
        );
        assert_eq!(val["total_candidates"], json!(20));
        assert!(
            !val["candidates"].as_array().expect("candidates").is_empty(),
            "compaction must preserve leading top-ranked candidates rather than falling back to Stage C"
        );
    }

    #[test]
    fn test_mcp_optimize_rle_sp_disulfide_and_zn_locks_never_truncate() {
        use pvault_audit::vep_landscape::FunctionalLockReason;

        let wt_seq = "A".repeat(160);
        // 26-aa signal peptide (1..=26) + interior disulfide Cys (60, 110) + 4 interior Zn2+
        // coordination residues (80, 83, 95, 98) = 32 total locked sites across 7 compact RLE spans!
        let locks = vec![
            FunctionalLockSpanDto {
                start: 1,
                end: 26,
                mask: 0,
                reasons: vec![FunctionalLockReason::SignalPeptide],
                wt_aa: None,
            },
            FunctionalLockSpanDto {
                start: 60,
                end: 60,
                mask: 4,
                reasons: vec![FunctionalLockReason::IntrachainDisulfide],
                wt_aa: Some('C'),
            },
            FunctionalLockSpanDto {
                start: 80,
                end: 80,
                mask: 2,
                reasons: vec![FunctionalLockReason::CofactorMetalContact],
                wt_aa: Some('C'),
            },
            FunctionalLockSpanDto {
                start: 83,
                end: 83,
                mask: 2,
                reasons: vec![FunctionalLockReason::CofactorMetalContact],
                wt_aa: Some('C'),
            },
            FunctionalLockSpanDto {
                start: 95,
                end: 95,
                mask: 2,
                reasons: vec![FunctionalLockReason::CofactorMetalContact],
                wt_aa: Some('H'),
            },
            FunctionalLockSpanDto {
                start: 98,
                end: 98,
                mask: 2,
                reasons: vec![FunctionalLockReason::CofactorMetalContact],
                wt_aa: Some('C'),
            },
            FunctionalLockSpanDto {
                start: 110,
                end: 110,
                mask: 4,
                reasons: vec![FunctionalLockReason::IntrachainDisulfide],
                wt_aa: Some('C'),
            },
        ];
        let total_locked: usize = locks.iter().map(FunctionalLockSpanDto::residue_count).sum();
        assert_eq!(total_locked, 32);
        let report = ConstructOptimizeResponseDto {
            target_label: "erfad_like".to_owned(),
            wt_seq: wt_seq.clone(),
            seq_len: wt_seq.len(),
            regime: pvault_audit::vep_landscape::VepLandscapeRegime::Dual3dEvo,
            score_unit: "calibrated_nats".to_owned(),
            objective: pvault_audit::vep_optimize::OPTIMIZE_OBJECTIVE_PURE_PVVEP08_NATS.to_owned(),
            developability_span: ConstructSpan1::from_raw_1based(27, 160),
            sigma_fused_nats: 1.0,
            neff: 80.0,
            msa_neff: Some(80.0),
            msa_pool_rows: Some(512),
            msa_neff_basis: Some(pvault_core::types::NeffBasisKind::RawSampleEkebergPool),
            cluster_neff: Some(40.0),
            cluster_neff_basis: Some(pvault_core::types::NeffBasisKind::HorvitzThompsonCluster),
            msa_source: pvault_audit::MsaSourceKind::SingleCluster,
            vep_model_label: "pvvep08".to_owned(),
            strategy: OptimizeStrategyKind::BeamThenMcmc,
            min_mutations: 1,
            max_mutations: 3,
            seed: 42,
            auto_lock_functional: true,
            total_locked_sites: total_locked,
            mutable_sites_count: wt_seq.len() - total_locked,
            functional_locks: locks,
            lock_coverage_note: None,
            candidates: vec![build_worst_case_mcp_candidate(1, &wt_seq)],
        };
        let req_id = json!("req-rle-1");
        let val = build_mcp_optimize_value(report, &req_id).expect("rle payload");
        assert_eq!(val["functional_locks_truncated"], json!(false));
        assert_eq!(val["total_locked_sites"], json!(32));
        let fl = val["functional_locks"].as_array().expect("rle spans");
        assert_eq!(fl.len(), 7);
        assert_eq!(fl[0]["start"], json!(1));
        assert_eq!(fl[0]["end"], json!(26));
        assert!(fl[0].get("wt_aa").is_none());
        assert_eq!(fl[1]["start"], json!(60));
        assert_eq!(fl[1]["wt_aa"], json!("C"));
        assert_eq!(fl[6]["start"], json!(110));
        assert_eq!(fl[6]["reasons"], json!(["intrachain_disulfide"]));
    }
}
