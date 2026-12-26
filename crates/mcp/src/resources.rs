//! `.rodata`-backed MCP Resource Discovery (`resources/list`), Parameterized URI Templates
//! (`resources/templates/list`), and Bounded Resource Resolution (`resources/read`, `< 4,096 B`,
//! `INV-5.1` & `INV-MCP-CATALOG-RESOURCES`).

use crate::compaction::MAX_MCP_AUDIT_RESOURCE_BYTES;
use crate::handle_store::{
    AuditHandlePolicy, AuditReportHandleId, AuditReportStore, StoredAuditReport,
    TextArtifactHandleId, TextArtifactStore,
};
use serde_json::{Value, json};

/// Execution cost tiers of the 67-field `WHERE` DSL (`INV-DSL-CANONICAL-FIELDS-1`, `Option<WhereDslTier>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WhereDslTier {
    /// Tier 0: $O(1)$ inverted `RoaringBitmap` & dictionary indexes (`tax_id`, `clade`, `family`, `has_3d`, `arch`, `ec`, etc.).
    Tier0 = 1,
    /// Tier 1: $O(1)$ per-cluster header arena scans (`cluster_size`, `centroid_len`, `conserved_pct`).
    Tier1 = 2,
    /// Tier 2: Per-member alignment & length metadata (`len`, `pct_id`, `cov`, `is_centroid`).
    Tier2 = 3,
    /// Tier 3A: SIMD biophysical & 1D PROSITE motif evaluation (`pi`, `gravy`, `cys`, `motif`, `n_term_*`, `c_term_*`).
    Tier3a = 4,
    /// Tier 3B: Companion `.p3d` structure, DSSP, `3Di`, hinge & catalytic triad evaluation (`plddt`, `motif_3di`, `triad`, `hinge_rmsd`).
    Tier3b = 5,
}

const _: () = assert!(core::mem::size_of::<Option<WhereDslTier>>() == 1);

impl WhereDslTier {
    /// All 5 canonical `WHERE` DSL execution tiers in ascending evaluation cost order.
    pub const ALL: [Self; 5] = [
        Self::Tier0,
        Self::Tier1,
        Self::Tier2,
        Self::Tier3a,
        Self::Tier3b,
    ];

    /// Parses a case-insensitive tier slug (`"tier0"`, `"0"`, `"tier3a"`, `"3a"`, `"tier3b"`, `"3b"`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "tier0" | "tier_0" | "0" => Some(Self::Tier0),
            "tier1" | "tier_1" | "1" => Some(Self::Tier1),
            "tier2" | "tier_2" | "2" => Some(Self::Tier2),
            "tier3a" | "tier_3a" | "3a" => Some(Self::Tier3a),
            "tier3b" | "tier_3b" | "3b" => Some(Self::Tier3b),
            _ => None,
        }
    }

    /// Returns the canonical lowercase identifier for this tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tier0 => "tier0",
            Self::Tier1 => "tier1",
            Self::Tier2 => "tier2",
            Self::Tier3a => "tier3a",
            Self::Tier3b => "tier3b",
        }
    }

    /// Returns the human-readable cost and index summary for this tier.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Tier0 => "Tier 0 — O(1) RoaringBitmap & CSR Dictionary Indexes",
            Self::Tier1 => "Tier 1 — O(1) Per-Cluster Header Arena",
            Self::Tier2 => "Tier 2 — Member Alignment & Length Metadata",
            Self::Tier3a => {
                "Tier 3A — SoA Quantized Biophysics, Terminal Windows & 1D PROSITE Motifs"
            }
            Self::Tier3b => {
                "Tier 3B — Companion .p3d 3D Structure, DSSP, 3Di, Hinge & Triad Geometry"
            }
        }
    }
}

/// Returns the static MCP `resources/list` discovery payload (`< 4,096 B`, `INV-MCP-CATALOG-RESOURCES`).
#[must_use]
pub fn list_resources_payload() -> Value {
    json!({
        "resources": [
            {
                "uri": "pvault://catalog/presets",
                "name": "Scientific Query Playbook (@preset:<id>)",
                "mimeType": "application/json",
                "description": "30 categorized scientific & protein-engineering WHERE presets (@preset:cytosolic_cys_free, @preset:ploop_ntpase_walker_ab, etc.). Read 'pvault://catalog/presets/<category_or_id>' for full WHERE clauses."
            },
            {
                "uri": "pvault://catalog/motifs/curated",
                "name": "Curated Named Motifs (@<motif>)",
                "mimeType": "application/json",
                "description": "90 curated biological, catalytic, cofactor, liability, cleavage, trafficking, SLiM, and 3Di motifs (@walker_a, @n_glycosylation, @zinc_finger_c2h2, @tev_protease). Read 'pvault://catalog/motifs/curated/<category>' for patterns."
            },
            {
                "uri": "pvault://catalog/motifs/prosite/1",
                "name": "Official ExPASy PROSITE Motifs (Pages 1..=53)",
                "mimeType": "application/json",
                "description": "1,304 official ExPASy prosite.dat TYPE=PATTERN motifs (@PS00001..@PS60032 or @<PROSITE_ID>), paginated at 25 entries/page via 'pvault://catalog/motifs/prosite/<page>'."
            },
            {
                "uri": "pvault://catalog/motifs/lookup/walker",
                "name": "Named Motif & PROSITE Search (pvault://catalog/motifs/lookup/<query>)",
                "mimeType": "application/json",
                "description": "Resolve or search any @motif handle, PROSITE accession (@PSxxxxx), or keyword via 'pvault://catalog/motifs/lookup/<query>'."
            },
            {
                "uri": "pvault://schema/where-dsl",
                "name": "4-Tier WHERE DSL Field, Unit & Operator Reference",
                "mimeType": "application/json",
                "description": "Complete 67-field SQL-style WHERE DSL reference across Tiers 0..3B (canonical field names, numeric scales, operators, and @h_xxxx / @preset: / @motif composition). Read 'pvault://schema/where-dsl/<tier>' for per-tier details."
            },
            {
                "uri": "pvault://schema/prosite-and-3di",
                "name": "PROSITE Pattern Syntax & State3Di-v2 Structural Alphabet",
                "mimeType": "application/json",
                "description": "Authoritative PROSITE/ELM pattern syntax ([ABC], {DEF}, x(n,m), <, >) and pvault State3Di-v2 (Foldseek-inspired 18D VQ-VAE, non-interoperable with Foldseek 3Di; ACDEFGHIKLMNPQRSTVWY; X unknown)."
            },
            {
                "uri": "pvault://schema/sort-and-projections",
                "name": "Sort Orders (ORDER BY), SELECT Projections & Bulk Exports (output_path)",
                "mimeType": "application/json",
                "description": "Valid ORDER BY sort keys for pvault_query (sequence & GROUP BY cluster) and pvault_search_homologs, SELECT column projection, PRECISION QUANTIZED|EXACT, and .tsv/.jsonl/.fasta output_path exports."
            },
            {
                "uri": "pvault://guides/workflows",
                "name": "Multi-Tool Agent Playbooks & Handle Chaining",
                "mimeType": "application/json",
                "description": "Canonical multi-step recipes chaining pvault_search_homologs -> @h_xxxx -> pvault_query -> pvault_inspect_cluster / pvault_evaluate_construct / pvault_materialize_msa."
            },
            {
                "uri": "pvault://guides/scientific-accuracy",
                "name": "Scientific Accuracy, Scope & Trade-Offs (Required Reading)",
                "mimeType": "application/json",
                "description": "Exactness tiers, headline oracle benchmarks, base-rate/blind-spot rules (coiled_coils, longest_idr, tm_helices, signal peptides, 3D vs apo cofactors, SAP-8A, DOMAK, dE/indels), and SKIPPED/Info semantics."
            }
        ]
    })
}

/// Returns the static MCP `resources/templates/list` RFC 6570 URI template discovery payload (`< 4,096 B`, `INV-MCP-CATALOG-RESOURCES`).
#[must_use]
pub fn list_resource_templates_payload() -> Value {
    json!({
        "resourceTemplates": [
            {
                "uriTemplate": "pvault://catalog/presets/{category_or_id}",
                "name": "Playbook Presets by Category, Preset ID, or Keyword",
                "mimeType": "application/json",
                "description": "Fetch full WHERE expressions for a category (construct_engineering, catalytic_motifs, cofactor_and_metal_3d, structural_hinge_and_3d, domain_architecture, taxonomic_comparative) or single preset ID."
            },
            {
                "uriTemplate": "pvault://catalog/motifs/curated/{category}",
                "name": "Curated Named Motifs by Category",
                "mimeType": "application/json",
                "description": "Fetch curated @<motif> patterns for a category (catalytic, cofactor_metal, construct_liability, protease_cleavage, trafficking, degron_slim, structural_3di)."
            },
            {
                "uriTemplate": "pvault://catalog/motifs/prosite/{page}",
                "name": "ExPASy PROSITE Motifs Page (1..=53)",
                "mimeType": "application/json",
                "description": "Fetch page {page} (1..=53, 25 entries/page) of the 1,304 official ExPASy prosite.dat TYPE=PATTERN catalog."
            },
            {
                "uriTemplate": "pvault://catalog/motifs/lookup/{query}",
                "name": "Search or Resolve Named Motif / PROSITE Handle",
                "mimeType": "application/json",
                "description": "Search all 1,394 curated + ExPASy PROSITE motifs by @handle, PSxxxxx accession, or substring keyword."
            },
            {
                "uriTemplate": "pvault://schema/where-dsl/{tier}",
                "name": "WHERE DSL Fields & Examples by Execution Tier",
                "mimeType": "application/json",
                "description": "Inspect field definitions, units/ranges, and predicates for a tier (tier0..tier3b)."
            },
            {
                "uriTemplate": "pvault://audit/{handle}/chain/{chain_id}",
                "name": "Audit Chain Sub-Report",
                "mimeType": "application/json",
                "description": "Read full resolved chain, conflicts, observations, and skipped checks for 1-based {chain_id} in cached audit {handle} (@a_xxxx)."
            },
            {
                "uriTemplate": "pvault://audit/{handle}/leaderboard",
                "name": "Audit Batch/Mutations Leaderboard",
                "mimeType": "application/json",
                "description": "Read paginated full batch_leaderboard rows (?offset, ?limit; default 32, max 64) from cached audit {handle}."
            },
            {
                "uriTemplate": "pvault://audit/{handle}/dms",
                "name": "Audit Windowed DMS Report",
                "mimeType": "application/json",
                "description": "Read full evaluated dms_window spectrum (all stabilizing, neutral & deleterious single mutants ranked descending; optional ?offset, ?limit) from cached audit {handle}."
            },
            {
                "uriTemplate": "pvault://audit/{handle}/findings",
                "name": "Audit Findings & Skipped Checks",
                "mimeType": "application/json",
                "description": "Read paginated conflicts, observations & skipped checks (?kind=conflict|observation|skipped, ?chain_id, ?offset, ?limit; alias /diagnostics) from {handle}."
            },
            {
                "uriTemplate": "pvault://audit/{handle}/dna",
                "name": "Audit DNA Sequences, Edits & Exports",
                "mimeType": "application/json",
                "description": "Read byte-paginated DNA, edits, or .fna/.gb/.csv exports (?chain_id, ?format, ?section, ?offset, ?limit) from {handle}."
            },
            {
                "uriTemplate": "pvault://audit/{handle}/raw",
                "name": "Audit Raw JSON Slice",
                "mimeType": "application/json",
                "description": "Read UTF-8 byte-paginated raw JSON (?offset, ?limit) from cached audit {handle}."
            },
            {
                "uriTemplate": "pvault://artifact/{id}",
                "name": "Paged Text Artifact (.a3m / Newick / Conservation TSV)",
                "mimeType": "application/json",
                "description": "Read UTF-8 byte-paginated text (?offset=0&limit=12000) from materialize_msa, inspect_cluster conservation/subclade, or measure_3d contacts."
            }
        ]
    })
}

/// Returns `true` iff `uri` addresses a session-scoped Construct Audit drill-down resource
/// (`pvault://audit/{handle}/*`).
#[inline]
#[must_use]
pub fn is_audit_resource_uri(raw_uri: &str) -> bool {
    raw_uri.trim().starts_with("pvault://audit/")
}

/// Returns `true` iff `uri` addresses a session-scoped paged pure-MCP text artifact resource
/// (`pvault://artifact/{id}`).
#[inline]
#[must_use]
pub fn is_artifact_resource_uri(raw_uri: &str) -> bool {
    raw_uri.trim().starts_with("pvault://artifact/")
}

/// Returns `true` iff `uri` addresses ANY session-scoped resource (`pvault://audit/*` or
/// `pvault://artifact/*`) requiring read-only lookup of an existing tenant session.
#[inline]
#[must_use]
pub fn is_session_resource_uri(raw_uri: &str) -> bool {
    is_audit_resource_uri(raw_uri) || is_artifact_resource_uri(raw_uri)
}

const AUDIT_RESOURCE_ENVELOPE_RESERVE_BYTES: usize = 512;
const DEFAULT_AUDIT_RAW_SLICE_LIMIT: usize = 12_288;
const DEFAULT_ARTIFACT_SLICE_LIMIT: usize = 12_000;
const DEFAULT_AUDIT_FINDINGS_PAGE_LIMIT: usize = 20;
const DEFAULT_AUDIT_PAGE_LIMIT: usize = 50;

fn parse_query_usize(query: &str, key: &str) -> anyhow::Result<Option<usize>> {
    for kv in query.split('&') {
        if let Some((k, v)) = kv.split_once('=')
            && k.trim() == key
        {
            let parsed = v
                .trim()
                .parse::<usize>()
                .map_err(|_| anyhow::anyhow!("Invalid integer query parameter '{key}={v}'"))?;
            return Ok(Some(parsed));
        }
    }
    Ok(None)
}

fn parse_query_u32(query: &str, key: &str) -> anyhow::Result<Option<u32>> {
    for kv in query.split('&') {
        if let Some((k, v)) = kv.split_once('=')
            && k.trim() == key
        {
            let parsed = v
                .trim()
                .parse::<u32>()
                .map_err(|_| anyhow::anyhow!("Invalid integer query parameter '{key}={v}'"))?;
            return Ok(Some(parsed));
        }
    }
    Ok(None)
}

fn parse_query_str<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    query.split('&').find_map(|kv| {
        let (k, v) = kv.split_once('=')?;
        (k.trim() == key)
            .then_some(v.trim())
            .filter(|s| !s.is_empty())
    })
}

fn wrap_audit_resource_contents(uri: &str, payload_json: &Value) -> anyhow::Result<Value> {
    let text = serde_json::to_string(payload_json)?;
    Ok(json!({
        "contents": [
            {
                "uri": uri,
                "mimeType": "application/json",
                "text": text
            }
        ]
    }))
}

fn fits_audit_resource_budget(uri: &str, payload_json: &Value) -> anyhow::Result<bool> {
    let wrapped = wrap_audit_resource_contents(uri, payload_json)?;
    let encoded_len = serde_json::to_string(&wrapped)?.len();
    Ok(
        encoded_len.saturating_add(AUDIT_RESOURCE_ENVELOPE_RESERVE_BYTES)
            <= MAX_MCP_AUDIT_RESOURCE_BYTES,
    )
}

fn fits_dna_resource_budget(uri: &str, payload_json: &Value) -> anyhow::Result<bool> {
    let wrapped = wrap_audit_resource_contents(uri, payload_json)?;
    let encoded_len = serde_json::to_string(&wrapped)?.len();
    Ok(
        encoded_len.saturating_add(AUDIT_RESOURCE_ENVELOPE_RESERVE_BYTES)
            < crate::MAX_MCP_RESPONSE_BYTES,
    )
}

fn read_audit_raw_slice(
    stored: &StoredAuditReport,
    uri: &str,
    query: &str,
) -> anyhow::Result<Value> {
    let raw = stored.raw_json.as_ref();
    let total_bytes = raw.len();
    let mut offset = parse_query_usize(query, "offset")?.unwrap_or(0);
    if offset > total_bytes {
        offset = total_bytes;
    }
    while offset > 0 && !raw.is_char_boundary(offset) {
        offset -= 1;
    }
    let requested_limit = parse_query_usize(query, "limit")?
        .unwrap_or(DEFAULT_AUDIT_RAW_SLICE_LIMIT)
        .clamp(1, DEFAULT_AUDIT_RAW_SLICE_LIMIT);
    let min_end = if offset < total_bytes {
        let mut e = offset + 1;
        while e < total_bytes && !raw.is_char_boundary(e) {
            e += 1;
        }
        e
    } else {
        offset
    };
    let mut end = offset.saturating_add(requested_limit).min(total_bytes);
    while end > min_end && !raw.is_char_boundary(end) {
        end -= 1;
    }
    end = end.max(min_end);

    loop {
        let chunk = &raw[offset..end];
        let has_more = end < total_bytes;
        let mut payload = json!({
            "handle": stored.handle_id.to_string(),
            "offset": offset,
            "returned_bytes": chunk.len(),
            "has_more": has_more,
            "total_bytes": total_bytes,
            "chunk": chunk,
        });
        if has_more {
            payload["next_offset"] = json!(end);
        }
        if fits_audit_resource_budget(uri, &payload)? || end <= min_end {
            return wrap_audit_resource_contents(uri, &payload);
        }
        let half = (end - offset) / 2;
        end = (offset + half).max(min_end);
        while end > min_end && !raw.is_char_boundary(end) {
            end -= 1;
        }
    }
}

fn resolve_chain_json_with_rep(chains: &[Value], target_chain_id: u32) -> Option<Value> {
    let chain = chains
        .iter()
        .find(|c| c.get("chain_id").and_then(Value::as_u64) == Some(u64::from(target_chain_id)))?;
    let Some(rep_id) = chain.get("identical_to_chain_id").and_then(Value::as_u64) else {
        return Some(chain.clone());
    };
    let Some(rep) = chains
        .iter()
        .find(|c| c.get("chain_id").and_then(Value::as_u64) == Some(rep_id))
    else {
        return Some(chain.clone());
    };
    let mut merged = rep.as_object().cloned().unwrap_or_default();
    if let Some(copy_obj) = chain.as_object() {
        for (k, v) in copy_obj {
            merged.insert(k.clone(), v.clone());
        }
    }
    Some(Value::Object(merged))
}

fn finding_affects_chain_json(finding: &Value, chain_id: u32) -> bool {
    let target = u64::from(chain_id);
    if finding.get("chain_id").and_then(Value::as_u64) == Some(target) {
        return true;
    }
    finding
        .get("chain_ids")
        .and_then(Value::as_array)
        .is_some_and(|arr| arr.iter().any(|v| v.as_u64() == Some(target)))
}

fn skipped_affects_chain_json(skipped: &Value, chain_id: u32) -> bool {
    let target = u64::from(chain_id);
    if let Some(cid) = skipped.get("chain_id").and_then(Value::as_u64) {
        return cid == target;
    }
    if let Some(arr) = skipped.get("chain_ids").and_then(Value::as_array)
        && !arr.is_empty()
    {
        return arr.iter().any(|v| v.as_u64() == Some(target));
    }
    true
}

fn read_audit_chain_view(
    stored: &StoredAuditReport,
    uri: &str,
    chain_id_str: &str,
) -> anyhow::Result<Value> {
    let chain_id: u32 = chain_id_str.trim().parse().map_err(|_| {
        anyhow::anyhow!("Invalid chain_id '{chain_id_str}' (expected 1-based positive integer)")
    })?;
    anyhow::ensure!(chain_id >= 1, "chain_id must be >= 1 (got 0)");
    let doc: Value = serde_json::from_str(&stored.raw_json)?;
    let chains = doc
        .get("chains")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let Some(resolved_chain) = resolve_chain_json_with_rep(chains, chain_id) else {
        anyhow::bail!(
            "chain_id {chain_id} out of range for audit handle @{} ({} chain(s))",
            stored.handle_id,
            chains.len()
        );
    };
    let rep_id = resolved_chain
        .get("identical_to_chain_id")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(chain_id);
    let conflicts: Vec<Value> = doc
        .get("conflicts")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|c| {
            finding_affects_chain_json(c, chain_id) || finding_affects_chain_json(c, rep_id)
        })
        .cloned()
        .collect();
    let observations: Vec<Value> = doc
        .get("observations")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|o| {
            finding_affects_chain_json(o, chain_id) || finding_affects_chain_json(o, rep_id)
        })
        .cloned()
        .collect();
    let skipped: Vec<Value> = doc
        .get("skipped")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|s| {
            skipped_affects_chain_json(s, chain_id) || skipped_affects_chain_json(s, rep_id)
        })
        .cloned()
        .collect();

    let payload = json!({
        "handle": stored.handle_id.to_string(),
        "chain": resolved_chain,
        "conflicts": conflicts,
        "observations": observations,
        "skipped": skipped,
    });
    if fits_audit_resource_budget(uri, &payload)? {
        return wrap_audit_resource_contents(uri, &payload);
    }
    let compact_pointer = json!({
        "handle": stored.handle_id.to_string(),
        "chain_id": chain_id,
        "truncated_reason": "Single full-detail chain exceeded 16 KiB; use paginated sub-views.",
        "header": resolved_chain.get("header").cloned().unwrap_or(Value::Null),
        "evidence_coverage": resolved_chain.get("evidence_coverage").cloned().unwrap_or(Value::Null),
        "detected_conflicts": conflicts.len(),
        "observation_count": observations.len(),
        "skipped_count": skipped.len(),
        "drilldown_uris": [
            format!("pvault://audit/@{}/findings?chain_id={chain_id}", stored.handle_id),
            format!("pvault://audit/@{}/raw?offset=0&limit=12288", stored.handle_id),
        ]
    });
    wrap_audit_resource_contents(uri, &compact_pointer)
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AuditFindingBucket {
    Conflict = 1,
    Observation = 2,
    Skipped = 3,
}

impl AuditFindingBucket {
    fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "conflict" | "conflicts" => Some(Self::Conflict),
            "observation" | "observations" => Some(Self::Observation),
            "skipped" => Some(Self::Skipped),
            _ => None,
        }
    }
}

fn collect_filtered_audit_findings(
    doc: &Value,
    filter_kind: Option<AuditFindingBucket>,
    filter_chain: Option<u32>,
) -> Vec<(AuditFindingBucket, Value)> {
    let mut out = Vec::new();
    if matches!(filter_kind, None | Some(AuditFindingBucket::Conflict)) {
        for item in doc
            .get("conflicts")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if filter_chain.is_none_or(|cid| finding_affects_chain_json(item, cid)) {
                out.push((AuditFindingBucket::Conflict, item.clone()));
            }
        }
    }
    if matches!(filter_kind, None | Some(AuditFindingBucket::Observation)) {
        for item in doc
            .get("observations")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if filter_chain.is_none_or(|cid| finding_affects_chain_json(item, cid)) {
                out.push((AuditFindingBucket::Observation, item.clone()));
            }
        }
    }
    if matches!(filter_kind, None | Some(AuditFindingBucket::Skipped)) {
        for item in doc
            .get("skipped")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if filter_chain.is_none_or(|cid| skipped_affects_chain_json(item, cid)) {
                out.push((AuditFindingBucket::Skipped, item.clone()));
            }
        }
    }
    out
}

/// Resolves `pvault://audit/{handle}/findings` (and `/diagnostics` alias) implementing
/// `INV-W5B-MCP-FINDINGS-PAGINATION-9`: flattens `conflicts -> observations -> skipped`, applies
/// optional `?kind=` and `?chain_id=` filters, slices once with binary-halving `limit` under
/// `<= 16,383 B` (`INV-5.1`), and re-partitions into omitted-when-empty buckets.
fn read_audit_findings_view(
    stored: &StoredAuditReport,
    uri: &str,
    query: &str,
) -> anyhow::Result<Value> {
    let filter_kind = match parse_query_str(query, "kind") {
        Some(raw) => Some(AuditFindingBucket::parse(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid kind filter '{raw}' (expected 'conflict', 'observation', or 'skipped')"
            )
        })?),
        None => None,
    };
    let filter_chain = parse_query_u32(query, "chain_id")?;
    let offset = parse_query_usize(query, "offset")?.unwrap_or(0);
    let mut limit = parse_query_usize(query, "limit")?
        .unwrap_or(DEFAULT_AUDIT_FINDINGS_PAGE_LIMIT)
        .clamp(1, 200);
    let doc: Value = serde_json::from_str(&stored.raw_json)?;
    let filtered = collect_filtered_audit_findings(&doc, filter_kind, filter_chain);
    let total_count = filtered.len();
    let start = offset.min(total_count);

    loop {
        let end = start.saturating_add(limit).min(total_count);
        let slice = &filtered[start..end];
        let has_more = end < total_count;
        let mut conflicts = Vec::new();
        let mut observations = Vec::new();
        let mut skipped = Vec::new();
        for (bucket, item) in slice {
            match bucket {
                AuditFindingBucket::Conflict => conflicts.push(item.clone()),
                AuditFindingBucket::Observation => observations.push(item.clone()),
                AuditFindingBucket::Skipped => skipped.push(item.clone()),
            }
        }
        let mut payload = json!({
            "handle": stored.handle_id.to_string(),
            "total_count": total_count,
            "offset": start,
            "returned_count": slice.len(),
            "has_more": has_more,
        });
        if has_more {
            payload["next_offset"] = json!(end);
        }
        if !conflicts.is_empty() {
            payload["conflicts"] = Value::Array(conflicts);
        }
        if !observations.is_empty() {
            payload["observations"] = Value::Array(observations);
        }
        if !skipped.is_empty() {
            payload["skipped"] = Value::Array(skipped);
        }
        if fits_audit_resource_budget(uri, &payload)? || limit <= 1 {
            return wrap_audit_resource_contents(uri, &payload);
        }
        limit = (limit / 2).max(1);
    }
}

fn slice_utf8_chunk_under_budget<F>(
    raw: &str,
    offset_req: usize,
    limit_req: usize,
    uri: &str,
    build_payload: F,
) -> anyhow::Result<Value>
where
    F: Fn(&str, usize, usize, bool, Option<usize>) -> Value,
{
    let total_bytes = raw.len();
    let mut offset = offset_req.min(total_bytes);
    while offset > 0 && !raw.is_char_boundary(offset) {
        offset -= 1;
    }
    let requested_limit = limit_req.clamp(1, DEFAULT_AUDIT_RAW_SLICE_LIMIT);
    let min_end = if offset < total_bytes {
        let mut e = offset + 1;
        while e < total_bytes && !raw.is_char_boundary(e) {
            e += 1;
        }
        e
    } else {
        offset
    };
    let mut end = offset.saturating_add(requested_limit).min(total_bytes);
    while end > min_end && !raw.is_char_boundary(end) {
        end -= 1;
    }
    end = end.max(min_end);

    loop {
        let chunk = &raw[offset..end];
        let has_more = end < total_bytes;
        let payload = build_payload(
            chunk,
            offset,
            total_bytes,
            has_more,
            has_more.then_some(end),
        );
        if fits_dna_resource_budget(uri, &payload)? || end <= min_end {
            return wrap_audit_resource_contents(uri, &payload);
        }
        let half = (end - offset) / 2;
        end = (offset + half).max(min_end);
        while end > min_end && !raw.is_char_boundary(end) {
            end -= 1;
        }
    }
}

fn render_stored_dna_export_text(
    dna_sec: &pvault_audit::ConstructDnaReportDto,
    filter_chain: Option<u32>,
    format: &str,
) -> anyhow::Result<String> {
    use pvault_core::dna::{
        DnaExportRecord, format_dna_fasta, format_dna_genbank, format_dna_order_csv,
        translate_frame1,
    };

    let mut prots = Vec::new();
    let mut selected = Vec::new();
    for ch in &dna_sec.chains {
        if filter_chain.is_some_and(|want| want != ch.chain_id) {
            continue;
        }
        let Some(ref opt) = ch.optimization else {
            continue;
        };
        let Some(dna_str) = opt.optimized_dna.as_deref() else {
            continue;
        };
        let prot = translate_frame1(dna_str.as_bytes(), opt.transl_table)
            .map_or_else(String::new, |tr| {
                tr.residues.iter().map(|r| r.to_char()).collect::<String>()
            });
        prots.push(prot);
        selected.push((ch, opt, dna_str));
    }
    anyhow::ensure!(
        !selected.is_empty(),
        "No codon-optimized DNA available for the requested chain_id"
    );
    let records: Vec<DnaExportRecord<'_>> = selected
        .iter()
        .enumerate()
        .map(|(i, &(ch, opt, dna_str))| DnaExportRecord {
            name: ch.header.as_str(),
            dna: dna_str,
            protein_translation: prots[i].as_str(),
            host: opt.host,
            transl_table: opt.transl_table,
            cai: opt.after_qc.cai,
            gc_pct: opt.after_qc.gc_pct,
            synthesis_ready: opt.after_qc.synthesis_ready,
            features: &[],
        })
        .collect();
    Ok(match format {
        "fna" | "fasta" => format_dna_fasta(&records),
        "gb" | "genbank" => {
            let mut combined = String::new();
            for rec in &records {
                combined.push_str(&format_dna_genbank(rec));
            }
            combined
        }
        "csv" => format_dna_order_csv(&records),
        other => anyhow::bail!(
            "Unsupported DNA export format '{other}'; expected 'json', 'fna', 'gb', or 'csv'"
        ),
    })
}

fn read_audit_dna_edits_page(
    stored: &StoredAuditReport,
    uri: &str,
    dna_sec: &pvault_audit::ConstructDnaReportDto,
    filter_chain: Option<u32>,
    query: &str,
) -> anyhow::Result<Value> {
    let offset = parse_query_usize(query, "offset")?.unwrap_or(0);
    let mut limit = parse_query_usize(query, "limit")?
        .unwrap_or(DEFAULT_AUDIT_PAGE_LIMIT)
        .clamp(1, 200);
    let mut all_edits = Vec::new();
    for ch in &dna_sec.chains {
        if filter_chain.is_some_and(|want| want != ch.chain_id) {
            continue;
        }
        if let Some(ref opt) = ch.optimization {
            for e in &opt.edits {
                all_edits.push(json!({
                    "chain_id": ch.chain_id,
                    "edit": e,
                }));
            }
        }
    }
    let total_count = all_edits.len();
    let start = offset.min(total_count);
    loop {
        let end = start.saturating_add(limit).min(total_count);
        let slice = &all_edits[start..end];
        let has_more = end < total_count;
        let mut payload = json!({
            "handle": stored.handle_id.to_string(),
            "section": "edits",
            "total_count": total_count,
            "offset": start,
            "returned_count": slice.len(),
            "has_more": has_more,
            "edits": slice,
        });
        if has_more {
            payload["next_offset"] = json!(end);
        }
        if fits_dna_resource_budget(uri, &payload)? || limit <= 1 {
            return wrap_audit_resource_contents(uri, &payload);
        }
        limit = (limit / 2).max(1);
    }
}

fn read_audit_dna_seq_chunk(
    stored: &StoredAuditReport,
    uri: &str,
    dna_sec: &pvault_audit::ConstructDnaReportDto,
    filter_chain: Option<u32>,
    offset: usize,
    limit: usize,
) -> anyhow::Result<Value> {
    let target = dna_sec
        .chains
        .iter()
        .find(|c| filter_chain.is_none_or(|want| want == c.chain_id))
        .ok_or_else(|| anyhow::anyhow!("Requested chain_id not found in DNA section"))?;
    let raw_seq = target
        .optimization
        .as_ref()
        .and_then(|o| o.optimized_dna.as_deref())
        .or_else(|| {
            target
                .translation
                .as_ref()
                .and_then(|t| t.original_cds_dna.as_deref())
        })
        .unwrap_or("");
    slice_utf8_chunk_under_budget(
        raw_seq,
        offset,
        limit,
        uri,
        |chunk, off, total, has_more, next_off| {
            let mut p = json!({
                "handle": stored.handle_id.to_string(),
                "chain_id": target.chain_id,
                "header": target.header,
                "section": "seq",
                "offset": off,
                "returned_bytes": chunk.len(),
                "total_bytes": total,
                "has_more": has_more,
                "chunk": chunk,
            });
            if let Some(nxt) = next_off {
                p["next_offset"] = json!(nxt);
            }
            p
        },
    )
}

fn read_audit_dna_summary(
    stored: &StoredAuditReport,
    uri: &str,
    mut filtered: pvault_audit::ConstructDnaReportDto,
    filter_chain: Option<u32>,
) -> anyhow::Result<Value> {
    if let Some(want) = filter_chain {
        filtered.chains.retain(|c| c.chain_id == want);
    }
    let mut full_payload = json!({
        "handle": stored.handle_id.to_string(),
        "section": "dna",
        "dna": filtered,
    });
    crate::compaction::normalize_mcp_json_floats(&mut full_payload);
    if fits_dna_resource_budget(uri, &full_payload)? {
        return wrap_audit_resource_contents(uri, &full_payload);
    }
    for ch in &mut filtered.chains {
        if let Some(ref mut tr) = ch.translation {
            tr.original_cds_dna = None;
        }
        if let Some(ref mut opt) = ch.optimization {
            opt.optimized_dna = None;
            opt.edits.clear();
            opt.dna_spilled = true;
        }
    }
    let cid = filter_chain
        .or_else(|| filtered.chains.first().map(|c| c.chain_id))
        .unwrap_or(1);
    let drilldown_uris = json!([
        format!(
            "pvault://audit/@{}/dna?chain_id={cid}&section=seq&offset=0",
            stored.handle_id
        ),
        format!(
            "pvault://audit/@{}/dna?chain_id={cid}&section=edits&offset=0",
            stored.handle_id
        ),
        format!(
            "pvault://audit/@{}/dna?chain_id={cid}&format=gb&offset=0",
            stored.handle_id
        ),
        format!(
            "pvault://audit/@{}/dna?chain_id={cid}&format=csv&offset=0",
            stored.handle_id
        ),
    ]);
    let mut omitted_chains_count = 0usize;
    let mut primers_stripped = false;
    loop {
        let mut compact = json!({
            "handle": stored.handle_id.to_string(),
            "section": "dna",
            "dna": filtered,
            "drilldown_uris": drilldown_uris,
        });
        if omitted_chains_count > 0 {
            compact["omitted_chains_count"] = json!(omitted_chains_count);
        }
        crate::compaction::normalize_mcp_json_floats(&mut compact);
        if fits_dna_resource_budget(uri, &compact)? {
            return wrap_audit_resource_contents(uri, &compact);
        }
        if !primers_stripped {
            for ch in &mut filtered.chains {
                if let Some(ref mut opt) = ch.optimization {
                    opt.forward_primer = None;
                    opt.reverse_primer = None;
                }
            }
            primers_stripped = true;
            continue;
        }
        if filtered.chains.pop().is_some() {
            omitted_chains_count += 1;
            continue;
        }
        return wrap_audit_resource_contents(uri, &compact);
    }
}

fn read_audit_dna_view(
    stored: &StoredAuditReport,
    uri: &str,
    query: &str,
) -> anyhow::Result<Value> {
    let filter_chain = parse_query_u32(query, "chain_id")?;
    let format =
        parse_query_str(query, "format").map_or_else(|| "json".to_owned(), str::to_ascii_lowercase);
    let section =
        parse_query_str(query, "section").map_or_else(|| "dna".to_owned(), str::to_ascii_lowercase);
    let offset = parse_query_usize(query, "offset")?.unwrap_or(0);
    let limit = parse_query_usize(query, "limit")?.unwrap_or(DEFAULT_AUDIT_RAW_SLICE_LIMIT);

    let doc: Value = serde_json::from_str(&stored.raw_json)?;
    let Some(dna_val) = doc.get("dna") else {
        anyhow::bail!(
            "Audit handle @{} has no DNA section (re-run with emit_dna=true or translate_dna=true)",
            stored.handle_id
        );
    };
    let dna_sec: pvault_audit::ConstructDnaReportDto = serde_json::from_value(dna_val.clone())?;

    if format != "json" {
        let exported = render_stored_dna_export_text(&dna_sec, filter_chain, &format)?;
        return slice_utf8_chunk_under_budget(
            &exported,
            offset,
            limit,
            uri,
            |chunk, off, total, has_more, next_off| {
                let mut p = json!({
                    "handle": stored.handle_id.to_string(),
                    "chain_id": filter_chain,
                    "format": format,
                    "offset": off,
                    "returned_bytes": chunk.len(),
                    "total_bytes": total,
                    "has_more": has_more,
                    "chunk": chunk,
                });
                if let Some(nxt) = next_off {
                    p["next_offset"] = json!(nxt);
                }
                p
            },
        );
    }

    match section.as_str() {
        "edits" => read_audit_dna_edits_page(stored, uri, &dna_sec, filter_chain, query),
        "seq" => read_audit_dna_seq_chunk(stored, uri, &dna_sec, filter_chain, offset, limit),
        "dna" | "summary" => read_audit_dna_summary(stored, uri, dna_sec, filter_chain),
        other => {
            anyhow::bail!(
                "Invalid DNA section '{other}'; expected 'dna', 'summary', 'seq', or 'edits'"
            )
        }
    }
}

/// Resolves a session-scoped Construct Audit leaderboard drill-down URI
/// (`pvault://audit/{handle}/leaderboard`) against `store`, strictly enforcing
/// `<= MAX_MCP_AUDIT_RESOURCE_BYTES` (`16,383 B`, `INV-5.1`).
fn read_audit_leaderboard_view(
    stored: &StoredAuditReport,
    uri: &str,
    query: &str,
) -> anyhow::Result<Value> {
    let offset = parse_query_usize(query, "offset")?.unwrap_or(0);
    let mut limit = parse_query_usize(query, "limit")?
        .unwrap_or(32)
        .clamp(1, 64);
    let doc: Value = serde_json::from_str(&stored.raw_json)?;
    let rows = doc
        .get("batch_leaderboard")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let total_count = rows.len();
    let start = offset.min(total_count);
    loop {
        let end = start.saturating_add(limit).min(total_count);
        let slice = &rows[start..end];
        let has_more = end < total_count;
        let mut payload = json!({
            "handle": stored.handle_id.to_string(),
            "total_count": total_count,
            "offset": start,
            "returned_count": slice.len(),
            "has_more": has_more,
            "batch_leaderboard": slice,
        });
        if let Some(meta) = doc.get("batch_leaderboard_meta") {
            payload["batch_leaderboard_meta"] = meta.clone();
        }
        if has_more {
            payload["next_offset"] = json!(end);
        }
        if fits_audit_resource_budget(uri, &payload)? || limit <= 1 {
            return wrap_audit_resource_contents(uri, &payload);
        }
        limit = (limit / 2).max(1);
    }
}

/// Resolves a session-scoped Construct Audit windowed-DMS drill-down URI
/// (`pvault://audit/{handle}/dms`) against `store`, supporting optional `?offset=<N>&limit=<K>`
/// paging across the full evaluated single-mutant spectrum (stabilizing, neutral & deleterious,
/// ranked descending; `A11`) while strictly enforcing `<= MAX_MCP_AUDIT_RESOURCE_BYTES`
/// (`16,383 B`, `INV-5.1`).
fn read_audit_dms_view(
    stored: &StoredAuditReport,
    uri: &str,
    query: &str,
) -> anyhow::Result<Value> {
    let offset = parse_query_usize(query, "offset")?.unwrap_or(0);
    let mut limit = parse_query_usize(query, "limit")?
        .unwrap_or(64)
        .clamp(1, 256);
    let doc: Value = serde_json::from_str(&stored.raw_json)?;
    let Some(dms_obj) = doc.get("dms_window").and_then(Value::as_object) else {
        let payload = json!({
            "handle": stored.handle_id.to_string(),
            "offset": offset,
            "total_single_count": 0,
            "beneficial_single_count": 0,
            "returned_single_count": 0,
            "has_more": false,
            "dms_window": Value::Null,
        });
        return wrap_audit_resource_contents(uri, &payload);
    };
    let cached_full_spectrum = stored
        .dms_all_single_mutants
        .as_deref()
        .filter(|s| !s.is_empty());
    let json_singles = dms_obj
        .get("top_single_mutants")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let total_single_count = cached_full_spectrum.map_or(
        json_singles.len(),
        <[pvault_core::epistasis::DmsSingleMutantEntry]>::len,
    );
    let beneficial_single_count: usize = dms_obj
        .get("beneficial_single_count")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or_else(|| {
            if let Some(full) = cached_full_spectrum {
                full.iter().filter(|m| m.composite_score > 0.0).count()
            } else {
                json_singles
                    .iter()
                    .filter(|v| {
                        v.get("composite_score")
                            .and_then(Value::as_f64)
                            .is_some_and(|s| s > 0.0)
                    })
                    .count()
            }
        });
    let start_single = offset.min(total_single_count);

    loop {
        let end_single = start_single.saturating_add(limit).min(total_single_count);
        let returned_single_count = end_single.saturating_sub(start_single);
        let has_more = end_single < total_single_count;

        let page_value = if let Some(full) = cached_full_spectrum {
            serde_json::to_value(&full[start_single..end_single])?
        } else {
            json!(&json_singles[start_single..end_single])
        };

        let mut dms_page = dms_obj.clone();
        dms_page.insert("top_single_mutants".to_owned(), page_value);
        dms_page
            .entry("beneficial_single_count".to_owned())
            .or_insert_with(|| json!(beneficial_single_count));

        let mut payload = json!({
            "handle": stored.handle_id.to_string(),
            "offset": offset,
            "total_single_count": total_single_count,
            "beneficial_single_count": beneficial_single_count,
            "returned_single_count": returned_single_count,
            "has_more": has_more,
            "dms_window": Value::Object(dms_page),
        });
        if has_more {
            payload["next_offset"] = json!(offset.saturating_add(limit));
        }
        crate::compaction::normalize_mcp_json_floats(&mut payload);
        if fits_audit_resource_budget(uri, &payload)? || limit <= 1 {
            return wrap_audit_resource_contents(uri, &payload);
        }
        limit = (limit / 2).max(1);
    }
}

pub fn read_audit_resource_payload(
    store: &mut AuditReportStore,
    raw_uri: &str,
) -> anyhow::Result<Value> {
    read_audit_resource_payload_with_policy(store, AuditHandlePolicy::Enabled, raw_uri)
}

pub fn read_audit_resource_payload_with_policy(
    store: &mut AuditReportStore,
    policy: AuditHandlePolicy,
    raw_uri: &str,
) -> anyhow::Result<Value> {
    let uri = raw_uri.trim();
    let Some(rest) = uri.strip_prefix("pvault://audit/") else {
        anyhow::bail!("Invalid audit resource URI '{uri}' (expected prefix 'pvault://audit/')");
    };
    let (path, query) = rest.split_once('?').unwrap_or((rest, ""));
    let Some((raw_handle, sub_path)) = path.split_once('/') else {
        anyhow::bail!(
            "Incomplete audit resource URI '{uri}' (expected 'pvault://audit/@a_xxxx/<chain|leaderboard|dms|findings|dna|raw>')"
        );
    };
    let handle_id: AuditReportHandleId = raw_handle.parse().map_err(|_| {
        anyhow::anyhow!(
            "Invalid audit report handle '{raw_handle}' in URI '{uri}' (expected @a_xxxx or @a_<16-hex>)"
        )
    })?;
    let stored = store.get_with_policy(policy, handle_id).cloned().ok_or_else(|| {
        anyhow::anyhow!(
            "Unknown or evicted audit report handle '@{handle_id}'; re-run pvault_evaluate_construct or use report_path/download_url"
        )
    })?;

    let trimmed_sub = sub_path.trim().trim_end_matches('/');
    if let Some(chain_id_str) = trimmed_sub.strip_prefix("chain/") {
        read_audit_chain_view(&stored, uri, chain_id_str)
    } else {
        match trimmed_sub {
            "leaderboard" => read_audit_leaderboard_view(&stored, uri, query),
            "dms" => read_audit_dms_view(&stored, uri, query),
            "findings" | "diagnostics" => read_audit_findings_view(&stored, uri, query),
            "dna" => read_audit_dna_view(&stored, uri, query),
            "raw" => read_audit_raw_slice(&stored, uri, query),
            other => anyhow::bail!(
                "Unknown audit resource sub-path '{other}'. Supported: chain/<chain_id>, leaderboard, dms, findings, diagnostics, dna, raw"
            ),
        }
    }
}

/// Resolves a session-scoped paged pure-MCP text artifact URI
/// (`pvault://artifact/{id}?offset=0&limit=12000`) against `store`, enforcing `policy`,
/// UTF-8 char-boundary slicing, and `<= MAX_MCP_AUDIT_RESOURCE_BYTES` (`16,383 B`).
pub fn read_artifact_resource_payload_with_policy(
    store: &mut TextArtifactStore,
    policy: AuditHandlePolicy,
    raw_uri: &str,
) -> anyhow::Result<Value> {
    let uri = raw_uri.trim();
    let Some(rest) = uri.strip_prefix("pvault://artifact/") else {
        anyhow::bail!(
            "Invalid artifact resource URI '{uri}' (expected prefix 'pvault://artifact/')"
        );
    };
    let (raw_id, query) = rest.split_once('?').unwrap_or((rest, ""));
    let raw_id = raw_id.trim().trim_end_matches('/');
    let bare_id = raw_id.trim_start_matches('@');
    if bare_id.starts_with("a_") {
        anyhow::bail!(
            "Handle '{raw_id}' is a Construct Audit report handle (not a text artifact handle 'r_*'). Read audit sections via 'pvault://audit/@{bare_id}/{{leaderboard,dms,findings,chain/1,raw}}' instead of 'pvault://artifact/'."
        );
    }
    let handle_id: TextArtifactHandleId = raw_id.parse().map_err(|_| {
        anyhow::anyhow!(
            "Invalid artifact handle '{raw_id}' in URI '{uri}' (expected r_0001 or r_<16-hex>)"
        )
    })?;
    let stored = store.get_with_policy(policy, handle_id).cloned().ok_or_else(|| {
        anyhow::anyhow!(
            "Unknown, expired, or unauthorized artifact handle '{handle_id}'; re-run pvault_materialize_msa, pvault_inspect_cluster, or pvault_measure_3d_geometry, or use download_url"
        )
    })?;
    let offset = parse_query_usize(query, "offset")?.unwrap_or(0);
    let limit = parse_query_usize(query, "limit")?
        .unwrap_or(DEFAULT_ARTIFACT_SLICE_LIMIT)
        .clamp(1, DEFAULT_AUDIT_RAW_SLICE_LIMIT);

    slice_utf8_chunk_under_budget(
        stored.text.as_ref(),
        offset,
        limit,
        uri,
        |chunk, off, total, has_more, next_off| {
            let mut payload = json!({
                "artifact_id": stored.handle_id.to_string(),
                "kind": stored.kind,
                "mime_type": stored.mime_type,
                "offset": off,
                "returned_bytes": chunk.len(),
                "total_bytes": total,
                "has_more": has_more,
                "text": chunk,
            });
            if let Some(nxt) = next_off {
                payload["next_offset"] = json!(nxt);
            }
            payload
        },
    )
}

/// Resolves an MCP `resources/read` URI (`pvault://catalog/...`, `pvault://schema/...`, `pvault://guides/...`)
/// into a bounded (`< 4,096 B`) JSON payload (`INV-MCP-CATALOG-RESOURCES`).
pub fn read_resource_payload(raw_uri: &str) -> anyhow::Result<Value> {
    let uri = raw_uri.trim();
    let payload_json = if let Some(rest) = uri.strip_prefix("pvault://catalog/") {
        dispatch_catalog_resource(rest)?
    } else if let Some(rest) = uri.strip_prefix("pvault://schema/") {
        dispatch_schema_resource(rest)?
    } else if let Some(rest) = uri.strip_prefix("pvault://guides/") {
        dispatch_guides_resource(rest)?
    } else {
        anyhow::bail!(
            "Unknown MCP resource URI '{uri}'. Supported prefixes: 'pvault://catalog/presets', 'pvault://catalog/motifs/curated', 'pvault://catalog/motifs/prosite/<page>', 'pvault://catalog/motifs/lookup/<query>', 'pvault://schema/where-dsl', 'pvault://schema/prosite-and-3di', 'pvault://schema/sort-and-projections', 'pvault://guides/workflows', 'pvault://guides/scientific-accuracy'"
        );
    };

    let text = serde_json::to_string(&payload_json)?;
    Ok(json!({
        "contents": [
            {
                "uri": uri,
                "mimeType": "application/json",
                "text": text
            }
        ]
    }))
}

fn dispatch_catalog_resource(rest: &str) -> anyhow::Result<Value> {
    let (path, query_str) = rest.split_once('?').unwrap_or((rest, ""));
    let query_param = query_str
        .split('&')
        .find_map(|kv| {
            kv.strip_prefix("q=")
                .or_else(|| kv.strip_prefix("category="))
        })
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if path == "presets" || path.starts_with("presets/") {
        let sub = path
            .strip_prefix("presets/")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(query_param);
        Ok(read_presets_resource(sub))
    } else if path == "motifs/curated" || path.starts_with("motifs/curated/") {
        let sub = path
            .strip_prefix("motifs/curated/")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(query_param);
        read_curated_motifs_resource(sub)
    } else if let Some(page_str) = path.strip_prefix("motifs/prosite/") {
        read_prosite_page_resource(page_str)
    } else if let Some(lookup_q) = path.strip_prefix("motifs/lookup/") {
        Ok(read_motif_lookup_resource(lookup_q))
    } else {
        anyhow::bail!(
            "Unknown catalog resource path '{path}'. Supported: 'presets', 'motifs/curated', 'motifs/prosite/<page>', 'motifs/lookup/<query>'"
        )
    }
}

fn dispatch_schema_resource(rest: &str) -> anyhow::Result<Value> {
    let (path, _) = rest.split_once('?').unwrap_or((rest, ""));
    let trimmed = path.trim().trim_end_matches('/');
    if trimmed == "where-dsl" {
        Ok(read_where_dsl_overview())
    } else if let Some(tier_str) = trimmed.strip_prefix("where-dsl/") {
        read_where_dsl_tier(tier_str)
    } else if trimmed == "prosite-and-3di" {
        Ok(read_prosite_and_3di_schema())
    } else if trimmed == "sort-and-projections" {
        Ok(read_sort_and_projections_schema())
    } else {
        anyhow::bail!(
            "Unknown schema resource path '{trimmed}'. Supported: 'where-dsl', 'where-dsl/<tier0..tier3b>', 'prosite-and-3di', 'sort-and-projections'"
        )
    }
}

fn dispatch_guides_resource(rest: &str) -> anyhow::Result<Value> {
    let (path, _) = rest.split_once('?').unwrap_or((rest, ""));
    let trimmed = path.trim().trim_end_matches('/');
    match trimmed {
        "workflows" => Ok(read_workflows_guide()),
        "scientific-accuracy" => Ok(read_scientific_accuracy_guide()),
        _ => anyhow::bail!(
            "Unknown guides resource path '{trimmed}'. Supported: 'workflows', 'scientific-accuracy'"
        ),
    }
}

fn read_presets_resource(selector: Option<&str>) -> Value {
    use pvault_query::dsl::{
        QueryPresetCategory, SCIENTIFIC_QUERY_PLAYBOOK, resolve_query_preset, search_query_presets,
    };

    if let Some(sel) = selector {
        if let Some(cat) = QueryPresetCategory::parse(sel) {
            let items: Vec<Value> = search_query_presets(None, Some(cat))
                .into_iter()
                .map(|p| {
                    json!({
                        "handle": p.handle,
                        "title": p.title,
                        "where": p.where_expr,
                        "sort": p.recommended_sort,
                    })
                })
                .collect();
            json!({
                "category": cat.as_str(),
                "label": cat.label(),
                "presets": items,
            })
        } else if let Ok(p) = resolve_query_preset(sel) {
            json!(p.to_dto())
        } else {
            let all_matches = search_query_presets(Some(sel), None);
            let total_matches = all_matches.len();
            let truncated = total_matches > 10;
            let items: Vec<Value> = all_matches
                .into_iter()
                .take(10)
                .map(|p| {
                    json!({
                        "handle": p.handle,
                        "category": p.category.as_str(),
                        "title": p.title,
                        "where": p.where_expr,
                    })
                })
                .collect();
            let mut out = json!({
                "query": sel,
                "total_matches": total_matches,
                "returned_count": items.len(),
                "matches": items,
            });
            if truncated {
                out["truncated"] = json!(true);
            }
            out
        }
    } else {
        let mut by_cat = serde_json::Map::new();
        for cat in QueryPresetCategory::ALL {
            let list: Vec<Value> = SCIENTIFIC_QUERY_PLAYBOOK
                .iter()
                .filter(|p| p.category == cat)
                .map(|p| json!({ "handle": format!("@preset:{}", p.id), "title": p.title }))
                .collect();
            by_cat.insert(cat.as_str().to_owned(), Value::Array(list));
        }
        json!({
            "total_presets": SCIENTIFIC_QUERY_PLAYBOOK.len(),
            "usage": "Use '@preset:<id>' in any WHERE clause (e.g. '@preset:cytosolic_cys_free AND tax_id = 9606') or read 'pvault://catalog/presets/<category_or_id>' for full WHERE expressions.",
            "categories": by_cat,
        })
    }
}

fn read_curated_motifs_resource(cat_str: Option<&str>) -> anyhow::Result<Value> {
    use pvault_query::prosite::{CURATED_MOTIFS, MotifCategory};

    if let Some(raw_cat) = cat_str {
        let Some(cat) = MotifCategory::parse(raw_cat) else {
            anyhow::bail!(
                "Unknown motif category '{raw_cat}'. Valid categories: catalytic, cofactor_metal, construct_liability, protease_cleavage, trafficking, degron_slim, structural_3di"
            );
        };
        let items: Vec<Value> = CURATED_MOTIFS
            .iter()
            .filter(|m| m.category == cat)
            .map(|m| {
                json!({
                    "handle": format!("@{}", m.id),
                    "name": m.name,
                    "pattern": m.pattern,
                    "prosite": m.prosite_accession,
                })
            })
            .collect();
        Ok(json!({
            "category": cat.as_str(),
            "label": cat.label(),
            "count": items.len(),
            "motifs": items,
        }))
    } else {
        let mut by_cat = serde_json::Map::new();
        for cat in MotifCategory::ALL_CURATED {
            let handles: Vec<Value> = CURATED_MOTIFS
                .iter()
                .filter(|m| m.category == cat)
                .map(|m| Value::String(format!("@{}", m.id)))
                .collect();
            by_cat.insert(cat.as_str().to_owned(), Value::Array(handles));
        }
        Ok(json!({
            "total_curated": CURATED_MOTIFS.len(),
            "usage": "Use \"motif = '@<id>'\" (or \"motif_3di = '@3di_<id>'\") in WHERE/search, or read 'pvault://catalog/motifs/curated/<category>' for full patterns.",
            "by_category": by_cat,
        }))
    }
}

fn read_prosite_page_resource(page_str: &str) -> anyhow::Result<Value> {
    use pvault_query::prosite::PROSITE_MOTIFS;

    let page: usize = page_str.trim().parse::<usize>().map_err(|_| {
        anyhow::anyhow!("Invalid PROSITE page number '{page_str}' (expected 1..=53)")
    })?;
    let page_size = 25usize;
    let total = PROSITE_MOTIFS.len();
    let total_pages = total.div_ceil(page_size);
    if page == 0 || page > total_pages {
        anyhow::bail!("PROSITE page {page} out of range (valid: 1..={total_pages})");
    }
    let start = (page - 1) * page_size;
    let end = (start + page_size).min(total);
    let items: Vec<Value> = PROSITE_MOTIFS[start..end]
        .iter()
        .map(|e| {
            json!({
                "ac": format!("@{}", e.accession),
                "id": format!("@{}", e.id),
                "pa": e.pattern,
            })
        })
        .collect();
    Ok(json!({
        "page": page,
        "total_pages": total_pages,
        "total_prosite_motifs": total,
        "motifs": items,
    }))
}

fn read_motif_lookup_resource(lookup_q: &str) -> Value {
    use pvault_query::prosite::{resolve_named_motif, search_motif_catalog};

    let q = lookup_q.trim();
    let exact = resolve_named_motif(q)
        .ok()
        .map(pvault_query::prosite::ResolvedNamedMotif::to_dto);
    let page = search_motif_catalog(Some(q), None, None, 0, 12);
    let matches: Vec<Value> = page
        .motifs
        .into_iter()
        .map(|m| {
            json!({
                "handle": m.handle,
                "id": m.id,
                "alt": m.secondary_id,
                "name": m.name,
                "pattern": m.pattern,
                "category": m.category,
            })
        })
        .collect();
    json!({
        "query": q,
        "total_matches": page.total_matches,
        "exact": exact,
        "matches": matches,
    })
}

fn read_where_dsl_overview() -> Value {
    json!({
        "total_fields": 67,
        "boolean_combinators": ["AND", "OR", "NOT", "!", "( ... )", "clusters_of(<expr>)", "chain(<expr>)", "protein(<expr>)"],
        "operators": {
            "numeric": ["=", "!=", "<", "<=", ">", ">=", "IN a..b", "BETWEEN a AND b"],
            "string_and_set": ["=", "!=", "~= (contains)", "^= (starts_with)", "STARTS_WITH", "ENDS_WITH", "LIKE", "IN ('a', 'b')"]
        },
        "handle_and_catalog_composition": {
            "session_handle": "@h_0001 AND plddt >= 85",
            "playbook_preset": "@preset:cytosolic_cys_free AND tax_id = 9606",
            "named_1d_motif": "motif = '@walker_a' AND motif != '@n_glycosylation'",
            "named_3di_motif": "motif_3di = '@3di_rossmann_bab'",
            "query_statement": "FROM <vault|structures> [UNION <v2>] [WHERE ...] [ORDER BY ...] [LIMIT N] [OFFSET M] [PRECISION QUANTIZED|EXACT] [SELECT ...]"
        },
        "select_columns_by_target": {
            "vaults": "accession, description, tax_id, len, canonical_span, sequence, biophysics, vault, seq_id, cluster_id, cluster_size, is_centroid, family_id, family, pct_id, cov, has_3d, has_intact_n_term, has_intact_c_term, plus 1D biophysics scalars (gravy, pi, charge, mw, cys, tm_helices, has_signal_peptide, coiled_coils, longest_idr, ...). Filter-only WHERE fields (gene, ec, location, arch, species, clade, pe, reviewed, tier, motif) are not SELECT columns (use SELECT description for GN=...).",
            "structures": "chain_id, accession, secondary_accession, description, tax_id, len, canonical_span, sequence, biophysics, conformations, plddt, min_plddt, b_factor, max_b_factor, resolution, helix_pct, sheet_pct, coil_pct, source, license, cofactor, hinge_residues, hinge_rmsd, plus 1D biophysics scalars.",
            "group_by_cluster": "vault, cluster_id, family_id, family, centroid_seq_id, centroid_accession, centroid_description, centroid_len, member_count, matched_member_count, has_3d."
        },
        "taxonomy_resolution": "pfam_a uses coarse UniProt mnemonic taxonomy (e.g. _9GAMM -> 1236) vs full species-level NCBI taxonomy in uniref30_2601.",
        "identity_frame": "WHERE pct_id is strictly centroid-relative (distinct from query_pct_id on search hits & cross-cluster trees).",
        "tiers": {
            "tier0": {
                "uri": "pvault://schema/where-dsl/tier0",
                "cost": "O(1) RoaringBitmap & CSR indexes",
                "fields": ["tax_id", "clade", "species", "family", "family_id", "cluster_id", "seq_id", "accession", "gene", "description", "pe", "reviewed", "has_3d", "chain_count", "tier", "arch", "ec", "location"]
            },
            "tier1": {
                "uri": "pvault://schema/where-dsl/tier1",
                "cost": "O(1) per-cluster metadata arena",
                "fields": ["cluster_size", "centroid_len", "conserved_pct"]
            },
            "tier2": {
                "uri": "pvault://schema/where-dsl/tier2",
                "cost": "Per-member alignment & length",
                "fields": ["len", "pct_id", "cov", "is_centroid"]
            },
            "tier3a": {
                "uri": "pvault://schema/where-dsl/tier3a",
                "cost": "SIMD SoA biophysics, terminal windows & 1D PROSITE",
                "fields": ["pi", "charge", "gravy", "cys", "cys_pct", "aromatic_pct", "pro_pct", "trp_tyr", "seq_entropy", "mw", "aliphatic_index", "pro", "a280_01pct", "fcr", "max_hydro_19", "tm_helices", "has_signal_peptide", "coiled_coils", "longest_idr", "motif", "n_term_gravy(W)", "c_term_gravy(W)", "n_term_charge(W)", "c_term_charge(W)", "has_intact_n_term", "has_intact_c_term"]
            },
            "tier3b": {
                "uri": "pvault://schema/where-dsl/tier3b",
                "cost": "Companion .p3d structure, DSSP, 3Di, hinge & triad",
                "fields": ["plddt", "min_plddt", "b_factor", "max_b_factor", "resolution", "source", "license", "cofactor", "conformations", "helix_pct", "sheet_pct", "coil_pct", "motif_3di", "hinge_residues", "hinge_rmsd", "triad"]
            }
        }
    })
}

/// Shared single-source-of-truth scientific caveat snippets consumed by BOTH
/// `pvault://schema/where-dsl/tier3a` and `pvault://guides/scientific-accuracy` so headline
/// oracle metrics and predictor caveats never drift across MCP resources.
const CAVEAT_SIGNAL_PEPTIDE: &str = "1D Sec/SPI SignalP-HMM (MCC=0.879, 4.4% TM1 FPR, 3.4% mTP FPR; excludes Sec/SPII Lipo & Tat). Query DSL retains ingested Swiss-Prot annotations on sprot2503; Construct Audit runs PVTOPO05 (vault-MSA-aware neural CRF topology & LOC10 localization) uniformly across all vaults.";
const CAVEAT_COILED_COILS: &str = "MARCOIL-64+Paircoil2/Multicoil2 segment count (blind-718 prec=91.1%, rec=35.8%, MCC=0.377, FPR=4.4%). Single coils (tropomyosin/GCN4)=1; =0 excludes, >=2 multi-segment only; use coiled_coils_desc or @3di_coiled_coil_long.";
const CAVEAT_LONGEST_IDR: &str = "Pure SEG-20 low-complexity tract length (CAID2 binary F1=0.094) — flags polar/charged repeats, misses ~90% of high-complexity IDRs. Use min_plddt on AFDB structures or pvault_evaluate_construct (AFDB 3D F1=0.809) for full disorder.";
const CAVEAT_TM_HELICES: &str = "SP-gated Hessa (2007) alpha-TM only (MCC=0.827). Misses outer-membrane beta-barrel OMPs (1.4%).";

fn read_where_dsl_tier(tier_str: &str) -> anyhow::Result<Value> {
    let Some(tier) = WhereDslTier::parse(tier_str) else {
        anyhow::bail!(
            "Unknown WHERE DSL tier '{tier_str}'. Valid tiers: tier0, tier1, tier2, tier3a, tier3b"
        );
    };
    let payload = match tier {
        WhereDslTier::Tier0 => json!({
            "tier": tier.as_str(),
            "label": tier.label(),
            "fields": [
                { "name": "tax_id", "type": "u32", "ops": "=, !=, IN (...)", "example": "tax_id IN (9606, 10090)" },
                { "name": "clade", "type": "str|u32", "ops": "=, !=", "example": "clade = 'Bacteria' OR clade = 2" },
                { "name": "species", "type": "str", "ops": "=, !=, ~=, ^=", "example": "species ~= 'Thermus'" },
                { "name": "family", "type": "str", "ops": "=, !=, ^=, IN (...)", "example": "family = 'PF00069'" },
                { "name": "family_id", "type": "u32", "ops": "=, !=, IN a..b", "example": "family_id = 0" },
                { "name": "cluster_id", "type": "u32", "ops": "=, !=, IN a..b, IN (...)", "example": "cluster_id IN 0..50" },
                { "name": "seq_id", "type": "u32", "ops": "=, !=, IN a..b, IN (...)", "example": "seq_id IN 0..1000" },
                { "name": "accession", "type": "str", "ops": "=, !=, ^=, ~=, IN (...)", "example": "accession ^= 'P00533'" },
                { "name": "gene", "type": "str", "ops": "=, !=, ^=, IN (...)", "example": "gene = 'EGFR'" },
                { "name": "description", "type": "str", "ops": "=, !=, ~=, ^=", "example": "description ~= 'kinase'" },
                { "name": "pe", "type": "u8 (0..5)", "ops": "=, <=, IN a..b", "example": "pe <= 2 (0=unannotated, 1..5=UniProt PE)" },
                { "name": "reviewed", "type": "bool", "ops": "=", "example": "reviewed = true (Swiss-Prot)" },
                { "name": "has_3d", "type": "bool", "ops": "=", "example": "has_3d = true" },
                { "name": "chain_count", "type": "u32", "ops": "=, !=, <, <=, >, >=, IN", "example": "chain_count >= 2" },
                { "name": "tier", "type": "enum", "ops": "=, !=, IN", "example": "tier = 'seed' | 'full'" },
                { "name": "arch", "type": "str", "ops": "=, ~=, ^=, IN (...)", "example": "arch = 'SH2~SH3_1~Pkinase'" },
                { "name": "ec", "type": "str", "ops": "=, ^=, IN (...)", "example": "ec ^= '2.7.11.'" },
                { "name": "location", "type": "str", "ops": "=, !=, ~=, IN (...)", "example": "location = 'Cytoplasm'" }
            ]
        }),
        WhereDslTier::Tier1 => json!({
            "tier": tier.as_str(),
            "label": tier.label(),
            "fields": [
                { "name": "cluster_size", "type": "u32", "unit": "members", "example": "cluster_size >= 100" },
                { "name": "centroid_len", "type": "u32", "unit": "residues", "example": "centroid_len IN 150..450" },
                { "name": "conserved_pct", "type": "f32 (0..100)", "unit": "% columns >=70% conserved", "example": "conserved_pct >= 25.0" }
            ]
        }),
        WhereDslTier::Tier2 => json!({
            "tier": tier.as_str(),
            "label": tier.label(),
            "fields": [
                { "name": "len", "type": "u32", "unit": "ungapped residues", "example": "len IN 100..450" },
                { "name": "pct_id", "type": "f32 (0..100)", "unit": "% identity to cluster centroid (distinct from query_pct_id on search hits & cross-cluster trees)", "example": "pct_id >= 40.0" },
                { "name": "cov", "type": "f32 (0..100)", "unit": "% centroid coverage", "example": "cov >= 80.0" },
                { "name": "is_centroid", "type": "bool", "unit": "cluster representative", "example": "is_centroid = true" }
            ]
        }),
        WhereDslTier::Tier3a => json!({
            "tier": tier.as_str(),
            "label": tier.label(),
            "fields": [
                { "name": "pi", "scale": "0.0..14.0", "desc": "Isoelectric point (avoid 6.5..7.5 for cytosolic solubility)", "example": "pi IN 5.0..6.5" },
                { "name": "charge", "scale": "f32", "desc": "Net charge at pH 7.4", "example": "charge <= -2.0" },
                { "name": "gravy", "scale": "-4.5..4.5", "desc": "Kyte-Doolittle hydropathy (< 0 hydrophilic)", "example": "gravy < -0.2" },
                { "name": "max_hydro_19 / tm_helices", "scale": "-4.5..4.5 / u8", "desc": format!("Peak 19-aa Kyte-Doolittle GRAVY and {CAVEAT_TM_HELICES}"), "example": "tm_helices = 0 AND max_hydro_19 < 1.2" },
                { "name": "has_signal_peptide", "scale": "bool", "desc": CAVEAT_SIGNAL_PEPTIDE, "example": "has_signal_peptide = false AND tm_helices = 0" },
                { "name": "coiled_coils", "scale": "u8", "desc": CAVEAT_COILED_COILS, "example": "coiled_coils = 0" },
                { "name": "longest_idr", "scale": "u16", "desc": CAVEAT_LONGEST_IDR, "example": "longest_idr <= 30" },
                { "name": "cys / cys_pct", "scale": "u32 / 0..100", "desc": "Cysteine count or percentage", "example": "cys = 0" },
                { "name": "trp_tyr / a280_01pct", "scale": "u32 / f32 (L g^-1 cm^-1)", "desc": "Trp+Tyr count and specific UV280 0.1% absorbance", "example": "trp_tyr >= 2 AND a280_01pct >= 0.8" },
                { "name": "aromatic_pct / aliphatic_index", "scale": "0..100 / 0..200", "desc": "Aromatic % and Ikai thermostability index", "example": "aliphatic_index >= 85.0" },
                { "name": "seq_entropy / fcr / pro / pro_pct / mw", "scale": "bits / 0..1 / u32 / 0..100 / Da", "desc": "Shannon complexity (>=3.2 non-LCR), fraction charged, Pro count/%, Da mass", "example": "seq_entropy >= 3.2 AND fcr <= 0.35 AND pro_pct <= 8.0" },
                { "name": "n_term_gravy(W) / c_term_gravy(W) / n_term_charge(W) / c_term_charge(W)", "scale": "W in 8..=64 (default 20)", "desc": "Terminal window GRAVY or charge", "example": "n_term_gravy(20) >= 1.4 AND c_term_gravy(16) < 0.0" },
                { "name": "has_intact_n_term / has_intact_c_term", "scale": "bool", "desc": "Intact biological N- or C-terminus", "example": "has_intact_n_term = true AND has_intact_c_term = true" },
                { "name": "motif", "scale": "PROSITE or @<motif>", "desc": "1D sequence pattern or named catalog handle", "example": "motif = '@walker_a' AND motif != '@n_glycosylation'" }
            ]
        }),
        WhereDslTier::Tier3b => json!({
            "tier": tier.as_str(),
            "label": tier.label(),
            "fields": [
                { "name": "plddt / min_plddt", "scale": "0.0..100.0 (predicted only)", "desc": "Mean or minimum residue pLDDT confidence on predicted models", "example": "plddt >= 85.0 AND min_plddt >= 70.0" },
                { "name": "b_factor / max_b_factor", "scale": "0.5..127.5 A^2 (experimental only)", "desc": "Mean or maximum residue crystallographic/cryo-EM Debye-Waller B-factor (lower = more ordered)", "example": "b_factor <= 25.0 AND max_b_factor <= 45.0" },
                { "name": "resolution", "scale": "Angstroms", "desc": "Experimental crystallographic/cryo-EM resolution", "example": "resolution <= 2.0" },
                { "name": "source / license", "scale": "enum", "desc": "source = 'pdb'|'afdb', license = 'cc_by'|'pd'", "example": "source = 'pdb'" },
                { "name": "cofactor", "scale": "PDB het_id", "desc": "Bound ligand/metal code (ZN, MG, MN, FE, SF4, HEM, ATP, NAD, FAD, PLP)", "example": "cofactor = 'ZN'" },
                { "name": "helix_pct / sheet_pct / coil_pct", "scale": "0.0..100.0", "desc": "DSSP secondary structure percentages", "example": "helix_pct >= 50.0 AND coil_pct <= 25.0" },
                { "name": "conformations / hinge_residues / hinge_rmsd", "scale": "u32 / u32 / Angstroms", "desc": "Multi-conformer ensemble count and conformational hinge metrics", "example": "conformations >= 2 AND hinge_rmsd >= 1.8" },
                { "name": "motif_3di", "scale": "3Di pattern or @3di_<id>", "desc": "pvault State3Di-v2 (Foldseek-inspired 18D VQ-VAE, non-interoperable with Foldseek 3Di; ACDEFGHIKLMNPQRSTVWY; X unknown) structural motif", "example": "motif_3di = '@3di_rossmann_bab'" },
                { "name": "triad", "scale": "3D constellation (Cβ–Cβ Å)", "desc": "Pairwise Cβ–Cβ distance constraints (default Cβ; '@CA' for Cα; '#1..#9' role sigils for homotypic repeats); wrap coupled 3D terms in chain(...)", "example": "chain(plddt >= 80.0 AND triad = 'C#1-C#2:3.0..6.8, C#1-H:3.0..6.8')" }
            ]
        }),
    };
    Ok(payload)
}

fn read_prosite_and_3di_schema() -> Value {
    json!({
        "prosite_syntax": {
            "rules": [
                { "token": "A-C-D or ACD", "meaning": "Exact amino acid or 3Di state sequence (hyphens optional)" },
                { "token": "x or .", "meaning": "Any single residue / 3Di state" },
                { "token": "[LIVM]", "meaning": "Any state inside brackets" },
                { "token": "{P} or [^P]", "meaning": "Any state EXCEPT those inside braces" },
                { "token": "x(3) or x(2,4)", "meaning": "Exact (3) or bounded range (2..=4) repetition quantifier" },
                { "token": "< or ^", "meaning": "N-terminal anchor" },
                { "token": "> or $", "meaning": "C-terminal anchor" }
            ],
            "anti_hallucination_note": "Never use PCRE '.*' or '+' quantifiers; use 'x(min,max)' instead. For motif_3di, only canonical pvault State3Di-v2 letters ACDEFGHIKLMNPQRSTVWY (plus wildcard x or .) are valid; B, J, O, U, Z are invalid."
        },
        "state3di_v2_alphabet": {
            "brand_note": "pvault State3Di-v2 (Foldseek-inspired 18D VQ-VAE, non-interoperable with Foldseek 3Di)",
            "valid_letters": "A C D E F G H I K L M N P Q R S T V W Y (20 canonical State3Di-v2 states; X = unknown/unmodeled; B, J, O, U, Z are INVALID in 3Di)",
            "geometric_groups": {
                "alpha_helical_core": [
                    "N (buried/packed alpha-helix core)",
                    "V (canonical alpha-helix core)",
                    "Q (abundant exposed/rod alpha-helix)",
                    "M, I, R, Y (helical caps and curved/kinked helices)"
                ],
                "beta_strand_sheet": [
                    "L (primary beta-strand core)",
                    "F (canonical extended beta-sheet core)",
                    "C (buried beta-strand)",
                    "E (antiparallel/twisted beta-sheet core)"
                ],
                "turns_loops_and_coils": [
                    "K (flexible loop and coil-rich segments)",
                    "D (extended coil / edge beta-strand)",
                    "H (turn/loop transitions)",
                    "A, G, P, S, T, W (tertiary turn, cap, and packing microstates)"
                ]
            },
            "curated_3di_handles": [
                "@3di_helix_core",
                "@3di_beta_strand",
                "@3di_helix_turn_helix",
                "@3di_beta_hairpin",
                "@3di_rossmann_bab",
                "@3di_coiled_coil_long"
            ],
            "structure_inputs": "pvault_search_homologs(mode='structural_3di') and pvault_evaluate_construct(parent=...) accept .p3d accessions, inline .pdb/.cif (<=4MiB), local paths with optional '#<chain>' on stdio MCP, or staged '@s_<16-hex>[#<chain>]' handles from POST /api/v1/structures/stage over HTTP."
        }
    })
}

fn read_sort_and_projections_schema() -> Value {
    json!({
        "sort_parameter": "ORDER BY (pvault_query) / sort (pvault_search_homologs)",
        "sort_values": {
            "pvault_query": [
                "seq_id_asc / seq_id_desc",
                "len_asc / len_desc",
                "centroid_len_asc / centroid_len_desc",
                "pct_id_desc / pct_id_asc",
                "cov_desc / cov_asc",
                "cluster_size_desc / members_desc / cluster_size_asc / members_asc",
                "gravy_asc / soluble / gravy_desc / hydrophobic",
                "pi_asc / pi_desc",
                "charge_asc / charge_desc",
                "ai_desc / aliphatic_index_desc / ai_asc",
                "entropy_desc / seq_entropy_desc / entropy_asc",
                "cys_asc / cys_desc",
                "cys_pct_asc / cys_pct_desc",
                "aromatic_pct_desc / aromatic_pct_asc",
                "pro_pct_desc / pro_pct_asc",
                "fcr_desc / fcr_asc",
                "mw_asc / mw_desc",
                "a280_01pct_desc / a280_01pct_asc",
                "longest_idr_desc / longest_idr_asc / idr_desc / idr_asc",
                "tm_helices_desc / tm_helices_asc / tm_desc / tm_asc",
                "coiled_coils_desc / coiled_coils_asc / cc_desc / cc_asc",
                "plddt_desc / plddt_asc",
                "resolution_asc / resolution_desc",
                "hinge_rmsd_desc / hinge_rmsd_asc",
                "helix_pct_desc / helix_pct_asc",
                "sheet_pct_desc / sheet_pct_asc"
            ],
            "pvault_query_group_by_cluster": [
                "cluster_id_asc / cluster_id_desc",
                "matched_members_desc / matched_members_asc",
                "members_desc / members_asc",
                "centroid_len_desc / centroid_len_asc"
            ],
            "pvault_search_homologs_1d": [
                "score_desc",
                "pct_id_desc",
                "cov_query_desc",
                "member_count_desc",
                "centroid_len_asc / centroid_len_desc"
            ],
            "pvault_search_homologs_3di": [
                "structural_score_desc",
                "tm_score_desc",
                "lddt_desc",
                "bit_score_desc",
                "evalue_asc",
                "pct_id_3di_desc",
                "pct_id_1d_desc",
                "len_asc / len_desc"
            ]
        },
        "sort_notes": {
            "pvault_query.pct_id": "Sorts by stored pct_id_to_centroid (identity to cluster centroid, NOT search-query identity when refining @h_xxxx handles).",
            "pvault_query.precision": "PRECISION QUANTIZED (default: O(1) SoA 8-bit grid + PVOVF1) or PRECISION EXACT (opt-in exact f32 refinement).",
            "pvault_search_homologs": "MCP locks canonical score ranking (score_desc 1D / structural_score_desc 3Di); CLI & REST support all sort_values."
        },
        "select_and_histograms": {
            "pvault_query": {
                "default_select": "Narrow core row (~100 B/row, zero .pvpack HeaderPage decompression).",
                "explicit_select": "Use SELECT <cols> for biophysics, description, centroid_description, sequence, or cluster columns.",
                "histograms": "histograms=true opts into length_bucket_histogram, top_tax_ids, and top_superkingdoms (default false)."
            },
            "pvault_lookup_accession": {
                "default": "Always returns full untruncated sequence inline plus O(1) biophysics and motifs (with exact -> UniProt stem fallback)."
            }
        },
        "wide_file_exports": {
            "parameter": "output_path (stdio-only: *.tsv, *.jsonl, *.fasta, *.json, *.nwk)",
            "supported_tools": ["pvault_lookup_accession", "pvault_query", "pvault_search_homologs", "pvault_inspect_cluster", "pvault_materialize_msa", "pvault_evaluate_construct"],
            "behavior": "In stdio mode writes up to 5000 rows directly to local output_path; remote HTTP /mcp omits and rejects output_path (use download_url or @a_xxxx resources)."
        }
    })
}

fn read_workflows_guide() -> Value {
    json!({
        "workflows": [
            {
                "id": "soluble_homolog_replacement",
                "title": "1. Soluble & Expressible Homolog Replacement",
                "steps": [
                    "Step 1: Call pvault_search_homologs(query='<target_seq>', mode='homolog_align', min_pct_id=30) -> returns session handle '@h_0001'.",
                    "Step 2: Call pvault_query(query=\"FROM default WHERE @h_0001 AND @preset:ecoli_soluble_workhorse AND motif != '@n_glycosylation' ORDER BY gravy ASC LIMIT 8 SELECT accession, len, gravy, pi\") -> ranks soluble, tag-ready homologs and returns '@h_0002'.",
                    "Step 3: Call pvault_measure_3d_geometry(accession=<top_hit_seq_id_or_acc>) to verify active-site 3D constellation and pLDDT."
                ]
            },
            {
                "id": "zero_shot_construct_audit_and_dms",
                "title": "2. Zero-Shot Construct Fitness Audit, Mutations & Windowed DMS",
                "steps": [
                    "Step 1: Call pvault_lookup_accession(query='<uniprot_id>') -> obtain cluster_id and full wild-type sequence.",
                    "Step 2: Call pvault_inspect_cluster(target=<cid>) -> inspect conserved columns, Shannon entropy, Neff, and 3D hotspots (use pvault_evaluate_construct(include_epistasis=true) for MI_APC epistatic pairs).",
                    "Step 3 (Batch Mutations): Call pvault_evaluate_construct(parent='<uniprot_id_or_seq>', mutations=['V01=S100R','V02=A42V:K89E','V03=del54-56']) -> scores 1..=128 variants in 1 call via PVVEP08 dual-tower ΔE (drill down >8KiB via drill_down['leaderboard']).",
                    "Step 4 (Windowed DMS): Call pvault_evaluate_construct(cluster=<cid>, sequence='<engineered_seq>', scan_mutagenesis_span={'start': <start>, 'end': <end>}) -> audit ΔE fitness penalties and rank stabilizing single mutants (drill down >8KiB via drill_down['dms']).",
                    "Step 5 (Potts Multi-Mutant Design): Call pvault_optimize_construct(target='<uniprot_id_or_seq>', budget='1-3', top_k=8) -> proposes ranked epistatic multi-mutants with auto-locked functional sites and biophysical developability checks."
                ]
            },
            {
                "id": "colabfold_multimer_and_filtered_msa",
                "title": "3. Filtered Clade A3M & ColabFold Multimer MSA Synthesis",
                "steps": [
                    "Step 1: Narrow a family via pvault_query(query=\"FROM pfam_a WHERE family = 'PF00069' AND is_centroid = true AND @preset:active_protein_kinases_hrd_dfg\") -> '@h_0003'.",
                    "Step 2 (Monomer A3M): Call pvault_materialize_msa(target='@h_0003', max_sequences=256, where='pct_id >= 40 AND cov >= 70') -> read full .a3m via resources/read on returned artifact_uri ('pvault://artifact/<id>?offset=0&limit=12000') or download_url.",
                    "Step 3 (Hetero-Multimer): Call pvault_materialize_msa(target='>ChainA\\n...\\n>ChainB\\n...', mode='all') -> fetch full .tar.gz via download_url or paired/uniref text via artifact_uri."
                ]
            },
            {
                "id": "denovo_3d_parent_and_fold_search",
                "title": "4. De Novo 3D Fold Search & Structure-Anchored Construct Audit",
                "steps": [
                    "Step 1 (Remote HTTP): Stage a .pdb/.cif once via POST /api/v1/structures/stage (raw text/plain body, <=4MiB) -> returns '@s_<16-hex>' and chain list (on local stdio MCP, pass 'path/to/design.pdb#A' directly).",
                    "Step 2 (3Di Fold Search): Call pvault_search_homologs(query='@s_<16-hex>#A', mode='structural_3di') -> ranks structural homologs by TM-score/3Di.",
                    "Step 3 (De Novo Audit / VEP): Call pvault_evaluate_construct(parent='@s_<16-hex>#A', mutations=['V01=L42A']) -> anchors PVVEP08 3D-only VEP (>=90% id) and 3D surface/redox checks directly on the uploaded backbone."
                ]
            }
        ]
    })
}

fn read_scientific_accuracy_guide() -> Value {
    json!({
        "exactness_tiers": {
            "tier1_exact": "Reduced seq physics (MW incl. U=150.04 Da, Pace A280, GRAVY, Bjellqvist pI/charge; SS deferred RM-190), DSSP Q3=99.3%, BioLiP2 0.07% artifact.",
            "tier2_3d_template": "WT .p3d (~0.03A backbone, ~0.21A Engh-Huber sidechains from 16-bit chi; fetch raw wwPDB for rigid docking/MD; disulfides F1=0.898 Cb-Cb; metal F1=0.809, M-CSA top1=69.8%, AFDB disorder F1=0.821/AUC=0.939). AlreadySolved: PDB 100% ID, >=80% cov; template_caveats[] apo/NMR/>3.5A; no refolding.",
            "tier3_cpu_prescreen": "ms CPU pre-screens. lookup_accession: curated Swiss-Prot SPs on sprot2503, predicted 1D Sec/SPI HMM SPs on uncurated vaults (pfam_a N-term-gated; audit runs PVTOPO05).",
            "epistemic_ledger": "audit_scope + audit_checks (8 core + quaternary_and_assembly: no_modeled_flags|observation|conflict|partial|not_evaluated). Conflict>skipped>observation."
        },
        "dsl_field_caveats": {
            "coiled_coils": CAVEAT_COILED_COILS,
            "longest_idr": CAVEAT_LONGEST_IDR,
            "tm_helices": CAVEAT_TM_HELICES,
            "has_signal_peptide": CAVEAT_SIGNAL_PEPTIDE,
            "precision_mode": "PRECISION QUANTIZED=8-bit bins; EXACT refines f32 bounds."
        },
        "construct_audit_caveats": {
            "cofactors_3d_vs_apo": "CofactorEvidenceTier: 3D holo prosthetic_or_vetted_metal + catalytic_nucleotide_or_substrate (98.2% prec, 87.5% rec, F1=0.926); small_molecule_or_inhibitor + low_occupancy_or_unvetted_metal facts only; apo family_or_sequence_prior (100.0% prec, 73.4% rec, F1=0.847, 0.0% FPR).",
            "sap_8a": "Black & Mould patch triage (rho=0.316 vs Jain 2017 mAb HIC).",
            "domak_3d": "Contiguous domains (MCC=0.490, 5.0% oversplit FPR); 30.8% recall discontinuous.",
            "evolution_and_indels": "PVVEP08 v8.2 (Struct3dTowerV4+EvoTowerV6+UnifiedMdi) + PVTOPO05; needs parent/cluster_id; batch<=128. Units: calibrated_nats(ln) across evaluate/optimize/landscape/score-variants.",
            "site_codes": "surf(<=5)/bnd(6-12)/core(>12) HSE-up; H/E/C=DSSP; cof:/lig:; metal, active_site, ss, ptm:chromophore, TM, SP, idr; iface:<p>@<d>A.",
            "state3di_v2": "CATH-S40 ROC1: Superfamily=0.554, Family=0.978, distant Fold=0.118.",
            "homolog_align": "1D Syncmer+SW anchors exact #1; <40% ID use structural_3di.",
            "cross_cluster_phylo_and_msa": "@h_xxxx query-frame BioNJ+LG+Gamma4 screening (export .a3m for MAFFT/IQ-TREE); WHERE pct_id is centroid-relative vs query_pct_id; max_id=100 retains close orthologs.",
            "host_and_compartments": "host (e_coli|mammalian|insect|yeast) optional; omitting skips host & emit_dna."
        },
        "interpretation_rules": {
            "coverage_and_effect": "evidence_coverage; audit_checks; disjoint conflicts[]/observations[]/skipped[]; EXCISED_METAL_OR_CATALYTIC_SITE; tm_orientation. effect_class: destabilizing_3d | active_site_disruption | evolutionarily_intolerant | msa_disfavored_unmodeled_3d | discordant_msa_3d | unmodeled_3d | covalent_ptm_gap | nearly_neutral | msa_favored_unmodeled_3d | favored_consensus_3d.",
            "intentionally_omitted": "No status/severity prose, 3D electrostatics, opt-in @motifs, bare KR/RR (Furin on euk secretory synthetic linkers only), host N-glyc, native SP tax, missing-SP-in-secreted, compartment-hint advice, AFDB-over-PDB erasure, or Assembly-1 guesses."
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::JsonRpcResponse;
    use pvault_query::dsl::QueryPresetCategory;
    use pvault_query::prosite::MotifCategory;

    /// Individual static/paged `INV-MCP-CATALOG-RESOURCES` pages remain compact (`< 4,096 B`).
    const MAX_MCP_CATALOG_RESOURCE_BYTES: usize = 4_096;

    #[test]
    fn test_all_mcp_resources_and_templates_documented_in_mcp_server_md() {
        let mcp_doc = include_str!("../../../docs/mcp-server.md");
        let resources = list_resources_payload()["resources"]
            .as_array()
            .expect("resources array")
            .clone();
        assert_eq!(resources.len(), 9);
        for res in &resources {
            let uri = res["uri"].as_str().expect("resource uri");
            assert!(
                mcp_doc.contains(uri),
                "MCP resource URI '{uri}' is missing from pvault/docs/mcp-server.md"
            );
        }

        let templates = list_resource_templates_payload()["resourceTemplates"]
            .as_array()
            .expect("resourceTemplates array")
            .clone();
        assert_eq!(templates.len(), 12);
        assert!(
            templates
                .iter()
                .any(|t| t["uriTemplate"].as_str() == Some("pvault://audit/{handle}/dms")),
            "resources/templates/list must include pvault://audit/{{handle}}/dms"
        );
        for tmpl in &templates {
            let uri_tmpl = tmpl["uriTemplate"].as_str().expect("uriTemplate");
            assert!(
                mcp_doc.contains(uri_tmpl),
                "MCP resource template '{uri_tmpl}' is missing from pvault/docs/mcp-server.md"
            );
        }
    }

    #[test]
    fn test_mcp_catalog_and_schema_resources_strictly_under_4096_bytes() {
        for payload in [list_resources_payload(), list_resource_templates_payload()] {
            let resp = JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id: json!(1),
                result: Some(payload),
                error: None,
            };
            let encoded = serde_json::to_string(&resp).unwrap();
            assert!(
                encoded.len() <= MAX_MCP_CATALOG_RESOURCE_BYTES,
                "Discovery response size {} > {MAX_MCP_CATALOG_RESOURCE_BYTES}",
                encoded.len()
            );
        }

        let mut uris = vec![
            "pvault://catalog/presets".to_string(),
            "pvault://catalog/presets/cytosolic_cys_free".to_string(),
            "pvault://catalog/presets/kinase".to_string(),
            "pvault://catalog/motifs/curated".to_string(),
            "pvault://catalog/motifs/lookup/walker".to_string(),
            "pvault://catalog/motifs/lookup/zinc".to_string(),
            "pvault://catalog/motifs/lookup/@PS00028".to_string(),
            "pvault://schema/where-dsl".to_string(),
            "pvault://schema/prosite-and-3di".to_string(),
            "pvault://schema/sort-and-projections".to_string(),
            "pvault://guides/workflows".to_string(),
            "pvault://guides/scientific-accuracy".to_string(),
        ];
        for cat in QueryPresetCategory::ALL {
            uris.push(format!("pvault://catalog/presets/{}", cat.as_str()));
        }
        for cat in MotifCategory::ALL_CURATED {
            uris.push(format!("pvault://catalog/motifs/curated/{}", cat.as_str()));
        }
        for tier in WhereDslTier::ALL {
            uris.push(format!("pvault://schema/where-dsl/{}", tier.as_str()));
        }
        for page in 1..=53 {
            uris.push(format!("pvault://catalog/motifs/prosite/{page}"));
        }

        for uri in uris {
            let payload = read_resource_payload(&uri)
                .unwrap_or_else(|e| panic!("Failed to read resource {uri}: {e}"));
            let resp = JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id: json!(1),
                result: Some(payload),
                error: None,
            };
            let encoded = serde_json::to_string(&resp).unwrap();
            assert!(
                encoded.len() <= MAX_MCP_CATALOG_RESOURCE_BYTES,
                "Resource '{uri}' JSON-RPC frame size {} exceeds {MAX_MCP_CATALOG_RESOURCE_BYTES} B",
                encoded.len()
            );
        }

        // Verify scientific-accuracy guide structure is populated and machine-readable
        let sci_payload = read_resource_payload("pvault://guides/scientific-accuracy").unwrap();
        let sci_text = sci_payload["contents"][0]["text"].as_str().unwrap();
        let sci_doc: Value = serde_json::from_str(sci_text).unwrap();
        for key in [
            "exactness_tiers",
            "dsl_field_caveats",
            "construct_audit_caveats",
            "interpretation_rules",
        ] {
            assert!(
                sci_doc.get(key).is_some(),
                "pvault://guides/scientific-accuracy missing required key '{key}'"
            );
        }

        // Verify deterministic errors on invalid URIs / parameters
        assert!(read_resource_payload("pvault://unknown/foo").is_err());
        assert!(read_resource_payload("pvault://catalog/motifs/prosite/0").is_err());
        assert!(read_resource_payload("pvault://catalog/motifs/prosite/54").is_err());
        assert!(read_resource_payload("pvault://schema/where-dsl/tier99").is_err());
        assert!(read_resource_payload("pvault://guides/unknown").is_err());
    }

    #[test]
    fn test_documented_sort_tokens_parse_validly() {
        use crate::protocol::Structural3DiSortOrder;
        use pvault_query::dsl::FilterSortOrder;
        use pvault_query::service::HomologSortOrder;

        let schema = read_sort_and_projections_schema();
        for entry in schema["sort_values"]["pvault_query"]
            .as_array()
            .expect("query sort array")
        {
            for token in entry.as_str().expect("str").split('/') {
                let tok = token.trim();
                assert!(
                    FilterSortOrder::parse_str(tok).is_some(),
                    "Documented pvault_query sort token '{tok}' failed FilterSortOrder::parse_str"
                );
            }
        }
        for entry in schema["sort_values"]["pvault_query_group_by_cluster"]
            .as_array()
            .expect("cluster sort array")
        {
            for token in entry.as_str().expect("str").split('/') {
                let tok = token.trim();
                assert!(
                    pvault_query::dsl::FilterClusterSortOrder::parse_str(tok).is_some(),
                    "Documented pvault_query_group_by_cluster sort token '{tok}' failed FilterClusterSortOrder::parse_str"
                );
            }
        }
        for entry in schema["sort_values"]["pvault_search_homologs_1d"]
            .as_array()
            .expect("homolog 1d sort array")
        {
            for token in entry.as_str().expect("str").split('/') {
                let tok = token.trim();
                assert!(
                    HomologSortOrder::parse_str(tok).is_some(),
                    "Documented pvault_search_homologs_1d sort token '{tok}' failed HomologSortOrder::parse_str"
                );
            }
        }
        for entry in schema["sort_values"]["pvault_search_homologs_3di"]
            .as_array()
            .expect("homolog 3di sort array")
        {
            for token in entry.as_str().expect("str").split('/') {
                let tok = token.trim();
                assert!(
                    Structural3DiSortOrder::parse_str(tok).is_some(),
                    "Documented pvault_search_homologs_3di sort token '{tok}' failed Structural3DiSortOrder::parse_str"
                );
            }
        }

        for variant in HomologSortOrder::ALL {
            assert_eq!(
                serde_json::to_value(variant).expect("serialize HomologSortOrder"),
                json!(variant.as_str())
            );
            assert_eq!(
                serde_json::from_value::<HomologSortOrder>(json!(variant.as_str()))
                    .expect("deserialize HomologSortOrder"),
                variant
            );
            assert_eq!(HomologSortOrder::parse_str(variant.as_str()), Some(variant));
        }
        for variant in pvault_query::dsl::FilterClusterSortOrder::ALL {
            assert_eq!(
                serde_json::to_value(variant).expect("serialize FilterClusterSortOrder"),
                json!(variant.as_str())
            );
            assert_eq!(
                serde_json::from_value::<pvault_query::dsl::FilterClusterSortOrder>(json!(
                    variant.as_str()
                ))
                .expect("deserialize FilterClusterSortOrder"),
                variant
            );
            assert_eq!(
                pvault_query::dsl::FilterClusterSortOrder::parse_str(variant.as_str()),
                Some(variant)
            );
        }
    }

    #[test]
    fn test_documented_curated_3di_handles_resolve_and_compile() {
        let schema = read_prosite_and_3di_schema();
        let handles = schema["state3di_v2_alphabet"]["curated_3di_handles"]
            .as_array()
            .expect("curated_3di_handles array");
        let valid_letters = schema["state3di_v2_alphabet"]["valid_letters"]
            .as_str()
            .expect("valid_letters str");
        assert!(valid_letters.contains("A C D E F G H I K L M N P Q R S T V W Y"));
        assert!(valid_letters.contains("B, J, O, U, Z are INVALID"));
        let serialized = serde_json::to_string(&schema).expect("serialize prosite-and-3di schema");
        assert!(
            serialized.len() < 16_384,
            "MCP INV-5.1 ceiling exceeded: {} bytes",
            serialized.len()
        );
        assert_eq!(handles.len(), 6);
        for entry in handles {
            let handle = entry.as_str().expect("handle str");
            let motif = pvault_core::prosite::resolve_named_motif(handle).unwrap_or_else(|e| {
                panic!("Documented handle '{handle}' missing from catalog: {e}")
            });
            assert_eq!(
                motif.category,
                pvault_core::prosite::MotifCategory::Structural3Di
            );
            let parsed = pvault_core::prosite::PrositePattern::compile_3di(motif.pattern)
                .unwrap_or_else(|e| {
                    panic!(
                        "3Di motif '{handle}' ('{}') failed compile_3di: {e}",
                        motif.pattern
                    )
                });
            assert!(
                parsed.min_len() >= 5 && parsed.min_len() <= 64,
                "3Di motif '{handle}' has unexpected min_len {}",
                parsed.min_len()
            );
        }
    }

    #[test]
    fn test_pass2_audit_raw_slice_utf8_multibyte_forward_progress() {
        let mut store = AuditReportStore::new();
        let raw_payload = r#"{"msg":"ΔG → −2.5 kcal/mol — 8 Å α/β"}"#;
        let handle = store
            .insert(
                Some("sprot2503".to_owned()),
                None,
                1,
                std::sync::Arc::from(raw_payload),
            )
            .expect("insert audit report");
        let arrow_offset = raw_payload.find('→').expect("arrow char");
        let uri = format!("pvault://audit/@{handle}/raw?offset={arrow_offset}&limit=1");
        let resp = read_audit_resource_payload(&mut store, &uri)
            .expect("read raw slice at 3-byte utf-8 char");
        let text = resp["contents"][0]["text"].as_str().expect("text json");
        let slice: Value = serde_json::from_str(text).expect("parse slice");
        assert_eq!(slice["offset"].as_u64(), Some(arrow_offset as u64));
        assert_eq!(slice["returned_bytes"].as_u64(), Some(3));
        assert_eq!(slice["chunk"].as_str(), Some("→"));
        assert_eq!(
            slice["next_offset"].as_u64(),
            Some((arrow_offset + 3) as u64)
        );
        assert_eq!(slice["has_more"].as_bool(), Some(true));

        // Walk the entire payload with limit=1 and confirm exact reconstruction without looping.
        let mut rebuilt = String::new();
        let mut offset = 0usize;
        let mut steps = 0usize;
        loop {
            steps += 1;
            assert!(steps <= raw_payload.len() + 1, "infinite pagination loop");
            let page_uri = format!("pvault://audit/@{handle}/raw?offset={offset}&limit=1");
            let page_resp = read_audit_resource_payload(&mut store, &page_uri).expect("read page");
            let page: Value =
                serde_json::from_str(page_resp["contents"][0]["text"].as_str().expect("text"))
                    .expect("parse page");
            rebuilt.push_str(page["chunk"].as_str().expect("chunk"));
            if !page["has_more"].as_bool().unwrap_or(false) {
                break;
            }
            let next =
                usize::try_from(page["next_offset"].as_u64().expect("next_offset")).expect("usize");
            assert!(next > offset, "strict forward progress violated");
            offset = next;
        }
        assert_eq!(rebuilt, raw_payload);
    }

    #[test]
    fn test_wave1_pr2_audit_dna_resource_section_and_clean_float_rounding() {
        let mut store = AuditReportStore::new();
        // Deliberately embed IEEE-754 f32->f64 widening candidates (0.55f32 -> 0.550000011920929,
        // 60.2f32 -> 60.20000076293945, 51.3f32 -> 51.29999923706055) via ConstructDnaReportDto.
        let dna = pvault_audit::ConstructDnaReportDto {
            input_mode: pvault_core::dna::DnaInputMode::LongestOrf,
            dna_resource_uri: None,
            chains: vec![pvault_audit::ChainDnaReportDto {
                chain_id: 2,
                header: "DNA_ROUNDING_TEST".to_owned(),
                translation: None,
                optimization: Some(pvault_core::dna::DnaOptimizationResultDto {
                    host: pvault_core::dna::DnaCodonHost::EColiK12,
                    transl_table: pvault_core::dna::DnaTranslTable::Bacterial11,
                    optimized_dna: Some("ATGCAGATCTTCGTGAAGACCCTGACCGGCTAA".to_owned()),
                    length_bp: 33,
                    includes_stop_codon: true,
                    dna_spilled: false,
                    before_qc: None,
                    after_qc: pvault_core::dna::DnaQcMetricsDto {
                        cai: 0.55f32,
                        gc_pct: 51.3f32,
                        min_window_gc_pct: 48.2f32,
                        max_window_gc_pct: 54.6f32,
                        rare_codon_stalls: 0,
                        restriction_hits: 0,
                        cryptic_motif_hits: 0,
                        homopolymer_runs: 0,
                        direct_repeat_hits: 0,
                        five_prime_hairpin_stem_bp: 3,
                        synthesis_ready: true,
                        synthesis_ready_blockers: Vec::new(),
                        screened_enzymes: Vec::new(),
                    },
                    edits_total_count: 0,
                    edits_summary: None,
                    edits: Vec::new(),
                    forward_primer: Some(pvault_core::dna::CloningPrimerDto {
                        direction: pvault_core::dna::PrimerDirection::Forward,
                        annealing_seq: "ATGCAGATCTTCGTGAAGAC".to_owned(),
                        overhang_seq: String::new(),
                        full_seq: "ATGCAGATCTTCGTGAAGAC".to_owned(),
                        length_bp: 20,
                        annealing_length_bp: 20,
                        tm_c: 60.2f32,
                        gc_pct: 45.0f32,
                    }),
                    reverse_primer: None,
                }),
                skipped_reason: None,
            }],
        };
        let raw_doc = serde_json::to_string(&json!({ "dna": dna })).expect("serialize raw");
        let handle = store
            .insert(
                Some("sprot2503".to_owned()),
                None,
                2,
                std::sync::Arc::from(raw_doc),
            )
            .expect("insert handle");

        for uri in [
            format!("pvault://audit/@{handle}/dna"),
            format!("pvault://audit/@{handle}/dna?section=dna"),
            format!("pvault://audit/@{handle}/dna?section=summary"),
        ] {
            let resp = read_audit_resource_payload(&mut store, &uri).expect("read dna resource");
            let frame_len = serde_json::to_string(&resp).expect("json").len();
            assert!(
                frame_len < crate::MAX_MCP_RESPONSE_BYTES,
                "DNA resource {uri} exceeded INV-5.1 16 KiB ceiling: {frame_len} B"
            );
            let text = resp["contents"][0]["text"].as_str().expect("text json");
            assert!(
                !text.contains("0.5500000") && !text.contains("60.200000"),
                "Unrounded f32->f64 widening tail leaked in {uri}: {text}"
            );
            let parsed: Value = serde_json::from_str(text).expect("parse dna json");
            assert_eq!(parsed["section"], json!("dna"));
            assert_eq!(
                parsed["dna"]["chains"][0]["optimization"]["after_qc"]["cai"],
                json!(0.55)
            );
            assert_eq!(
                parsed["dna"]["chains"][0]["optimization"]["forward_primer"]["tm_c"],
                json!(60.2)
            );
        }
    }

    #[test]
    fn test_mcp_scientific_accuracy_and_where_dsl_drift_guard_and_size_bounds() {
        use pvault_query::prosite::{CURATED_MOTIFS, PROSITE_MOTIFS};

        const RETIRED_STRINGS: &[&str] = &[
            "Lupas",
            "von Heijne 1986 PSSM",
            "von Heijne Sec/SPI PSSM",
            "Curated Swiss-Prot FT SIGNAL",
            "curated Swiss-Prot FT SIGNAL",
            "Superfamily=0.730",
            "Family=1.000",
            "MCC=0.841",
            "~9.7%",
            "~9% TM1 FPR",
            "89 curated",
            "1,393",
            "20-state Foldseek 3Di",
            "Foldseek 20-state",
            "EvoTowerV4",
            "HybridS2",
            "PVTOPO01 v2",
            "pvtopo01 v2",
        ];

        let payloads = [
            ("resources/list", list_resources_payload()),
            (
                "resources/templates/list",
                list_resource_templates_payload(),
            ),
            (
                "pvault://schema/where-dsl",
                read_resource_payload("pvault://schema/where-dsl").expect("where-dsl"),
            ),
            (
                "pvault://schema/where-dsl/tier3a",
                read_resource_payload("pvault://schema/where-dsl/tier3a")
                    .expect("where-dsl/tier3a"),
            ),
            (
                "pvault://guides/scientific-accuracy",
                read_resource_payload("pvault://guides/scientific-accuracy")
                    .expect("scientific-accuracy"),
            ),
            (
                "pvault://schema/where-dsl/tier3b",
                read_resource_payload("pvault://schema/where-dsl/tier3b")
                    .expect("where-dsl/tier3b"),
            ),
            (
                "pvault://schema/prosite-and-3di",
                read_resource_payload("pvault://schema/prosite-and-3di").expect("prosite-and-3di"),
            ),
        ];

        for (name, payload) in &payloads {
            let encoded = serde_json::to_string(&JsonRpcResponse {
                jsonrpc: "2.0".to_owned(),
                id: json!(1),
                result: Some(payload.clone()),
                error: None,
            })
            .expect("encode MCP resource");
            assert!(
                encoded.len() < MAX_MCP_CATALOG_RESOURCE_BYTES,
                "{name} exceeded INV-MCP-CATALOG-RESOURCES < 4,096 B ceiling: {} B",
                encoded.len()
            );
            for retired in RETIRED_STRINGS {
                assert!(
                    !encoded.contains(retired),
                    "{name} contains retired string '{retired}'"
                );
            }
        }

        // Verify exact live catalog counts in discovery descriptions
        let curated_count = CURATED_MOTIFS.len();
        let total_count = curated_count + PROSITE_MOTIFS.len();
        let list_json = serde_json::to_string(&payloads[0].1).expect("list json");
        assert!(
            list_json.contains(&format!("{curated_count} curated")),
            "resources/list must advertise exact {curated_count} curated motifs"
        );
        let tmpl_json = serde_json::to_string(&payloads[1].1).expect("templates json");
        let total_with_comma = format!("{},{:03}", total_count / 1000, total_count % 1000);
        assert!(
            tmpl_json.contains(&total_with_comma),
            "resources/templates/list must advertise exact {total_with_comma} total motifs"
        );
    }

    #[test]
    fn test_mcp_scientific_accuracy_required_metrics_and_caveats() {
        // Verify synchronized shared caveats and 19-oracle headline numbers
        let acc_payload = read_resource_payload("pvault://guides/scientific-accuracy")
            .expect("scientific-accuracy");
        let acc_json = serde_json::to_string(&acc_payload).expect("accuracy json");
        for required in [
            "Superfamily=0.554",
            "Family=0.978",
            "distant Fold=0.118",
            "MCC=0.879",
            "4.4% TM1 FPR",
            "3.4% mTP FPR",
            "Construct Audit runs PVTOPO05 (vault-MSA-aware neural CRF topology & LOC10 localization)",
            "sprot2503",
            "MARCOIL-64",
            "98.2% prec, 87.5% rec, F1=0.926",
            "100.0% prec, 73.4% rec, F1=0.847, 0.0% FPR",
            "MCC=0.490, 5.0% oversplit FPR",
            "30.8% recall",
            "metal F1=0.809",
            "disulfides F1=0.898",
            "MCC=0.827",
            "Struct3dTowerV4",
            "EvoTowerV6",
            "UnifiedMdi",
            "PVTOPO05",
        ] {
            assert!(
                acc_json.contains(required),
                "pvault://guides/scientific-accuracy missing expected metric/caveat '{required}'"
            );
        }
    }

    #[test]
    fn test_mcp_guides_omit_retired_pross_serp_rescue_advertisements() {
        let wf_json = serde_json::to_string(&read_workflows_guide())
            .expect("workflows json")
            .to_ascii_lowercase();
        assert!(
            !wf_json.contains("rescue") && !wf_json.contains("pross"),
            "pvault://guides/workflows must not advertise retired PROSS rescue: {wf_json}"
        );
        let acc_json = serde_json::to_string(&read_scientific_accuracy_guide())
            .expect("accuracy json")
            .to_ascii_lowercase();
        assert!(
            !acc_json.contains("pross")
                && !acc_json.contains("serp")
                && !acc_json.contains("pross_rescue_source"),
            "pvault://guides/scientific-accuracy must not advertise retired PROSS/SERp rescue: {acc_json}"
        );
        assert!(
            !acc_json.contains("lookup_accession reconciles sps via pvtopo"),
            "pvault://guides/scientific-accuracy must not falsely claim lookup_accession runs PVTOPO04: {acc_json}"
        );
        assert!(
            acc_json.contains("curated swiss-prot sps on sprot2503")
                && acc_json.contains("predicted 1d sec/spi hmm sps"),
            "pvault://guides/scientific-accuracy must document curated + predicted lookup SP policy: {acc_json}"
        );
        assert!(
            !wf_json.contains("inspect conserved columns, shannon entropy, and top mi_apc"),
            "pvault://guides/workflows must not claim pvault_inspect_cluster returns MI_APC pairs: {wf_json}"
        );
        assert!(
            wf_json.contains("include_epistasis=true"),
            "pvault://guides/workflows must direct MI_APC callers to pvault_evaluate_construct(include_epistasis=true): {wf_json}"
        );
        let dsl = read_where_dsl_overview();
        assert!(dsl["select_columns_by_target"]["vaults"].is_string());
        assert!(dsl["select_columns_by_target"]["structures"].is_string());
        assert!(dsl["select_columns_by_target"]["group_by_cluster"].is_string());
    }

    #[test]
    fn test_audit_dms_resource_reads_lossless_and_paginates_under_16k() {
        let mut singles = Vec::new();
        for idx in 0..80usize {
            let pos = (idx % 60) + 1;
            singles.push(json!({
                "rank": idx + 1,
                "centroid_col": pos,
                "construct_pos": pos,
                "wt_aa": "A",
                "mut_aa": "V",
                "mutation_code": format!("A{pos}V"),
                "composite_score": 2.5 - (idx as f64) * 0.01,
                "evo_delta_e": 1.2,
                "delta_e_epistatic": 0.3,
                "struct3d_delta_e": 1.0,
                "ultraconserved": false
            }));
        }
        let doc = json!({
            "vault": "sprot2503",
            "dms_window": {
                "coordinate_frame": "construct",
                "span": { "start": 1, "end": 60 },
                "window_cols": 60,
                "evaluated_single_mutants": 1140,
                "max_entries_per_site": 3,
                "mutable_columns_count": 60,
                "locked_columns_count": 0,
                "top_single_mutants": singles,
                "fitness_source": "pvvep_dual_3d_evo"
            }
        });
        let mut store = AuditReportStore::new();
        let handle = store
            .insert(
                Some("sprot2503".to_owned()),
                Some(1),
                1,
                std::sync::Arc::from(serde_json::to_string(&doc).expect("serialize")),
            )
            .expect("register");

        let mut offset = 0usize;
        let mut seen_singles = 0usize;
        loop {
            let uri = format!("pvault://audit/@{handle}/dms?offset={offset}");
            let resp = read_audit_resource_payload(&mut store, &uri).expect("read dms page");
            let encoded = serde_json::to_string(&JsonRpcResponse {
                jsonrpc: "2.0".to_owned(),
                id: json!(1),
                result: Some(resp.clone()),
                error: None,
            })
            .expect("encode rpc");
            assert!(
                encoded.len() < crate::MAX_MCP_RESPONSE_BYTES,
                "dms resource frame {} B exceeded < 16,384 B ceiling",
                encoded.len()
            );
            let body: Value =
                serde_json::from_str(resp["contents"][0]["text"].as_str().expect("text"))
                    .expect("parse dms page");
            assert_eq!(body["total_single_count"], json!(80));
            seen_singles += body["dms_window"]["top_single_mutants"]
                .as_array()
                .expect("singles")
                .len();
            if body["has_more"].as_bool() == Some(true) {
                offset = usize::try_from(body["next_offset"].as_u64().expect("next_offset"))
                    .expect("usize");
            } else {
                break;
            }
        }
        assert_eq!(seen_singles, 80);
    }

    #[test]
    fn test_audit_retired_variants_and_post_crop_subpaths_fail_closed() {
        let doc = json!({
            "vault": "sprot2503",
            "chains": [{
                "chain_id": 1,
                "header": "C1",
                "evidence_coverage": { "homology": "none", "domains": "none", "structure_3d": "none" }
            }],
            "conflicts": [],
            "observations": [],
            "skipped": [
                {
                    "chain_id": 1,
                    "code": "SURFACE_3D_SKIPPED",
                    "reason": "No linked .p3d 3D structure resolved."
                }
            ]
        });
        let mut store = AuditReportStore::new();
        let handle = store
            .insert(
                Some("sprot2503".to_owned()),
                None,
                1,
                std::sync::Arc::from(serde_json::to_string(&doc).expect("serialize")),
            )
            .expect("register");

        for retired in ["variants", "post_crop", "issues"] {
            let uri = format!("pvault://audit/@{handle}/{retired}");
            let err = read_audit_resource_payload(&mut store, &uri)
                .expect_err("retired sub-path must fail closed");
            assert!(
                err.to_string().contains("Unknown audit resource sub-path"),
                "unexpected error for {retired}: {err}"
            );
        }
    }

    #[test]
    fn test_audit_findings_cross_bucket_pagination_kind_and_chain_filters() {
        let doc = json!({
            "vault": "sprot2503",
            "conflicts": [
                { "chain_id": 1, "code": "TM_IN_CYTOSOLIC", "category": "topology_and_intent", "message": "TM on chain 1" },
                { "chain_id": 2, "code": "DISULFIDE_IN_CYTOSOLIC", "category": "surface_and_disulfide", "message": "SS on chain 2" }
            ],
            "observations": [
                { "chain_id": 1, "code": "NATIVE_CYTOSOLIC_DISULFIDE", "category": "surface_and_disulfide", "message": "Native cytosolic disulfide on chain 1" }
            ],
            "skipped": [
                { "chain_id": 1, "code": "SURFACE_3D_SKIPPED", "reason": "No 3D on chain 1" },
                { "code": "MULTIMER_PAIRING_SKIPPED", "reason": "Complex-wide skip" }
            ]
        });
        let mut store = AuditReportStore::new();
        let handle = store
            .insert(
                Some("sprot2503".to_owned()),
                None,
                2,
                std::sync::Arc::from(serde_json::to_string(&doc).expect("serialize")),
            )
            .expect("register");

        // Unfiltered pagination (limit=2) walks conflicts -> observations -> skipped deterministically.
        let p1 = read_audit_resource_payload(
            &mut store,
            &format!("pvault://audit/@{handle}/findings?offset=0&limit=2"),
        )
        .expect("page 1");
        let j1: Value = serde_json::from_str(p1["contents"][0]["text"].as_str().expect("text"))
            .expect("parse j1");
        assert_eq!(j1["total_count"], json!(5));
        assert_eq!(j1["returned_count"], json!(2));
        assert_eq!(j1["has_more"], json!(true));
        assert_eq!(j1["next_offset"], json!(2));
        assert_eq!(j1["conflicts"].as_array().map(Vec::len), Some(2));
        assert!(j1.get("observations").is_none());
        assert!(j1.get("skipped").is_none());

        let p2 = read_audit_resource_payload(
            &mut store,
            &format!("pvault://audit/@{handle}/findings?offset=2&limit=2"),
        )
        .expect("page 2");
        let j2: Value = serde_json::from_str(p2["contents"][0]["text"].as_str().expect("text"))
            .expect("parse j2");
        assert_eq!(j2["returned_count"], json!(2));
        assert_eq!(j2["has_more"], json!(true));
        assert!(j2.get("conflicts").is_none());
        assert_eq!(j2["observations"].as_array().map(Vec::len), Some(1));
        assert_eq!(j2["skipped"].as_array().map(Vec::len), Some(1));

        let p3 = read_audit_resource_payload(
            &mut store,
            &format!("pvault://audit/@{handle}/diagnostics?offset=4&limit=2"),
        )
        .expect("page 3 via alias");
        let j3: Value = serde_json::from_str(p3["contents"][0]["text"].as_str().expect("text"))
            .expect("parse j3");
        assert_eq!(j3["returned_count"], json!(1));
        assert_eq!(j3["has_more"], json!(false));
        assert_eq!(j3["skipped"].as_array().map(Vec::len), Some(1));

        // ?kind=observation filter
        let obs = read_audit_resource_payload(
            &mut store,
            &format!("pvault://audit/@{handle}/findings?kind=observation"),
        )
        .expect("kind filter");
        let jobs: Value = serde_json::from_str(obs["contents"][0]["text"].as_str().expect("text"))
            .expect("parse jobs");
        assert_eq!(jobs["total_count"], json!(1));
        assert_eq!(jobs["observations"].as_array().map(Vec::len), Some(1));
        assert!(jobs.get("conflicts").is_none() && jobs.get("skipped").is_none());

        // ?chain_id=2 filter excludes chain 1 items while retaining chain-2 conflict + complex skipped
        let c2 = read_audit_resource_payload(
            &mut store,
            &format!("pvault://audit/@{handle}/findings?chain_id=2"),
        )
        .expect("chain filter");
        let jc2: Value = serde_json::from_str(c2["contents"][0]["text"].as_str().expect("text"))
            .expect("parse jc2");
        assert_eq!(jc2["total_count"], json!(2));
        assert_eq!(jc2["conflicts"].as_array().map(Vec::len), Some(1));
        assert_eq!(jc2["skipped"].as_array().map(Vec::len), Some(1));

        // Invalid ?kind= fails closed
        assert!(
            read_audit_resource_payload(
                &mut store,
                &format!("pvault://audit/@{handle}/findings?kind=warning"),
            )
            .is_err()
        );

        // Grouped skipped[] row with chain_ids: [1, 3] matches chains 1 & 3, excludes chain 2.
        let grouped = json!({
            "code": "COFACTOR_CHECK_SKIPPED",
            "chain_ids": [1, 3],
            "reason": "Chains #1, #3: apo template."
        });
        assert!(skipped_affects_chain_json(&grouped, 1));
        assert!(!skipped_affects_chain_json(&grouped, 2));
        assert!(skipped_affects_chain_json(&grouped, 3));
        let complex_wide = json!({
            "code": "HOST_COMPATIBILITY_SKIPPED",
            "reason": "host omitted."
        });
        assert!(skipped_affects_chain_json(&complex_wide, 2));
    }

    #[test]
    fn test_scientific_accuracy_guide_documents_all_effect_classes_and_retired_checks() {
        let guide = read_scientific_accuracy_guide();
        let serialized = serde_json::to_string(&guide).expect("serialize scientific guide");
        assert!(
            serialized.len() < MAX_MCP_CATALOG_RESOURCE_BYTES,
            "pvault://guides/scientific-accuracy exceeded {} B ceiling: {} B",
            MAX_MCP_CATALOG_RESOURCE_BYTES,
            serialized.len()
        );
        let coverage_and_effect = guide["interpretation_rules"]["coverage_and_effect"]
            .as_str()
            .expect("coverage_and_effect");
        for effect_class in [
            "destabilizing_3d",
            "active_site_disruption",
            "evolutionarily_intolerant",
            "msa_disfavored_unmodeled_3d",
            "discordant_msa_3d",
            "unmodeled_3d",
            "covalent_ptm_gap",
            "nearly_neutral",
            "msa_favored_unmodeled_3d",
            "favored_consensus_3d",
        ] {
            assert!(
                coverage_and_effect.contains(effect_class),
                "scientific-accuracy guide must document effect_class '{effect_class}': {coverage_and_effect}"
            );
        }
        let omitted = guide["interpretation_rules"]["intentionally_omitted"]
            .as_str()
            .expect("intentionally_omitted");
        for retired_note in [
            "N-glyc",
            "native SP",
            "missing-SP-in-secreted",
            "compartment-hint",
        ] {
            assert!(
                omitted.contains(retired_note),
                "scientific-accuracy guide intentionally_omitted must document '{retired_note}': {omitted}"
            );
        }
        assert!(
            !serialized.contains("(drugs dropped)"),
            "scientific-accuracy guide must not contain retired '(drugs dropped)' claim"
        );
        let cof_note = guide["construct_audit_caveats"]["cofactors_3d_vs_apo"]
            .as_str()
            .expect("cofactors_3d_vs_apo");
        for tier_str in [
            "prosthetic_or_vetted_metal",
            "catalytic_nucleotide_or_substrate",
            "small_molecule_or_inhibitor",
            "low_occupancy_or_unvetted_metal",
            "family_or_sequence_prior",
        ] {
            assert!(
                cof_note.contains(tier_str),
                "scientific-accuracy guide must document tier '{tier_str}': {cof_note}"
            );
        }
    }

    #[test]
    fn test_artifact_resource_rejects_audit_handle_with_actionable_audit_uri_hint() {
        let mut store = TextArtifactStore::new();
        for bad_uri in [
            "pvault://artifact/a_0002",
            "pvault://artifact/@a_0002",
            "pvault://artifact/a_0123456789abcdef?offset=0",
        ] {
            let err = read_artifact_resource_payload_with_policy(
                &mut store,
                AuditHandlePolicy::Enabled,
                bad_uri,
            )
            .expect_err("a_* handle on pvault://artifact/ must fail closed");
            let msg = err.to_string();
            assert!(
                msg.contains("pvault://audit/@a_")
                    && msg.contains("leaderboard,dms,findings,chain/1"),
                "expected actionable audit URI hint for '{bad_uri}', got: {msg}"
            );
        }
    }

    #[test]
    fn lane_g_resources_document_homolog_align_twilight_and_pfam_taxonomy_under_4096b() {
        let sci_raw = read_resource_payload("pvault://guides/scientific-accuracy").expect("sci");
        let sci_text = sci_raw["contents"][0]["text"].as_str().expect("sci text");
        assert!(
            sci_text.len() < MAX_MCP_CATALOG_RESOURCE_BYTES,
            "scientific-accuracy {} B >= {MAX_MCP_CATALOG_RESOURCE_BYTES}",
            sci_text.len()
        );
        let sci: serde_json::Value = serde_json::from_str(sci_text).expect("sci json");
        let h_note = sci["construct_audit_caveats"]["homolog_align"]
            .as_str()
            .expect("homolog_align caveat");
        assert!(
            h_note.contains("40%") && h_note.contains("structural_3di"),
            "scientific-accuracy must document ~40% ID homolog_align boundary & structural_3di referral: {h_note}"
        );

        let dsl_raw = read_resource_payload("pvault://schema/where-dsl").expect("where-dsl");
        let dsl_text = dsl_raw["contents"][0]["text"].as_str().expect("dsl text");
        assert!(
            dsl_text.len() < MAX_MCP_CATALOG_RESOURCE_BYTES,
            "where-dsl {} B >= {MAX_MCP_CATALOG_RESOURCE_BYTES}",
            dsl_text.len()
        );
        let dsl: serde_json::Value = serde_json::from_str(dsl_text).expect("dsl json");
        let tax_note = dsl["taxonomy_resolution"]
            .as_str()
            .expect("taxonomy_resolution note");
        assert!(
            tax_note.contains("pfam_a")
                && tax_note.contains("_9GAMM")
                && tax_note.contains("uniref30_2601"),
            "where-dsl must document pfam_a coarse mnemonic taxonomy vs uniref30_2601: {tax_note}"
        );
    }
}
