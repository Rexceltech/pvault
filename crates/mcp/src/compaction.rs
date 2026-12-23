//! Deterministic Three-Stage MCP Response Compaction & Paging Handoff (`pvault_mcp::compaction`).
//!
//! Enforces `INV-5.1` (`< MAX_MCP_RESPONSE_BYTES` = 16,384 UTF-8 bytes on all runtime JSON-RPC
//! frames) and `MAX_MCP_TOOLS_LIST_BYTES` (16,384 UTF-8 bytes on the static `tools/list` schema
//! discovery handshake) without discarding computed `ResultSetHandleId` references or scalar
//! summary telemetry.

use crate::protocol::JsonRpcResponse;
use serde_json::{Map, Value, json};

/// Hard upper bound on runtime MCP JSON-RPC responses for all standard tools (`< 16,384 B`, `INV-5.1`).
pub const MAX_MCP_RESPONSE_BYTES: usize = 16_384;

/// Inclusive inline cutoff for `pvault_evaluate_construct` (`<= 8,192 B` / 8 KiB,
/// `AUDIT-KI-12`, `INV-MCP-AUDIT-8K-COMPACT-3`).
pub const MAX_MCP_CONSTRUCT_AUDIT_BYTES: usize = 8_192;

/// Inclusive upper bound on `McpAuditExecutiveSummaryResponse` emitted when a construct audit
/// spills or `detail == "summary"` (`<= 6,144 B` / 6 KiB, `INV-MCP-AUDIT-8K-COMPACT-3`).
pub const MAX_MCP_AUDIT_SUMMARY_BYTES: usize = 6_144;

/// Inclusive upper bound on paginated `pvault://audit/@*/*` `resources/read` drill-down frames
/// (`<= 16,383 B`, strictly `< MAX_MCP_RESPONSE_BYTES`, `INV-5.1`).
pub const MAX_MCP_AUDIT_RESOURCE_BYTES: usize = MAX_MCP_RESPONSE_BYTES - 1;

/// Static schema discovery ceiling for `tools/list` (`16 KiB`, `INV-MCP-SURFACE-9`) so all 9 tools
/// carry explicit JSON Schema parameter types and self-contained usage descriptions.
pub const MAX_MCP_TOOLS_LIST_BYTES: usize = 16_384;

/// Ordered list of preview array keys eligible for progressive tail trimming in Stage B
/// (non-construct-audit tools only; `pvault_evaluate_construct` uses lossless `24 KiB` framing).
const TRIMMABLE_PREVIEW_ARRAY_KEYS: &[&str] = &[
    "records",
    "clusters",
    "top_hits",
    "hits",
    "matches",
    "constellation_alternatives",
    "constellation_matches",
    "domains",
    "most_conserved_columns",
    "top_tax_ids",
    "sample_members",
    "pair_distances",
    "interchain_contacts",
    "unresolved_spans",
    "polymer_gap_runs",
    "candidates",
    "functional_locks",
];

/// Closed ADT describing the envelope representation for a `tools/call` result.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ToolEnvelopeMode {
    /// Includes both `content[0].text` and `structuredContent` (Stage A fast path).
    DualContentAndStructured,
    /// Includes only `content[0].text` to avoid the 2x payload duplication tax (Stage B).
    TextContentOnly,
}

impl ToolEnvelopeMode {
    pub fn wrap_tool_payload(
        self,
        id: Value,
        tool_payload: &Value,
    ) -> anyhow::Result<JsonRpcResponse> {
        let text_json = serde_json::to_string(tool_payload)?;
        let result = match self {
            Self::DualContentAndStructured => json!({
                "content": [{
                    "type": "text",
                    "text": text_json
                }],
                "structuredContent": tool_payload,
                "isError": false
            }),
            Self::TextContentOnly => json!({
                "content": [{
                    "type": "text",
                    "text": text_json
                }],
                "isError": false
            }),
        };
        Ok(JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(result),
            error: None,
        })
    }
}

/// Fixed-capacity stack UTF-8 scratch buffer for allocation-free `LowerExp` (`{:e}`) float formatting.
struct StackFloatBuf {
    buf: [u8; 32],
    len: usize,
}

impl StackFloatBuf {
    #[inline]
    const fn new() -> Self {
        Self {
            buf: [0u8; 32],
            len: 0,
        }
    }

    #[inline]
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

impl core::fmt::Write for StackFloatBuf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        let next = self.len.saturating_add(bytes.len());
        if next > self.buf.len() {
            return Err(core::fmt::Error);
        }
        self.buf[self.len..next].copy_from_slice(bytes);
        self.len = next;
        Ok(())
    }
}

/// Eliminates IEEE-754 `f32 -> f64` widening tails (e.g. `6.380000114440918 -> 6.38`) in-place
/// across an MCP JSON payload using stack-buffered `LowerExp` (`{:e}`, strictly `<= 16 B` for all
/// finite `f32`) with `0 ULP` `f32` precision loss, while preserving genuine `f64` scientific
/// E-values and rounding `elapsed_ms` telemetry to 2 decimal places (`INV-MCP-F32-ROUNDTRIP-JSON-1`).
pub fn normalize_mcp_json_floats(val: &mut Value) {
    normalize_json_value_inner(val, None);
}

fn normalize_json_value_inner(val: &mut Value, key_name: Option<&str>) {
    match val {
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                normalize_json_value_inner(v, Some(k.as_str()));
            }
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                normalize_json_value_inner(item, None);
            }
        }
        Value::Number(num) => {
            if num.is_i64() || num.is_u64() {
                return;
            }
            let Some(x) = num.as_f64() else {
                return;
            };
            if !x.is_finite() {
                return;
            }
            if x == 0.0 {
                if let Some(clean) = serde_json::Number::from_f64(0.0) {
                    *num = clean;
                }
                return;
            }
            if key_name == Some("elapsed_ms") {
                let rounded = (x * 100.0).round() / 100.0;
                if let Some(clean) =
                    serde_json::Number::from_f64(if rounded == 0.0 { 0.0 } else { rounded })
                {
                    *num = clean;
                }
                return;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "exact round-trip check tests whether f64 came from widening an f32"
            )]
            let x32 = x as f32;
            if f64::from(x32).to_bits() == x.to_bits() {
                use core::fmt::Write as _;
                let mut buf = StackFloatBuf::new();
                if write!(&mut buf, "{x32:e}").is_ok()
                    && let Ok(clean_f64) = buf.as_str().parse::<f64>()
                    && let Some(clean_num) = serde_json::Number::from_f64(clean_f64)
                {
                    *num = clean_num;
                }
            }
        }
        _ => {}
    }
}

/// Packages a successful `tools/call` payload using the deterministic three-stage budget-fitting
/// pipeline (`Stage A -> Stage B -> Stage C`), guaranteeing the returned JSON-RPC string is
/// strictly `< MAX_MCP_RESPONSE_BYTES`.
pub fn fit_tool_call_response(id: Value, mut tool_payload: Value) -> anyhow::Result<String> {
    normalize_mcp_json_floats(&mut tool_payload);
    // Stage A: Dual-Envelope Fast Path (`content[0].text` + `structuredContent`).
    let dual_resp =
        ToolEnvelopeMode::DualContentAndStructured.wrap_tool_payload(id.clone(), &tool_payload)?;
    let dual_str = serde_json::to_string(&dual_resp)?;
    if dual_str.len() < MAX_MCP_RESPONSE_BYTES {
        return Ok(dual_str);
    }

    // Stage B.1: Deduplicate envelope (`content[0].text` only) before trimming any preview elements.
    let single_resp =
        ToolEnvelopeMode::TextContentOnly.wrap_tool_payload(id.clone(), &tool_payload)?;
    let single_str = serde_json::to_string(&single_resp)?;
    if single_str.len() < MAX_MCP_RESPONSE_BYTES {
        return Ok(single_str);
    }

    // Stage B.2: Progressive preview array trimming with paging continuation handoff.
    if let Some(fitted) = progressively_trim_tool_payload(&id, &mut tool_payload)? {
        return Ok(fitted);
    }

    // Stage C: Irreducible fallback sentinel.
    build_irreducible_truncated_response(id, single_str.len(), MAX_MCP_RESPONSE_BYTES)
}

/// Wraps a `tools/call` payload **losslessly** within an inclusive `<= max_bytes` frame budget
/// (`INV-MCP-AUDIT-24K-LOSSLESS-4`): tries `DualContentAndStructured` first, then `TextContentOnly`
/// to avoid the 2x envelope tax, and returns `Ok(None)` if it still exceeds `max_bytes` without
/// ever silently trimming fields or popping array elements.
pub fn wrap_lossless_tool_call_response(
    id: Value,
    mut tool_payload: Value,
    max_bytes: usize,
) -> anyhow::Result<Option<String>> {
    normalize_mcp_json_floats(&mut tool_payload);
    let dual_resp =
        ToolEnvelopeMode::DualContentAndStructured.wrap_tool_payload(id.clone(), &tool_payload)?;
    let dual_str = serde_json::to_string(&dual_resp)?;
    if dual_str.len() <= max_bytes {
        return Ok(Some(dual_str));
    }
    let single_resp = ToolEnvelopeMode::TextContentOnly.wrap_tool_payload(id, &tool_payload)?;
    let single_str = serde_json::to_string(&single_resp)?;
    if single_str.len() <= max_bytes {
        return Ok(Some(single_str));
    }
    Ok(None)
}

/// Enforces `< max_bytes` on a non-`tools/call` JSON-RPC response (`initialize`, `ping`, `tools/list`, or errors).
pub fn enforce_frame_budget(resp: JsonRpcResponse, max_bytes: usize) -> anyhow::Result<String> {
    let serialized = serde_json::to_string(&resp)?;
    if serialized.len() < max_bytes {
        return Ok(serialized);
    }
    build_irreducible_truncated_response(resp.id, serialized.len(), max_bytes)
}

/// Enforces an inclusive `<= max_bytes` frame budget (used for `pvault://audit/*` `resources/read`
/// under `MAX_MCP_CONSTRUCT_AUDIT_BYTES = 24,576 B`).
pub fn enforce_inclusive_frame_budget(
    resp: JsonRpcResponse,
    max_bytes: usize,
) -> anyhow::Result<String> {
    let serialized = serde_json::to_string(&resp)?;
    if serialized.len() <= max_bytes {
        return Ok(serialized);
    }
    build_irreducible_truncated_response(resp.id, serialized.len(), max_bytes)
}

fn progressively_trim_tool_payload(
    id: &Value,
    tool_payload: &mut Value,
) -> anyhow::Result<Option<String>> {
    let base_offset = tool_payload
        .get("offset")
        .and_then(Value::as_u64)
        .unwrap_or(0);

    while let Some((target_key, new_len)) = pop_one_from_largest_preview_array(tool_payload) {
        stamp_paging_continuation(tool_payload, target_key, new_len, base_offset);

        let candidate_resp =
            ToolEnvelopeMode::TextContentOnly.wrap_tool_payload(id.clone(), tool_payload)?;
        let candidate_str = serde_json::to_string(&candidate_resp)?;
        if candidate_str.len() < MAX_MCP_RESPONSE_BYTES {
            return Ok(Some(candidate_str));
        }
    }
    Ok(None)
}

const NESTED_TRIMMABLE_PREVIEW_ARRAYS: &[(&str, &str)] = &[
    ("spatial_conservation", "top_surface_hotspots"),
    ("spatial_conservation", "disulfide_pairs"),
    ("spatial_conservation", "exposed_free_cysteines"),
    ("spatial_conservation", "ambiguous_cryoem_disulfide_pairs"),
    ("surface_geometry", "disulfide_pairs"),
    ("surface_geometry", "exposed_free_cysteines"),
    ("surface_geometry", "ambiguous_cryoem_disulfide_pairs"),
    ("epistasis", "top_couplings"),
];

#[derive(Copy, Clone)]
enum TrimmableArrayTarget {
    TopLevel(&'static str),
    Nested(&'static str, &'static str),
}

fn pop_one_from_largest_preview_array(tool_payload: &mut Value) -> Option<(&'static str, usize)> {
    let obj = tool_payload.as_object_mut()?;
    let mut best_target: Option<TrimmableArrayTarget> = None;
    let mut best_len: usize = 0;

    for &key in TRIMMABLE_PREVIEW_ARRAY_KEYS {
        if let Some(arr_len) = obj.get(key).and_then(Value::as_array).map(Vec::len)
            && arr_len > best_len
        {
            best_len = arr_len;
            best_target = Some(TrimmableArrayTarget::TopLevel(key));
        }
    }

    for &(parent_key, child_key) in NESTED_TRIMMABLE_PREVIEW_ARRAYS {
        if let Some(arr_len) = obj
            .get(parent_key)
            .and_then(Value::as_object)
            .and_then(|p| p.get(child_key))
            .and_then(Value::as_array)
            .map(Vec::len)
            && arr_len > best_len
        {
            best_len = arr_len;
            best_target = Some(TrimmableArrayTarget::Nested(parent_key, child_key));
        }
    }

    let is_paginated_structures = obj.contains_key("matched_chain_count");
    if is_paginated_structures
        && let Some(arr_len) = obj.get("chains").and_then(Value::as_array).map(Vec::len)
        && arr_len > best_len
    {
        best_target = Some(TrimmableArrayTarget::TopLevel("chains"));
    }

    match best_target? {
        TrimmableArrayTarget::TopLevel(key) => {
            if key == "polymer_gap_runs" && !obj.contains_key("polymer_gap_run_count") {
                let n = obj
                    .get("polymer_gap_runs")
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                obj.insert("polymer_gap_run_count".to_owned(), json!(n));
            }
            if key == "unresolved_spans" && !obj.contains_key("unresolved_span_count") {
                let n = obj
                    .get("unresolved_spans")
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                obj.insert("unresolved_span_count".to_owned(), json!(n));
            }
            if key == "interchain_contacts" {
                if !obj.contains_key("total_interchain_contacts") {
                    let n = obj
                        .get("interchain_contacts")
                        .and_then(Value::as_array)
                        .map_or(0, Vec::len);
                    obj.insert("total_interchain_contacts".to_owned(), json!(n));
                }
                obj.insert(
                    "interchain_contacts_truncated".to_owned(),
                    Value::Bool(true),
                );
            }
            let arr = obj.get_mut(key).and_then(Value::as_array_mut)?;
            arr.pop();
            Some((key, arr.len()))
        }
        TrimmableArrayTarget::Nested(parent_key, child_key) => {
            let arr = obj
                .get_mut(parent_key)
                .and_then(Value::as_object_mut)
                .and_then(|p| p.get_mut(child_key))
                .and_then(Value::as_array_mut)?;
            arr.pop();
            Some((child_key, arr.len()))
        }
    }
}

fn stamp_paging_continuation(
    tool_payload: &mut Value,
    trimmed_key: &'static str,
    remaining_len: usize,
    base_offset: u64,
) {
    let Some(obj) = tool_payload.as_object_mut() else {
        return;
    };
    obj.insert("preview_truncated".to_owned(), Value::Bool(true));
    if trimmed_key == "records"
        || trimmed_key == "clusters"
        || (trimmed_key == "chains" && obj.contains_key("matched_chain_count"))
    {
        insert_paging_window_fields(obj, remaining_len, base_offset);
    } else if matches!(trimmed_key, "top_hits" | "matches" | "domains") {
        obj.insert("returned_count".to_owned(), json!(remaining_len));
        obj.insert("truncated".to_owned(), Value::Bool(true));
    }
}

fn insert_paging_window_fields(
    obj: &mut Map<String, Value>,
    remaining_len: usize,
    base_offset: u64,
) {
    let remaining_u64 = u64::try_from(remaining_len).unwrap_or(0);
    obj.insert("returned_count".to_owned(), json!(remaining_len));
    if remaining_len > 0 {
        obj.insert("has_more".to_owned(), Value::Bool(true));
        obj.insert(
            "next_offset".to_owned(),
            json!(base_offset.saturating_add(remaining_u64)),
        );
    } else {
        obj.insert("has_more".to_owned(), Value::Bool(false));
        obj.insert("truncated".to_owned(), Value::Bool(true));
        obj.remove("next_offset");
    }
}

fn build_irreducible_truncated_response(
    id: Value,
    original_bytes: usize,
    max_bytes: usize,
) -> anyhow::Result<String> {
    let truncated_resp = JsonRpcResponse {
        jsonrpc: "2.0".to_string(),
        id,
        result: Some(json!({
            "content": [{
                "type": "text",
                "text": format!(
                    "Response payload ({original_bytes} bytes) exceeded MAX_MCP_RESPONSE_BYTES ({max_bytes}); use a narrower limit or pvault_materialize_msa."
                )
            }],
            "structuredContent": {
                "truncated": true,
                "original_bytes": original_bytes,
                "max_bytes": max_bytes
            },
            "isError": false
        })),
        error: None,
    };
    Ok(serde_json::to_string(&truncated_resp)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_b2_trims_fragmented_polymer_gap_runs_preserving_scalar_geometry() {
        let gap_runs: Vec<Value> = (1..=520u16)
            .map(|k| json!({ "atom_idx": k * 2, "missing_residues": 3 }))
            .collect();
        let payload = json!({
            "chain_id": 42,
            "accession": "1FRAG_A",
            "canonical_span": { "start": 10, "end": 329 },
            "residue_count": 320,
            "rmsd": 0.412,
            "tm_score": 0.9412,
            "global_lddt": 0.9185,
            "polymer_gap_runs": gap_runs,
        });
        let fitted = fit_tool_call_response(json!(7), payload).expect("compaction succeeds");
        assert!(
            fitted.len() < MAX_MCP_RESPONSE_BYTES,
            "fitted MCP frame {} bytes must be < {MAX_MCP_RESPONSE_BYTES}",
            fitted.len()
        );
        let outer: Value = serde_json::from_str(&fitted).expect("valid JSON-RPC");
        let inner_text = outer["result"]["content"][0]["text"]
            .as_str()
            .expect("Stage B text envelope");
        let inner: Value = serde_json::from_str(inner_text).expect("valid inner JSON");
        assert_eq!(inner["preview_truncated"], json!(true));
        assert_eq!(inner["polymer_gap_run_count"], json!(520));
        assert_eq!(inner["tm_score"], json!(0.9412));
        assert_eq!(inner["global_lddt"], json!(0.9185));
        assert_eq!(inner["rmsd"], json!(0.412));
        let retained = inner["polymer_gap_runs"]
            .as_array()
            .expect("retained gap runs array")
            .len();
        assert!(retained > 0 && retained < 520);
    }

    #[test]
    fn stage_b2_trims_fragmented_unresolved_spans_and_preserves_artifact_uri() {
        let gap_runs: Vec<Value> = (1..=450u16)
            .map(|k| json!({ "atom_idx": k * 2, "missing_residues": 3 }))
            .collect();
        let unresolved: Vec<Value> = (1..=450u16)
            .map(|k| {
                let s = k * 5;
                json!({ "start_1based": s, "end_1based": s + 2, "missing_len": 3 })
            })
            .collect();
        let payload = json!({
            "seq_id": 42,
            "accession": "1FRAG_A",
            "seq_len": 900,
            "partner_accession": "1FRAG_B",
            "interface_cutoff_a": 4.5,
            "total_interchain_contacts": 80,
            "interchain_contacts_truncated": true,
            "interchain_contacts_artifact_uri": "pvault://artifact/r_0001?offset=0&limit=12000",
            "polymer_gap_runs": gap_runs,
            "unresolved_spans": unresolved,
        });
        let fitted = fit_tool_call_response(json!(9), payload).expect("compaction succeeds");
        assert!(
            fitted.len() < MAX_MCP_RESPONSE_BYTES,
            "fitted MCP frame {} bytes must be < {MAX_MCP_RESPONSE_BYTES}",
            fitted.len()
        );
        let outer: Value = serde_json::from_str(&fitted).expect("valid JSON-RPC");
        let inner_text = outer["result"]["content"][0]["text"]
            .as_str()
            .expect("Stage B text envelope");
        let inner: Value = serde_json::from_str(inner_text).expect("valid inner JSON");
        assert_eq!(inner["polymer_gap_run_count"], json!(450));
        assert_eq!(inner["unresolved_span_count"], json!(450));
        assert_eq!(
            inner["interchain_contacts_artifact_uri"],
            json!("pvault://artifact/r_0001?offset=0&limit=12000")
        );
        assert_eq!(inner["total_interchain_contacts"], json!(80));
        assert!(
            inner.get("truncated_reason").is_none(),
            "must NOT collapse into Stage C"
        );
    }

    #[test]
    fn stage_b2_zero_records_clears_next_offset_and_non_paged_arrays_omit_next_offset() {
        // 1. Single oversized record trimmed down to 0 must NOT emit infinite-loop next_offset == base_offset
        let huge_seq = "A".repeat(MAX_MCP_RESPONSE_BYTES + 256);
        let records_payload = json!({
            "handle_id": "h_0001",
            "offset": 12,
            "limit": 1,
            "returned_count": 1,
            "has_more": true,
            "next_offset": 13,
            "records": [{ "seq_id": 1, "sequence": huge_seq }],
        });
        let fitted_rec = fit_tool_call_response(json!(11), records_payload).expect("compacts");
        assert!(fitted_rec.len() < MAX_MCP_RESPONSE_BYTES);
        let outer_rec: Value = serde_json::from_str(&fitted_rec).expect("valid JSON-RPC");
        let inner_rec: Value = serde_json::from_str(
            outer_rec["result"]["content"][0]["text"]
                .as_str()
                .expect("text"),
        )
        .expect("inner JSON");
        assert_eq!(inner_rec["returned_count"], json!(0));
        assert_eq!(inner_rec["has_more"], json!(false));
        assert_eq!(inner_rec["truncated"], json!(true));
        assert_eq!(inner_rec["preview_truncated"], json!(true));
        assert!(inner_rec.get("next_offset").is_none());

        // 2. Trimming non-offset-paged `matches` sets truncated=true without fabricating has_more/next_offset
        let matches: Vec<Value> = (0..12)
            .map(|i| json!({ "seq_id": i + 1, "accession": format!("ACC_{i}"), "sequence": "M".repeat(2000) }))
            .collect();
        let lookup_payload = json!({
            "handle_id": "h_0002",
            "matched_count": 12,
            "returned_count": 12,
            "matches": matches,
        });
        let fitted_lk = fit_tool_call_response(json!(12), lookup_payload).expect("compacts");
        assert!(fitted_lk.len() < MAX_MCP_RESPONSE_BYTES);
        let outer_lk: Value = serde_json::from_str(&fitted_lk).expect("valid JSON-RPC");
        let inner_lk: Value = serde_json::from_str(
            outer_lk["result"]["content"][0]["text"]
                .as_str()
                .expect("text"),
        )
        .expect("inner JSON");
        assert_eq!(inner_lk["preview_truncated"], json!(true));
        assert_eq!(inner_lk["truncated"], json!(true));
        let lk_ret = inner_lk["returned_count"].as_u64().expect("returned_count");
        assert!(lk_ret > 0 && lk_ret < 12);
        assert!(inner_lk.get("has_more").is_none());
        assert!(inner_lk.get("next_offset").is_none());
    }

    #[test]
    fn rca10a_float_normalization_eliminates_f32_tails_preserves_f64_and_rounds_elapsed_ms() {
        let mut payload = json!({
            "pi": f64::from(6.38_f32),
            "subnormal_neg": f64::from(-f32::from_bits(1)),
            "min_f32": f64::from(-f32::MAX),
            "max_f32": f64::from(f32::MAX),
            "evalue_f64": 1.2e-45_f64,
            "elapsed_ms": 12.345_678_9_f64,
            "nested": {
                "elapsed_ms": -0.000_1_f64,
                "scores": [f64::from(0.85_f32), f64::from(-1.23_f32)]
            }
        });
        normalize_mcp_json_floats(&mut payload);

        let serialized = serde_json::to_string(&payload).expect("serialize normalized JSON");
        assert!(
            serialized.contains(r#""pi":6.38,"#) || serialized.contains(r#""pi":6.38}"#),
            "6.38_f32 must serialize cleanly without widening tail: {serialized}"
        );
        assert!(
            !serialized.contains("6.380000"),
            "IEEE-754 widening tail must be eliminated: {serialized}"
        );
        assert_eq!(payload["elapsed_ms"].as_f64(), Some(12.35));
        assert_eq!(payload["nested"]["elapsed_ms"].as_f64(), Some(0.0));
        assert_eq!(
            payload["evalue_f64"].as_f64(),
            Some(1.2e-45_f64),
            "True f64 E-values must not be truncated to f32"
        );

        // Verify 0-ULP bit-exact f32 round-trip for extreme finite f32 values.
        for (key, orig) in [
            ("pi", 6.38_f32),
            ("subnormal_neg", -f32::from_bits(1)),
            ("min_f32", -f32::MAX),
            ("max_f32", f32::MAX),
        ] {
            let v = payload[key].as_f64().expect("normalized f64");
            #[expect(
                clippy::cast_possible_truncation,
                reason = "test checks exact round-trip back to f32"
            )]
            let rt = v as f32;
            assert_eq!(
                rt.to_bits(),
                orig.to_bits(),
                "0-ULP f32 round-trip violated for {key}"
            );
        }
    }

    #[test]
    fn stage_b2_discriminates_paginated_structures_chains_from_construct_audit_chains() {
        // 1. Paginated FROM structures payload (`matched_chain_count` present) trims `chains`
        //    progressively and stamps paging continuation fields without spurious `chain_count`.
        let big_desc = "X".repeat(1_600);
        let chains: Vec<Value> = (0..16u32)
            .map(|i| json!({ "chain_id": i, "accession": format!("1ABC_{i}"), "description": big_desc }))
            .collect();
        let struct_payload = json!({
            "kind": "structures",
            "target": "structures",
            "query": "FROM structures LIMIT 16",
            "handle_id": Value::Null,
            "matched_chain_count": 500,
            "offset": 10,
            "limit": 16,
            "returned_count": 16,
            "sort": "seq_id_asc",
            "has_more": true,
            "chains": chains,
        });
        let raw_frame = fit_tool_call_response(json!(7), struct_payload).expect("fit structures");
        assert!(raw_frame.len() < MAX_MCP_RESPONSE_BYTES);
        let frame: Value = serde_json::from_str(&raw_frame).expect("parse frame");
        let text = frame["result"]["content"][0]["text"]
            .as_str()
            .expect("content text");
        let inner: Value = serde_json::from_str(text).expect("parse inner payload");
        assert_eq!(inner["matched_chain_count"].as_u64(), Some(500));
        let rem = inner["chains"].as_array().expect("chains array").len();
        assert!(rem > 0 && rem < 16, "expected partial tail-trim, got {rem}");
        assert_eq!(inner["returned_count"].as_u64(), Some(rem as u64));
        assert_eq!(inner["has_more"].as_bool(), Some(true));
        assert_eq!(inner["next_offset"].as_u64(), Some(10 + rem as u64));
        assert!(inner.get("chain_count").is_none());

        // 2. Construct Audit uses `wrap_lossless_tool_call_response` (`INV-MCP-AUDIT-24K-LOSSLESS-4`):
        //    returns untouched frame when `<= MAX_MCP_CONSTRUCT_AUDIT_BYTES` and `None` (zero silent
        //    trimming!) when oversized so `construct_wire.rs` spills to Executive Summary + handle.
        let violations: Vec<Value> = (0..40u32)
            .map(|i| json!({ "code": format!("V{i}"), "detail": "Y".repeat(320) }))
            .collect();
        let oversized_audit = json!({
            "status": "warning",
            "chains": [
                { "chain_id": 1, "violations": violations.clone() },
                { "chain_id": 2, "violations": violations }
            ]
        });
        assert!(
            wrap_lossless_tool_call_response(
                json!(8),
                oversized_audit,
                MAX_MCP_CONSTRUCT_AUDIT_BYTES
            )
            .expect("wrap lossless")
            .is_none(),
            "Oversized audit > 24 KiB must return None instead of silently trimming violations"
        );
        let small_audit = json!({
            "status": "pass",
            "chains": [{ "chain_id": 1, "header": "WT", "seq_len": 120, "status": "pass" }]
        });
        let small_frame = wrap_lossless_tool_call_response(
            json!(9),
            small_audit.clone(),
            MAX_MCP_CONSTRUCT_AUDIT_BYTES,
        )
        .expect("wrap small")
        .expect("small audit fits untouched <= 24 KiB");
        assert!(small_frame.len() <= MAX_MCP_CONSTRUCT_AUDIT_BYTES);
        let small_parsed: Value = serde_json::from_str(&small_frame).expect("parse small frame");
        assert_eq!(small_parsed["result"]["structuredContent"], small_audit);
    }

    #[test]
    fn stage_b2_trims_grouped_clusters_array_and_handles_zero_cluster_clearance() {
        let big_desc = "C".repeat(1_800);
        let clusters: Vec<Value> = (0..16u32)
            .map(|i| {
                json!({
                    "cluster_id": i,
                    "family_name": format!("PF{i:05}"),
                    "centroid_description": big_desc
                })
            })
            .collect();
        let payload = json!({
            "kind": "clusters",
            "vault": "pfam_a",
            "handle_id": "h_0007",
            "matched_cluster_count": 400,
            "offset": 4,
            "limit": 16,
            "returned_count": 16,
            "has_more": true,
            "clusters": clusters,
        });
        let raw_frame = fit_tool_call_response(json!(15), payload).expect("fit clusters");
        assert!(raw_frame.len() < MAX_MCP_RESPONSE_BYTES);
        let frame: Value = serde_json::from_str(&raw_frame).expect("parse frame");
        let inner: Value = serde_json::from_str(
            frame["result"]["content"][0]["text"]
                .as_str()
                .expect("content text"),
        )
        .expect("parse inner payload");
        let rem = inner["clusters"].as_array().expect("clusters array").len();
        assert!(rem > 0 && rem < 16);
        assert_eq!(inner["returned_count"].as_u64(), Some(rem as u64));
        assert_eq!(inner["has_more"].as_bool(), Some(true));
        assert_eq!(inner["next_offset"].as_u64(), Some(4 + rem as u64));

        // Oversized single cluster trims to 0 and clears next_offset
        let huge_cluster = json!({
            "kind": "clusters",
            "vault": "pfam_a",
            "handle_id": "h_0008",
            "offset": 9,
            "limit": 1,
            "returned_count": 1,
            "has_more": true,
            "next_offset": 10,
            "clusters": [{ "cluster_id": 1, "centroid_description": "D".repeat(MAX_MCP_RESPONSE_BYTES + 128) }]
        });
        let raw_zero = fit_tool_call_response(json!(16), huge_cluster).expect("fit zero cluster");
        assert!(raw_zero.len() < MAX_MCP_RESPONSE_BYTES);
        let frame_zero: Value = serde_json::from_str(&raw_zero).expect("parse frame");
        let inner_zero: Value = serde_json::from_str(
            frame_zero["result"]["content"][0]["text"]
                .as_str()
                .expect("text"),
        )
        .expect("inner");
        assert_eq!(inner_zero["returned_count"].as_u64(), Some(0));
        assert_eq!(inner_zero["has_more"].as_bool(), Some(false));
        assert_eq!(inner_zero["truncated"].as_bool(), Some(true));
        assert!(inner_zero.get("next_offset").is_none());
    }
}
