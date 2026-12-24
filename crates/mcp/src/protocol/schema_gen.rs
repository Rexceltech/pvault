//! Canonical Rust-as-IDL MCP `tools/list` JSON Schema compiler (`INV-SCHEMA-IDL-1`).
//!
//! Gated behind `--features schema` so default `pvault-mcp` and `pvault-cli`
//! runtime builds carry zero `schemars` dependency (`INV-SCHEMA-ZERO-RUNTIME-DEP-3`).

use super::{
    EvaluateConstructParams, InspectClusterParams, LookupAccessionParams, MaterializeMsaParams,
    McpTransportKind, Measure3dGeometryParams, OptimizeConstructParams, QueryParams,
    SearchHomologsParams, VaultOverviewParams, project_tools_payload_for_transport,
};
use schemars::{JsonSchema, SchemaGenerator};
use serde_json::{Map, Value, json};

/// Hard wire ceiling for minified `tools/list` JSON payload (`12 KiB`, strictly inside
/// `INV-5.1`'s `16,384 B` ceiling; `INV-PR2-MCP-12K-5`).
pub const MAX_MCP_TOOLS_LIST_BYTES: usize = 12_288;

pub use super::schema::{MAX_LEAN_HTTP_TOOLS_LIST_BYTES, MAX_LEAN_STDIO_TOOLS_LIST_BYTES};

fn read_only_annotations() -> Value {
    json!({
        "readOnlyHint": true,
        "destructiveHint": false,
        "idempotentHint": true,
        "openWorldHint": false
    })
}

fn is_null_schema(val: &Value) -> bool {
    val.as_object()
        .is_some_and(|m| m.get("type").and_then(Value::as_str) == Some("null") && m.len() <= 2)
}

fn unwrap_nullable(val: Value) -> Value {
    let Value::Object(mut map) = val else {
        return val;
    };
    let outer_desc = map.get("description").cloned();
    if let Some(Value::Array(types)) = map.get("type") {
        let non_null: Vec<Value> = types
            .iter()
            .filter(|t| t.as_str() != Some("null"))
            .cloned()
            .collect();
        if non_null.len() == 1 {
            map.insert("type".to_owned(), non_null[0].clone());
        }
    }
    for union_key in ["anyOf", "oneOf"] {
        let Some(Value::Array(variants)) = map.get(union_key) else {
            continue;
        };
        let non_null: Vec<Value> = variants
            .iter()
            .filter(|v| !is_null_schema(v))
            .cloned()
            .collect();
        if non_null.len() == 1 && variants.len() == 2 {
            let mut inner = non_null[0].clone();
            if let (Some(desc), Value::Object(inner_map)) = (outer_desc.clone(), &mut inner) {
                inner_map.insert("description".to_owned(), desc);
            }
            return unwrap_nullable(inner);
        }
        if non_null.len() < variants.len() && !non_null.is_empty() {
            map.insert(union_key.to_owned(), Value::Array(non_null));
        }
    }
    Value::Object(map)
}

fn compact_schema_node(
    val: Value,
    defs: &Map<String, Value>,
    depth: u8,
    keep_description: bool,
) -> anyhow::Result<Value> {
    anyhow::ensure!(depth <= 16, "MCP schema $ref recursion exceeded depth 16");
    let unwrapped = unwrap_nullable(val);
    let Value::Object(mut map) = unwrapped else {
        return Ok(unwrapped);
    };

    if !keep_description {
        map.remove("description");
    }

    if let Some(ref_str) = map.get("$ref").and_then(Value::as_str).map(str::to_owned) {
        let name = ref_str
            .strip_prefix("#/$defs/")
            .or_else(|| ref_str.strip_prefix("#/definitions/"))
            .ok_or_else(|| anyhow::anyhow!("Unsupported MCP schema $ref: {ref_str}"))?;
        let target = defs
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("Unresolved MCP schema $ref: {ref_str}"))?;
        let outer_desc = map.remove("description");
        let mut resolved = compact_schema_node(target, defs, depth + 1, false)?;
        if let (Some(desc), Value::Object(res_map)) = (outer_desc, &mut resolved) {
            res_map.insert("description".to_owned(), desc);
        }
        return Ok(resolved);
    }

    // Unwrap single-entry `allOf` wrappers emitted by schemars for `$ref` + description/default.
    if let Some(Value::Array(mut all_of)) = map.remove("allOf") {
        if all_of.len() == 1 {
            let outer_desc = map.remove("description");
            let mut inner = compact_schema_node(all_of.remove(0), defs, depth + 1, false)?;
            if let (Some(desc), Value::Object(inner_map)) = (outer_desc, &mut inner) {
                inner_map.insert("description".to_owned(), desc);
            }
            return Ok(inner);
        }
        let mut compacted = Vec::with_capacity(all_of.len());
        for item in all_of {
            compacted.push(compact_schema_node(item, defs, depth + 1, false)?);
        }
        map.insert("allOf".to_owned(), Value::Array(compacted));
    }

    for noise in [
        "$schema",
        "$defs",
        "definitions",
        "title",
        "format",
        "additionalProperties",
        "default",
        "minimum",
        "maximum",
    ] {
        map.remove(noise);
    }

    if let Some(Value::Object(props)) = map.remove("properties") {
        let mut compacted_props = Map::with_capacity(props.len());
        for (k, v) in props {
            compacted_props.insert(k, compact_schema_node(v, defs, depth + 1, true)?);
        }
        map.insert("properties".to_owned(), Value::Object(compacted_props));
    }
    if let Some(items) = map.remove("items") {
        let compacted_items = compact_schema_node(items, defs, depth + 1, false)?;
        // Omit verbose nested array/tuple `items` (e.g. `residue_pairs: Vec<[usize; 2]>`) and
        // redundant `include` enum items already stated in the field description when `minItems` is absent.
        let keep_items = map.contains_key("minItems")
            || map.contains_key("maxItems")
            || compacted_items
                .as_object()
                .is_some_and(|m| m.len() == 1 && m.get("type").and_then(Value::as_str).is_some());
        if keep_items {
            map.insert("items".to_owned(), compacted_items);
        }
    }
    map.remove("prefixItems");
    for key in ["oneOf", "anyOf"] {
        if let Some(Value::Array(variants)) = map.remove(key) {
            let mut compacted_variants = Vec::with_capacity(variants.len());
            for item in variants {
                compacted_variants.push(compact_schema_node(item, defs, depth + 1, false)?);
            }
            map.insert(key.to_owned(), Value::Array(compacted_variants));
        }
    }
    if let Some(Value::Array(req)) = map.get("required")
        && req.is_empty()
    {
        map.remove("required");
    }

    Ok(Value::Object(map))
}

fn compile_tool_schema<P: JsonSchema>(
    name: &str,
    title: &str,
    description: &str,
) -> anyhow::Result<Value> {
    let root = SchemaGenerator::default().into_root_schema_for::<P>();
    let mut root_val = serde_json::to_value(root)?;
    let defs = root_val
        .as_object_mut()
        .and_then(|obj| obj.remove("$defs"))
        .and_then(|v| match v {
            Value::Object(m) => Some(m),
            _ => None,
        })
        .unwrap_or_default();
    let input_schema = compact_schema_node(root_val, &defs, 0, false)?;
    Ok(json!({
        "name": name,
        "title": title,
        "description": description,
        "inputSchema": input_schema,
        "annotations": read_only_annotations(),
    }))
}

const _: () = assert!(MAX_LEAN_STDIO_TOOLS_LIST_BYTES <= MAX_MCP_TOOLS_LIST_BYTES);

/// Compiles the canonical lean `tools/list` payload directly from the 9 typed `*Params` structs.
pub fn build_mcp_tools_payload() -> anyhow::Result<Value> {
    let tools = vec![
        compile_tool_schema::<VaultOverviewParams>(
            "pvault_vault_overview",
            "Vault Overview",
            "List active protein vaults, groups, sequence/3D structure counts, loaded neural models (VEP/topology), and dataset provenance.",
        )?,
        compile_tool_schema::<LookupAccessionParams>(
            "pvault_lookup_accession",
            "Lookup Protein Accession",
            "Retrieve sequence, biophysics, Pfam domain architecture, motifs, and 3D availability by accession, stem, prefix, seq_id, or exact sequence.",
        )?,
        compile_tool_schema::<QueryParams>(
            "pvault_query",
            "Query Protein Vaults & Structures",
            "Filter sequence vaults or 3D structures with FROM/WHERE/GROUP BY/ORDER BY/SELECT (biophysics, taxonomy, Pfam, motifs, 3D metrics); mints @h_xxxx handles on sequence vaults.",
        )?,
        compile_tool_schema::<SearchHomologsParams>(
            "pvault_search_homologs",
            "Search Sequence & 3D Fold Homologs",
            "Search 1D sequence homologs (homolog_align) or 3D structural fold relatives (structural_3di across PDB/AFDB with TM-score and fold_probability); mints @h_xxxx on single-vault or joined 3Di hits.",
        )?,
        compile_tool_schema::<InspectClusterParams>(
            "pvault_inspect_cluster",
            "Inspect Cluster, Phylogeny & 3D Hotspots",
            "Compute cluster or cross-cluster (@h_xxxx) conservation, Neff, 3D surface hotspots, bound cofactors, Newick phylogeny, and LG ancestral sequence reconstruction (ASR) subclades.",
        )?,
        compile_tool_schema::<Measure3dGeometryParams>(
            "pvault_measure_3d_geometry",
            "Measure 3D Structure Geometry",
            "Measure canonical-frame C-alpha/C-beta residue distances, catalytic constellations, inter-chain heavy-atom contacts, surface geometry, and bound cofactor contacts on a 3D structure.",
        )?,
        compile_tool_schema::<MaterializeMsaParams>(
            "pvault_materialize_msa",
            "Materialize MSA or ColabFold Package",
            "Generate a filtered .a3m multiple sequence alignment (with optional max_id redundancy cap) from a cluster or @h_xxxx handle, or synthesize a paired/unpaired ColabFold multimer .tar.gz.",
        )?,
        compile_tool_schema::<EvaluateConstructParams>(
            "pvault_evaluate_construct",
            "Evaluate & Audit Protein Construct",
            "Run biophysical, PVTOPO05 topology/localization, 3D template, and PVVEP08 mutational fitness audits on WT/mutant constructs, rank 1..=128 variants (batch_leaderboard), scan DMS windows, or emit codon-optimized DNA.",
        )?,
        compile_tool_schema::<OptimizeConstructParams>(
            "pvault_optimize_construct",
            "Optimize Multi-Mutant Construct",
            "Propose diverse, epistatically optimal multi-mutant constructs using PVVEP08 Potts couplings with automatic functional-site locks and developability deltas.",
        )?,
    ];
    let payload = json!({ "tools": tools });
    let stdio_wire_len = serde_json::to_vec(&payload)?.len();
    anyhow::ensure!(
        stdio_wire_len < MAX_LEAN_STDIO_TOOLS_LIST_BYTES,
        "Compiled stdio MCP tools/list minified JSON ({stdio_wire_len} B) exceeds < {MAX_LEAN_STDIO_TOOLS_LIST_BYTES} B lean budget (INV-MCP-LEAN-OPINIONATED-SURFACE-1)"
    );
    let http_payload =
        project_tools_payload_for_transport(payload.clone(), McpTransportKind::RemoteHttp);
    let http_wire_len = serde_json::to_vec(&http_payload)?.len();
    anyhow::ensure!(
        http_wire_len < MAX_LEAN_HTTP_TOOLS_LIST_BYTES,
        "Compiled HTTP MCP tools/list minified JSON ({http_wire_len} B) exceeds < {MAX_LEAN_HTTP_TOOLS_LIST_BYTES} B lean budget (INV-MCP-LEAN-OPINIONATED-SURFACE-1)"
    );
    Ok(payload)
}

/// Renders the deterministic, pretty-printed `generated_tools_schema.json` artifact for `pvault-mcp`.
pub fn render_mcp_tools_schema_json() -> anyhow::Result<String> {
    let payload = build_mcp_tools_payload()?;
    let mut rendered = serde_json::to_string_pretty(&payload)?;
    rendered.push('\n');
    Ok(rendered)
}
