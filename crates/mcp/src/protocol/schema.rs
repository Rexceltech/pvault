//! Static JSON Schema Definitions for the 8 Consolidated `pvault_*` MCP Tools.

use serde_json::{Value, json};

fn schema_vault_overview() -> Value {
    json!({
        "name": "pvault_vault_overview",
        "description": "Vault entity_kind, counts, default_vault, registered_vaults, vault_groups.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault." },
                "include": { "type": "array", "description": "'sections','provenance'." }
            }
        }
    })
}

fn schema_lookup_accession() -> Value {
    json!({
        "name": "pvault_lookup_accession",
        "description": "Lookup records (seq, termini, aligned_span) by accession, stem, prefix, seq_id, seq_hash, or domain_architecture.",
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "vault": { "type": "string", "description": "Vault, 'all', or 'v1,v2'." },
                "query": { "type": "string", "description": "Accession, stem, prefix, seq_id, or seq." },
                "mode": {
                    "type": "string",
                    "enum": ["exact", "prefix", "stem", "seq_id", "seq_hash", "domain_architecture"],
                    "description": "Mode (default 'exact')."
                },
                "limit": { "type": "integer", "description": "Max (default 5)." },
                "include": { "type": "array", "description": "'cluster_delta','biophysics','motifs'." },
                "output_path": { "type": "string", "description": "Export .tsv/.jsonl/.fasta." }
            }
        }
    })
}

fn schema_query() -> Value {
    json!({
        "name": "pvault_query",
        "description": "Declarative query over .pvault, UNIONs, GROUP BY cluster, and .p3d structures; mints ResultSetHandleId.",
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "query": { "type": "string", "description": "FROM <vault|v1 UNION v2|structures> [WHERE ...] [GROUP BY cluster] [ORDER BY ...] [LIMIT ...] [OFFSET ...] [PRECISION QUANTIZED|EXACT] [SELECT ...]." },
                "explain": { "type": "boolean", "description": "Plan only (omits rows and handle_id)." },
                "histograms": { "type": "boolean", "description": "Include histograms (default false)." },
                "output_path": { "type": "string", "description": "Export .tsv/.jsonl/.fasta (<=5000)." }
            }
        }
    })
}

fn schema_search_homologs() -> Value {
    json!({
        "name": "pvault_search_homologs",
        "description": "1D sequence or 3Di structural homolog search returning ResultSetHandleId and top hits.",
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "vault": { "type": "string", "description": "Vault, group, 'all', or 'v1,v2'." },
                "query": { "type": "string", "description": "1D seq, 3Di acc/seq, or .pdb/.cif." },
                "mode": {
                    "type": "string",
                    "enum": ["homolog_align", "structural_3di"],
                    "description": "Mode."
                },
                "where": { "type": "string", "description": "WHERE or @h_xxxx." },
                "min_pct_id": { "type": "integer", "description": "Min 1D %id." },
                "min_pct_id_3di": { "type": "integer", "description": "Min 3Di %id." },
                "min_cov": { "type": "integer", "description": "Min %cov." },
                "max_e_value": { "type": "number", "description": "Max E-value." },
                "dedup_by_protein": { "type": "boolean", "description": "Dedup chains (3Di)." },
                "comp_bias": {
                    "type": "string",
                    "enum": ["local_sliding_window", "none"],
                    "description": "Bias."
                },
                "scoring_mode": {
                    "type": "string",
                    "enum": ["blosum62", "entropy_weighted"],
                    "description": "Matrix."
                },
                "two_pass": { "type": "boolean", "description": "Two-pass." },
                "limit": { "type": "integer", "description": "Max (1..=32)." },
                "sort": { "type": "string", "description": "1D: score|pct_id|cov|members_desc; 3Di: structural_score|tm_score|lddt|bit_score_desc|evalue_asc." },
                "include": { "type": "array", "description": "'sequence','description'." },
                "output_path": { "type": "string", "description": "Export .tsv/.jsonl/.fasta." }
            }
        }
    })
}

fn schema_inspect_cluster() -> Value {
    json!({
        "name": "pvault_inspect_cluster",
        "description": "Cluster conservation, Neff, foldability, 3D hotspots, subclade slicing & ASR.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault." },
                "cluster_id": { "type": "integer", "description": "cluster_id." },
                "family_name": { "type": "string", "description": "Family." },
                "where": { "type": "string", "description": "WHERE or @h_xxxx." },
                "slice_subclade": { "type": "boolean", "description": "Tree+ASR+handle." },
                "node_id": { "type": "integer", "description": "Tree node_id." },
                "algorithm": {
                    "type": "string",
                    "enum": ["nj", "upgma"],
                    "description": "Tree algo."
                },
                "asr_model": {
                    "type": "string",
                    "enum": ["blosum62", "jukes-cantor"],
                    "description": "ASR."
                },
                "sdp_rules": { "type": "string", "description": "SDP e.g. '42=C,88=H'." },
                "max_leaves": { "type": "integer", "description": "Max leaves (64)." },
                "output_path": { "type": "string", "description": "Export .json/.nwk/.fasta." }
            }
        }
    })
}

fn schema_measure_3d_geometry() -> Value {
    json!({
        "name": "pvault_measure_3d_geometry",
        "description": "3D Ca/Cb distances, lDDT/TM-score, constellation check, or PDB export.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault." },
                "seq_id": { "type": "integer", "description": "seq_id (or accession)." },
                "accession": { "type": "string", "description": "Accession (or seq_id)." },
                "residue_pairs": { "type": "array", "description": "<=16 [r1,r2] pairs." },
                "constellation": { "type": "string", "description": "Constellation (Cβ–Cβ Å, ':ca')." },
                "export_pdb": { "type": "boolean", "description": "Export PDB." },
                "output_pdb_path": { "type": "string", "description": "PDB path." },
                "state_idx": { "type": "integer", "description": "0-based state." }
            }
        }
    })
}

fn schema_materialize_msa() -> Value {
    json!({
        "name": "pvault_materialize_msa",
        "description": "Materialize .a3m MSA or ColabFold multimer .tar.gz bundle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault/group." },
                "handle_id_or_cluster_id": { "type": "string", "description": "Handle, cluster_id, or family." },
                "fasta_query": { "type": "string", "description": "FASTA for bundle." },
                "output_path": { "type": "string", "description": "Path (.a3m/.tar.gz)." },
                "max_sequences": { "type": "integer", "description": "Max seqs." },
                "where": { "type": "string", "description": "WHERE (pct_id/cov to cluster centroid)." },
                "col_start": { "type": "integer", "description": "0-based col." },
                "col_count": { "type": "integer", "description": "Col count." },
                "query_seq": { "type": "string", "description": "Projected query." },
                "header_format": {
                    "type": "string",
                    "enum": ["seq_id", "accession"],
                    "description": "Header."
                },
                "subsampling": { "type": "string", "description": "'top_identity'|'hhfilter'|'afcluster'." },
                "sdp_rules": { "type": "string", "description": "SDP e.g. '42=C,88=H'." },
                "mode": {
                    "type": "string",
                    "enum": ["all", "unpaired", "paired"],
                    "description": "MSA mode."
                },
                "pairing_strategy": {
                    "type": "string",
                    "enum": ["greedy", "best", "operon"],
                    "description": "Pairing."
                }
            }
        }
    })
}

fn schema_evaluate_construct() -> Value {
    json!({
        "name": "pvault_evaluate_construct",
        "description": "Audit monomer/multimer constructs, ΔE fitness, batch ranking, & DMS/epistasis.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault." },
                "cluster_id": { "type": "integer", "description": "cluster_id." },
                "family_name": { "type": "string", "description": "Family." },
                "construct_seq": { "type": "string", "description": "Seq/FASTA." },
                "fasta_query": { "type": "string", "description": "Monomer/multimer FASTA." },
                "pairing_strategy": { "type": "string", "enum": ["greedy", "best", "operon"], "description": "Pairing." },
                "construct_seqs": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 128, "description": "1..=128 batch seqs." },
                "scan_mutagenesis_span": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": { "start": { "type": "integer" }, "end": { "type": "integer" } },
                            "required": ["start", "end"]
                        },
                        {
                            "type": "array",
                            "items": { "type": "integer" },
                            "minItems": 2,
                            "maxItems": 2
                        }
                    ],
                    "description": "1-based {start,end} or [start,end] (<=64)."
                },
                "output_path": { "type": "string", "description": "Report JSON path." },
                "where": { "type": "string", "description": "WHERE or @h_xxxx." },
                "include_epistasis": { "type": "boolean", "description": "MI_APC couplings." },
                "include_rescue": { "type": "boolean", "description": "PROSS/SERp rescue." },
                "intent": { "type": "string", "enum": ["cytosolic", "secreted", "membrane"], "description": "Compartment." },
                "max_active_cols": { "type": "integer", "description": "Cols (2..=64)." },
                "top_k": { "type": "integer", "description": "Top-k (1..=64)." }
            }
        }
    })
}

fn with_read_only_annotations(mut tool: Value) -> Value {
    if let Some(obj) = tool.as_object_mut() {
        obj.insert(
            "annotations".to_owned(),
            json!({
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            }),
        );
    }
    tool
}

/// Returns the static MCP `tools/list` schema payload for all 8 `pvault_*` tools (`< 8,192 B`).
#[must_use]
pub fn list_tools_payload() -> Value {
    json!({
        "tools": [
            with_read_only_annotations(schema_vault_overview()),
            with_read_only_annotations(schema_lookup_accession()),
            with_read_only_annotations(schema_query()),
            with_read_only_annotations(schema_search_homologs()),
            with_read_only_annotations(schema_inspect_cluster()),
            with_read_only_annotations(schema_measure_3d_geometry()),
            with_read_only_annotations(schema_materialize_msa()),
            with_read_only_annotations(schema_evaluate_construct()),
        ]
    })
}
