//! Static JSON Schema Definitions for the 8 Consolidated `pvault_*` MCP Tools.

use serde_json::{Value, json};

fn schema_vault_overview() -> Value {
    json!({
        "name": "pvault_vault_overview",
        "description": "Vault entity_kind, counts, default_vault, registered_vaults, vault_groups.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault name." },
                "include": { "type": "array", "description": "'sections', 'provenance'." }
            }
        }
    })
}

fn schema_lookup_accession() -> Value {
    json!({
        "name": "pvault_lookup_accession",
        "description": "Lookup records (sequence, termini, aligned_span) by accession, stem, prefix, seq_id, seq_hash, or domain_architecture.",
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "vault": { "type": "string", "description": "Vault, 'all', or 'v1,v2'." },
                "query": { "type": "string", "description": "Accession, stem, prefix, seq_id, or seq." },
                "mode": {
                    "type": "string",
                    "enum": ["exact", "prefix", "stem", "seq_id", "seq_hash", "domain_architecture"],
                    "description": "Lookup mode (default 'exact')."
                },
                "limit": { "type": "integer", "description": "Max matches (default 5)." },
                "include": { "type": "array", "description": "'cluster_delta', 'biophysics', 'motifs'." },
                "output_path": { "type": "string", "description": "Export (.tsv, .jsonl, .fasta)." }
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
                "explain": { "type": "boolean", "description": "Zero-scan plan only (omits rows and handle_id)." },
                "histograms": { "type": "boolean", "description": "Include length/tax/superkingdom histograms (default false)." },
                "output_path": { "type": "string", "description": "Summary-free export (.tsv, .jsonl, .fasta; <=5000 rows)." }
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
                "query": { "type": "string", "description": "1D seq, 3Di accession/seq, or inline .pdb/.cif." },
                "mode": {
                    "type": "string",
                    "enum": ["homolog_align", "structural_3di"],
                    "description": "Search mode."
                },
                "where": { "type": "string", "description": "WHERE filter or @h_xxxx (plddt/b_factor for 3Di)." },
                "min_pct_id": { "type": "integer", "description": "Min 1D % id (default 20 in 1D, 0 in 3Di)." },
                "min_pct_id_3di": { "type": "integer", "description": "Min 3Di % id." },
                "min_cov": { "type": "integer", "description": "Min % coverage." },
                "max_e_value": { "type": "number", "description": "Max E-value." },
                "dedup_by_protein": { "type": "boolean", "description": "Collapse chains per protein (3Di)." },
                "comp_bias": {
                    "type": "string",
                    "enum": ["local_sliding_window", "none"],
                    "description": "Bias mode."
                },
                "scoring_mode": {
                    "type": "string",
                    "enum": ["blosum62", "entropy_weighted"],
                    "description": "1D matrix."
                },
                "two_pass": { "type": "boolean", "description": "Two-pass search." },
                "limit": { "type": "integer", "description": "Max hits (1..=32)." },
                "sort": { "type": "string", "description": "1D: score_desc, pct_id_desc, cov_desc, members_desc; 3Di: structural_score_desc, tm_score_desc, lddt_desc, bit_score_desc, evalue_asc." },
                "include": { "type": "array", "description": "'sequence', 'description'." },
                "output_path": { "type": "string", "description": "Export (.tsv, .jsonl, .fasta)." }
            }
        }
    })
}

fn schema_inspect_cluster() -> Value {
    json!({
        "name": "pvault_inspect_cluster",
        "description": "Cluster conservation, Neff, foldability, 3D hotspots, optional subclade slicing & ASR.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault name." },
                "cluster_id": { "type": "integer", "description": "cluster_id." },
                "family_name": { "type": "string", "description": "Family name." },
                "where": { "type": "string", "description": "WHERE or @h_xxxx." },
                "slice_subclade": { "type": "boolean", "description": "Tree + ASR + subclade handle." },
                "node_id": { "type": "integer", "description": "Tree node_id (default root)." },
                "algorithm": {
                    "type": "string",
                    "enum": ["nj", "upgma"],
                    "description": "Tree algorithm."
                },
                "asr_model": {
                    "type": "string",
                    "enum": ["blosum62", "jukes-cantor"],
                    "description": "ASR model."
                },
                "sdp_rules": { "type": "string", "description": "SDP rules (e.g. '42=C,88=H')." },
                "max_leaves": { "type": "integer", "description": "Max leaves (default 64)." },
                "output_path": { "type": "string", "description": "Export (.json, .nwk, .fasta)." }
            }
        }
    })
}

fn schema_measure_3d_geometry() -> Value {
    json!({
        "name": "pvault_measure_3d_geometry",
        "description": "Single-structure 3D Ca/Cb distances, lDDT/TM-score, constellation check, or PDB export.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault name." },
                "seq_id": { "type": "integer", "description": "seq_id (seq_id or accession required)." },
                "accession": { "type": "string", "description": "Accession (seq_id or accession required)." },
                "residue_pairs": { "type": "array", "description": "<=16 1-based [r1,r2] pairs." },
                "constellation": { "type": "string", "description": "Constellation (Cβ–Cβ Å, ':ca' for Cα)." },
                "export_pdb": { "type": "boolean", "description": "Export backbone PDB." },
                "output_pdb_path": { "type": "string", "description": "Local PDB path." },
                "state_idx": { "type": "integer", "description": "0-based state index." }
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
                "vault": { "type": "string", "description": "Vault or group." },
                "handle_id_or_cluster_id": { "type": "string", "description": "Handle, cluster_id, or family." },
                "fasta_query": { "type": "string", "description": "FASTA for ColabFold bundle." },
                "output_path": { "type": "string", "description": "Output (.a3m or .tar.gz)." },
                "max_sequences": { "type": "integer", "description": "Max seqs (1000 or 10000)." },
                "where": { "type": "string", "description": "WHERE filter (pct_id/cov to cluster centroid)." },
                "col_start": { "type": "integer", "description": "0-based start col." },
                "col_count": { "type": "integer", "description": "Col count." },
                "query_seq": { "type": "string", "description": "Query seq for projected MSA." },
                "header_format": {
                    "type": "string",
                    "enum": ["seq_id", "accession"],
                    "description": "Header format."
                },
                "subsampling": { "type": "string", "description": "'top_identity', 'hhfilter', 'afcluster'." },
                "sdp_rules": { "type": "string", "description": "SDP rules (e.g. '42=C,88=H')." },
                "mode": {
                    "type": "string",
                    "enum": ["all", "unpaired", "paired"],
                    "description": "ColabFold mode."
                },
                "pairing_strategy": {
                    "type": "string",
                    "enum": ["greedy", "best", "operon"],
                    "description": "Paralog pairing."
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
                "vault": { "type": "string", "description": "Vault name." },
                "cluster_id": { "type": "integer", "description": "Numeric cluster_id." },
                "family_name": { "type": "string", "description": "Family name." },
                "construct_seq": { "type": "string", "description": "Sequence or inline FASTA." },
                "fasta_query": { "type": "string", "description": "Monomer/multimer FASTA." },
                "pairing_strategy": { "type": "string", "enum": ["greedy", "best", "operon"], "description": "Multimer pairing." },
                "construct_seqs": { "type": "array", "description": "<=128 batch constructs." },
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
                    "description": "1-based {start,end} or [start,end] DMS span (<=64)."
                },
                "output_path": { "type": "string", "description": "Full report JSON path." },
                "where": { "type": "string", "description": "WHERE filter or @h_xxxx." },
                "include_epistasis": { "type": "boolean", "description": "Include MI_APC couplings." },
                "include_rescue": { "type": "boolean", "description": "Include PROSS/SERp rescue." },
                "intent": { "type": "string", "enum": ["cytosolic", "secreted", "membrane"], "description": "Compartment intent." },
                "max_active_cols": { "type": "integer", "description": "Active cols (2..=64)." },
                "top_k": { "type": "integer", "description": "Top pairs/mutants (1..=64)." }
            }
        }
    })
}

/// Returns the static MCP `tools/list` schema payload for all 8 `pvault_*` tools (`< 8,192 B`).
#[must_use]
pub fn list_tools_payload() -> Value {
    json!({
        "tools": [
            schema_vault_overview(),
            schema_lookup_accession(),
            schema_query(),
            schema_search_homologs(),
            schema_inspect_cluster(),
            schema_measure_3d_geometry(),
            schema_materialize_msa(),
            schema_evaluate_construct(),
        ]
    })
}
