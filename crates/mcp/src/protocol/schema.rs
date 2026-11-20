//! Static JSON Schema Definitions for the 8 Consolidated `pvault_*` MCP Tools.

use serde_json::{Value, json};

fn schema_vault_overview() -> Value {
    json!({
        "name": "pvault_vault_overview",
        "description": "Inspect vault entity_kind, counts, default_vault, registered_vaults, and vault_groups.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault name." },
                "include": { "type": "array", "description": "Extra: 'sections', 'provenance'." }
            }
        }
    })
}

fn schema_lookup_accession() -> Value {
    json!({
        "name": "pvault_lookup_accession",
        "description": "Lookup records (full sequence, termini intactness, aligned_span) by accession, stem, prefix, seq_id, seq_hash, or domain_architecture.",
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "vault": { "type": "string", "description": "Vault, 'all', or 'v1,v2'." },
                "query": { "type": "string", "description": "Accession, stem, prefix, seq_id, or sequence." },
                "mode": {
                    "type": "string",
                    "enum": ["exact", "prefix", "stem", "seq_id", "seq_hash", "domain_architecture"],
                    "description": "Lookup mode (default 'exact')."
                },
                "limit": { "type": "integer", "description": "Max matches (default 5)." },
                "include": { "type": "array", "description": "Extra: 'cluster_delta', 'biophysics'." },
                "output_path": { "type": "string", "description": "Export path (.tsv, .jsonl, .fasta)." }
            }
        }
    })
}

fn schema_filter_metadata() -> Value {
    json!({
        "name": "pvault_filter_metadata",
        "description": "SQL-style WHERE filter or FROM...WHERE...ORDER BY...LIMIT...SELECT query across metadata, biophysics, arch, motifs, and .p3d structures, returning a ResultSetHandleId and preview rows.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault, 'all', or 'v1,v2'." },
                "where": { "type": "string", "description": "WHERE filter, @h_xxxx handle, or FROM ... query." },
                "query": { "type": "string", "description": "Declarative FROM <vault|structures> [UNION ...] [WHERE ...] [ORDER BY ...] [LIMIT ...] [OFFSET ...] [PRECISION QUANTIZED|EXACT] [SELECT ...]." },
                "offset": { "type": "integer", "description": "0-based page offset." },
                "limit": { "type": "integer", "description": "Preview rows (0..=16)." },
                "sort": { "type": "string", "description": "Sort: seq_id_asc, len_desc, pct_id_desc (to cluster centroid), members_desc, gravy_asc, pi_asc, mw_desc, plddt_desc, resolution_asc, hinge_rmsd_desc, helix_pct_desc, sheet_pct_desc." },
                "float_precision": {
                    "type": "string",
                    "enum": ["quantized", "exact"],
                    "description": "Float precision (default 'quantized'; 'exact' decodes exact f32)."
                },
                "prosite_scan_mode": {
                    "type": "string",
                    "enum": ["deep", "centroid_fast"],
                    "description": "Motif scan depth (default 'deep'; 'centroid_fast' scans centroids only)."
                },
                "include": { "type": "array", "description": "Extra: sequence/biophysics/description/histograms." },
                "output_path": { "type": "string", "description": "Export path (.tsv, .jsonl, .fasta)." },
                "explain": { "type": "boolean", "description": "Return query plan only (omits rows and handle_id)." }
            }
        }
    })
}

fn schema_search_homologs() -> Value {
    json!({
        "name": "pvault_search_homologs",
        "description": "1D sequence or 3Di structural homolog search returning a ResultSetHandleId and top hits.",
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "vault": { "type": "string", "description": "Vault, group, 'all', or 'v1,v2'." },
                "query": { "type": "string", "description": "1D sequence, 3Di accession/sequence, or inline .pdb/.cif." },
                "mode": {
                    "type": "string",
                    "enum": ["homolog_align", "structural_3di"],
                    "description": "Search mode."
                },
                "where": { "type": "string", "description": "WHERE filter or @h_xxxx handle." },
                "min_pct_id": { "type": "integer", "description": "Min 1D % identity 0..=100 (default 20 in 1D, 0 in 3Di)." },
                "min_pct_id_3di": { "type": "integer", "description": "Min 3Di % identity 0..=100." },
                "min_cov": { "type": "integer", "description": "Min % coverage 0..=100." },
                "max_e_value": { "type": "number", "description": "Max E-value cutoff." },
                "min_plddt": { "type": "integer", "description": "Min predicted pLDDT 0..=100 (3Di)." },
                "max_b_factor": { "type": "number", "description": "Max experimental B-factor 0.5..=127.5 (3Di)." },
                "dedup_by_protein": { "type": "boolean", "description": "Collapse chains per protein stem (3Di)." },
                "comp_bias": {
                    "type": "string",
                    "enum": ["local_sliding_window", "none"],
                    "description": "Bias correction mode."
                },
                "scoring_mode": {
                    "type": "string",
                    "enum": ["blosum62", "entropy_weighted"],
                    "description": "1D scoring matrix."
                },
                "two_pass": { "type": "boolean", "description": "Two-pass sensitive search." },
                "limit": { "type": "integer", "description": "Max top hits (1..=32)." },
                "sort": { "type": "string", "description": "1D: score_desc, pct_id_desc, cov_desc, members_desc; 3Di: tm_score_desc, lddt_desc, bit_score_desc, evalue_asc." },
                "include": { "type": "array", "description": "Extra: 'sequence', 'description'." },
                "output_path": { "type": "string", "description": "Export path (.tsv, .jsonl, .fasta)." }
            }
        }
    })
}

fn schema_inspect_cluster() -> Value {
    json!({
        "name": "pvault_inspect_cluster",
        "description": "Inspect cluster conservation, Neff, foldability, and 3D hotspots, with optional subclade slicing and ASR.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault name." },
                "cluster_id": { "type": "integer", "description": "Numeric cluster_id." },
                "family_name": { "type": "string", "description": "Family accession/name." },
                "where": { "type": "string", "description": "WHERE filter or @h_xxxx handle." },
                "slice_subclade": { "type": "boolean", "description": "Build phylogeny, run ASR, and mint subclade handle." },
                "node_id": { "type": "integer", "description": "Tree node_id (defaults to root)." },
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
                "output_path": { "type": "string", "description": "Local export path (.json, .nwk, .fasta) for full subclade Newick/ASR (stdio only; HTTP returns download_url)." }
            }
        }
    })
}

fn schema_measure_3d_geometry() -> Value {
    json!({
        "name": "pvault_measure_3d_geometry",
        "description": "Measure NeRF 3D Ca/Cb distances, lDDT & TM-score, evaluate 3D triad constellations, or export PDB.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault name." },
                "seq_id": { "type": "integer", "description": "Numeric seq_id." },
                "accession": { "type": "string", "description": "Accession if seq_id omitted." },
                "residue_pairs": { "type": "array", "description": "Up to 16 1-based [res_i, res_j] pairs." },
                "constellation": { "type": "string", "description": "3D constellation (Cβ–Cβ Å, e.g. 'S-H:4.5..7.5, H-D:4.5..7.0'; ':ca' for Cα)." },
                "where": { "type": "string", "description": "WHERE filter or @h_xxxx handle for batch constellation." },
                "export_pdb": { "type": "boolean", "description": "Export backbone PDB." },
                "output_pdb_path": { "type": "string", "description": "Local PDB path." },
                "state_idx": { "type": "integer", "description": "0-based ensemble state index." }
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
                "vault": { "type": "string", "description": "Vault or group name." },
                "handle_id_or_cluster_id": { "type": "string", "description": "Handle ('h_0001'), cluster_id ('0'), or family." },
                "fasta_query": { "type": "string", "description": "FASTA query for ColabFold bundle." },
                "output_path": { "type": "string", "description": "Output path (.a3m or .tar.gz)." },
                "max_sequences": { "type": "integer", "description": "Max sequences (1000 or 10000)." },
                "min_pct_id": { "type": "integer", "description": "Min % identity 0..=100." },
                "min_cov": { "type": "integer", "description": "Min % coverage 0..=100." },
                "where": { "type": "string", "description": "WHERE filter scope." },
                "col_start": { "type": "integer", "description": "0-based start column." },
                "col_count": { "type": "integer", "description": "Column window count." },
                "query_seq": { "type": "string", "description": "Query sequence for projected MSA." },
                "header_format": {
                    "type": "string",
                    "enum": ["seq_id", "accession"],
                    "description": "Header format."
                },
                "subsampling": { "type": "string", "description": "'top_identity', 'hhfilter', or 'afcluster'." },
                "sdp_rules": { "type": "string", "description": "SDP rules (e.g. '42=C,88=H')." },
                "mode": {
                    "type": "string",
                    "enum": ["all", "unpaired", "paired"],
                    "description": "ColabFold mode."
                },
                "pairing_strategy": {
                    "type": "string",
                    "enum": ["greedy", "best", "operon"],
                    "description": "Paralog pairing strategy."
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
            schema_filter_metadata(),
            schema_search_homologs(),
            schema_inspect_cluster(),
            schema_measure_3d_geometry(),
            schema_materialize_msa(),
            schema_evaluate_construct(),
        ]
    })
}
