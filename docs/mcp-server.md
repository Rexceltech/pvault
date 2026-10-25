# MCP Server & Agent Integration (`pvault-mcp`)

`pvault` includes a native **Model Context Protocol (MCP)** server over `stdio` (`JSON-RPC 2.0`), accessible either via `pvault serve-mcp` or the standalone `pvault-mcp` binary.

---

## 1. Key Design Principles for AI Agents

- **Hard `< 4096 B` Response Ceiling**: Every JSON-RPC response from `pvault-mcp` is strictly bounded under `4,096` bytes so large MSAs or millions of sequence hits never overflow an LLM's context window.
- **Stateful Handle Chaining (`RoaringBitmap`)**: Filtering and search tools store their full `SeqId` result sets in an in-memory LRU handle store and return a compact `handle_id` (e.g., `h_1`) plus top summary hits. Downstream tools accept `scope_handle` or `intersect_handle` to narrow searches or materialize `.a3m` files to disk without passing sequence lists through the LLM prompt.
- **Multi-Vault Routing**: Attach multiple named `--vault-entry <name>=<path>` and `--p3d-entry <name>=<path>` archives to a single MCP server process.

---

## 2. Client Configuration (Claude Desktop / Cursor / Gemini CLI)

Add the following entry to your `mcpServers` configuration:

```json
{
  "mcpServers": {
    "pvault": {
      "command": "/path/to/pvault",
      "args": [
        "serve-mcp",
        "--vault",
        "/path/to/pfam_seed.pvault",
        "--p3d",
        "/path/to/afdb_swissprot.p3d"
      ]
    }
  }
}
```

---

## 3. Exposed MCP Tools (11 Tools)

| Tool Name | Purpose |
| :--- | :--- |
| `pvault_vault_overview` | Vault-wide summary (cluster/sequence counts, compression bits/residue, section layout, provenance, and registered vault names). |
| `pvault_lookup_accession` | Sub-millisecond exact accession, prefix, UniProt stem, `SeqHash64`, or 1D N-to-C domain architecture lookup. |
| `pvault_filter_metadata` | Intersect taxonomy, species mnemonic, family, length, and `.p3d` structural quality (`pLDDT`, resolution, conformational states) into a reusable `handle_id`. |
| `pvault_search_motif_or_homologs` | Two-stage Open Syncmer + SWAR Gotoh sequence homology search or PROSITE NFA motif scan (optionally scoped to a prior `handle_id`). |
| `pvault_search_3d_structures` | Foldseek-style `State3Di` structural homology search against the attached `.p3d` Structure Vault. |
| `pvault_inspect_cluster` | Clade conservation profile, Shannon entropy histogram, $N_{\text{eff}}$, and top $\text{MI}_{\text{APC}}$ epistatic couplings for a cluster. |
| `pvault_evaluate_construct_violations` | Flag conserved-column mutations/deletions and evaluate epistatic fitness ($\Delta E$) for a candidate construct sequence. |
| `pvault_compute_epistatic_rescue` | Rank compensatory second-site rescue mutations using APC-corrected Mutual Information ($\text{MI}_{\text{APC}}$). |
| `pvault_slice_phylogenetic_subclade` | Compute Neighbor-Joining / UPGMA phylogeny, reconstruct ancestral sequences (ASR) at `node_id`, and emit a sub-clade `handle_id`. |
| `pvault_measure_3d_geometry` | Compute local anchored NeRF $C_\alpha / C_\beta$ pair distances, `3Di` states, Kabsch TM-score, and $C_\alpha$-lDDT. |
| `pvault_materialize_msa` | Export filtered/sliced/subsampled `.a3m` alignments to disk from a `handle_id`, `ClusterId`, or family accession. |
| `pvault_synthesize_multimer_msa` | Synthesize a ColabFold-compatible `.tar.gz` bundle (`uniref.a3m`, `pair.a3m`, `pdb70.m8`) for monomer or multimer FASTA queries. |
