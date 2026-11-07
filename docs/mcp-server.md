# MCP Server & Agent Integration (`pvault-mcp`)

`pvault` includes a native **Model Context Protocol (MCP)** server (`JSON-RPC 2.0`), accessible either over `stdio` (`pvault serve-mcp` or `pvault-mcp`) or over Streamable HTTP (`POST /mcp` and `POST /api/v1/mcp` on `pvault-server`).

---

## 1. Key Design Principles for AI Agents

- **Lean 8-Tool Surface (`< 8,192 B` `tools/list`)**: The entire `tools/list` schema fits under `8 KiB`, minimizing baseline system-prompt token overhead across agent turns.
- **Hard `< 4,096 B` Response Ceiling (`INV-5.1`)**: Every `tools/call` JSON-RPC response from `pvault-mcp` is strictly bounded under `4,096` bytes via 3-stage adaptive compaction so large MSAs or millions of sequence hits never overflow an LLM's context window.
- **Narrow Inline Defaults vs. Wide File Exports (`include` & `output_path`)**:
  - **Inline previews**: `pvault_lookup_accession` returns full untruncated sequences inline by default (falling back from exact accession to UniProt stem automatically). Discovery tools (`pvault_filter_metadata`, `pvault_search_homologs`, `pvault_vault_overview`) return narrow core projections by default (~100 B/row) and accept an explicit `include` array (e.g., `["sequence", "biophysics", "description", "histograms"]`) when richer inline fields are needed.
  - **Wide file exports (`output_path`)**: Passing `output_path` (`*.tsv`, `*.jsonl`, or `*.fasta`) to `pvault_lookup_accession`, `pvault_filter_metadata`, or `pvault_search_homologs` writes up to `5,000` complete records (including full untruncated sequences, alignment/3Di metrics, and all 14 biophysical metrics) directly to disk on `stdio` or returns a `/result/download/{ticket_id}` URL over Streamable HTTP.
- **Stateful Handle Chaining (`RoaringBitmap`)**: Filtering, search, and phylogenetic subclade slicing store their full `SeqId` result sets in an in-memory LRU handle store and return a compact `handle_id` (e.g., `@h_0001`). Downstream tools accept `@h_0001` in `where`, `scope_handle`, or `handle_id_or_cluster_id` to narrow searches or materialize `.a3m` files without passing sequence lists through the LLM prompt.
- **Multi-Vault Routing & Streamable HTTP Sessions**: Attach multiple named `--vault-entry <name>=<path>` and `--p3d-entry <name>=<path>` archives to a single MCP server process. Over HTTP (`POST /mcp` or `POST /api/v1/mcp`), pass the `Mcp-Session-Id` header returned by `initialize` to isolate per-agent handle state (clients that omit `Mcp-Session-Id` route deterministically to a shared stateless fallback session).

---

## 2. Client Configuration (Claude Desktop / Cursor / Gemini CLI)

### Local `stdio` Transport
Add the following entry to your `mcpServers` configuration:

```json
{
  "mcpServers": {
    "pvault": {
      "command": "/path/to/pvault",
      "args": [
        "serve-mcp",
        "--vault",
        "/path/to/pfam_a.pvault",
        "--p3d",
        "/path/to/uniprot_swissprot_3d.p3d"
      ]
    }
  }
}
```

### Remote Streamable HTTP Transport
Point any Streamable HTTP MCP client at `/mcp` (or `/api/v1/mcp`):

```json
{
  "mcpServers": {
    "pvault": {
      "url": "https://pvault.example.com/mcp"
    }
  }
}
```

---

## 3. Exposed MCP Tools (8 Consolidated Tools)

| Tool Name | Purpose |
| :--- | :--- |
| `pvault_vault_overview` | Vault-wide summary (cluster/sequence counts, residue totals, 3D availability, registered vaults, and optional `include: ["sections", "provenance"]`). |
| `pvault_lookup_accession` | Sub-millisecond exact accession (with automatic stem fallback), prefix, UniProt stem, `SeqHash64`, or 1D N-to-C domain architecture lookup; returns full untruncated sequences inline and supports `.tsv`/`.jsonl`/`.fasta` `output_path` exports. |
| `pvault_filter_metadata` | Unified metadata + biophysical + 3D structural quality (`where` DSL) + PROSITE motif (`motif` + `scan_mode`) filter returning a reusable `@h_xxxx` handle, narrow/expanded inline preview rows (`include`), or wide `.tsv`/`.jsonl`/`.fasta` `output_path` exports. |
| `pvault_search_homologs` | Unified 1D sequence homology (`mode: "homolog_align"`, Open Syncmer + SWAR Gotoh) and 3D structural homology (`mode: "structural_3di"`, Foldseek-style `State3Di` + Kabsch TM-score / $C_\alpha$-lDDT) search with `where` scoping and alignment-ranked `.tsv`/`.jsonl`/`.fasta` `output_path` exports. |
| `pvault_inspect_cluster` | Clade conservation profile, Shannon entropy, $N_{\text{eff}}$, top $\text{MI}_{\text{APC}}$ epistatic couplings, and optional phylogenetic subclade slicing + Ancestral Sequence Reconstruction (`node_id`, `algorithm`, `asr_model`, `column_constraints`). |
| `pvault_measure_3d_geometry` | Local anchored NeRF $C_\alpha / C_\beta$ residue contact distances, `3Di` states, conformational hinge RMSD, spatial entropy pooling, and optional atomistic `.pdb` export (`output_path`). |
| `pvault_materialize_msa` | Unified `.a3m` monomer MSA export (from a `@h_xxxx` handle, `ClusterId`, or family accession with column slicing, subsampling, and SDP `column_constraints`) and ColabFold multimer `.tar.gz` synthesis (`fasta_query` + `pairing_strategy`). |
| `pvault_evaluate_construct` | Unified construct sequence audit flagging conserved-column mutations/deletions, epistatic fitness ($\Delta E$), and optional compensatory second-site $\text{MI}_{\text{APC}}$ rescue rankings (`include_epistasis`, `focal_pos`, `mutated_aa`). |

---

## 4. Exposed MCP Catalog Resources (`resources/list` & `resources/read`)

To keep the 8-tool `tools/list` schema compact (`< 8 KiB`), `pvault-mcp` exposes its embedded **Named Motif Catalog (`@<motif>`)** and **Scientific Query Playbook (`@preset:<id>`)** via standard MCP `resources/list` and `resources/read` calls (each bounded `< 4,096 B`):

| Resource URI | Content |
| :--- | :--- |
| `pvault://catalog/presets` | Lists all 30 `@preset:<id>` Scientific Query Playbook presets grouped by category (`construct_engineering`, `catalytic_motifs`, `cofactor_and_metal_3d`, `structural_hinge_and_3d`, `domain_architecture`, `taxonomic_comparative`). Read `pvault://catalog/presets/<category_or_id>` for full `WHERE` expressions. |
| `pvault://catalog/motifs/curated` | Lists all 92 curated `@<motif>` short aliases and patterns grouped across 7 biological/engineering categories (`catalytic`, `cofactor_metal`, `construct_liability`, `protease_cleavage`, `trafficking`, `degron_slim`, `structural_3di`). |
| `pvault://catalog/motifs/prosite/<page>` | Paginated slices (`page = 1..=53`, 25 entries/page) of the 1,304 official ExPASy `prosite.dat` `TYPE=PATTERN` motifs (`@PS00001`..`@PS60032` and `@<PROSITE_ID>`). |
| `pvault://catalog/motifs/lookup/<query>` | Resolves an exact `@<motif>` / `@PSxxxxx` handle or searches across all 1,396 curated + PROSITE motifs by keyword. |
