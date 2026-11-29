# MCP Server & Agent Integration (`pvault-mcp`)

`pvault` includes a native **Model Context Protocol (MCP)** server (`JSON-RPC 2.0`), accessible either over `stdio` (`pvault serve-mcp` or `pvault-mcp`) or over Streamable HTTP (`POST /mcp` and `POST /api/v1/mcp` on `pvault-server`).

---

## 1. Key Design Principles for AI Agents

- **Lean 8-Tool Surface (`< 12,288 B` minified `tools/list`)**: The entire 8-tool `tools/list` schema fits under `12 KiB` minified (`< 16 KiB` total under `INV-5.1`), minimizing baseline system-prompt token overhead across agent turns.
- **Session-Level Scientific Guardrails (`initialize.instructions` & `pvault://guides/scientific-accuracy`)**: The `initialize` handshake returns a compact `instructions` block directing agents to read `pvault://guides/scientific-accuracy` before interpreting biophysical pre-screens or Construct Audit verdicts, while encoding key base-rate and scope guardrails (`coiled_coils`, `longest_idr`, `SKIPPED`/`Info`) inline with zero per-call response bloat.
- **Hard `< 16,384 B` Response Ceiling (`INV-5.1`)**: Every `tools/call` JSON-RPC response from `pvault-mcp` is strictly bounded under `16,384` bytes (`16 KiB`) via 4-stage adaptive compaction so large MSAs, multi-subunit construct audits, or millions of sequence hits never overflow an LLM's context window.
- **Narrow Inline Defaults vs. Wide File Exports (`SELECT` & `output_path`)**:
  - **Inline previews**: `pvault_lookup_accession` returns full untruncated sequences inline by default (falling back from exact accession to UniProt stem automatically). `pvault_query` returns narrow core projections (~100 B/row, zero `.pvpack` `HeaderPage` decompression) by default when `SELECT` is omitted, and honors explicit `SELECT <cols>` (e.g. `SELECT accession, description, gravy, sequence`) plus opt-in `histograms: true` (default `false`). `pvault_search_homologs` and `pvault_vault_overview` accept an explicit `include` array for richer inline fields.
  - **Wide file exports (`output_path`)**: Passing `output_path` (`*.tsv`, `*.jsonl`, or `*.fasta`) to `pvault_lookup_accession`, `pvault_query`, or `pvault_search_homologs` executes a summary-free single-pass export of up to `5,000` records (honoring `OFFSET`, `LIMIT`, `GROUP BY cluster`, `ORDER BY`, and `SELECT` on `pvault_query`) directly to disk on `stdio`. Over remote Streamable HTTP MCP, omit `output_path` on artifact tools (`pvault_materialize_msa`, `pvault_evaluate_construct`, `pvault_inspect_cluster`) to receive a `/result/download/{ticket_id}` URL.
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
| `pvault_vault_overview` | Vault-wide summary (`entity_kind: "full_length_protein" \| "domain_slice"`, cluster/sequence counts, residue totals, 3D availability, registered vaults, and optional `include: ["sections", "provenance"]`). |
| `pvault_lookup_accession` | Sub-millisecond exact accession (with automatic stem fallback), prefix, UniProt stem, `SeqHash64`, or normalized `PVDOM22` CSR 1D N-to-C domain architecture lookup; returns full untruncated sequences, `has_intact_n_term` / `has_intact_c_term`, canonical 1-based `canonical_span`, and 1-based `aligned_span` inline and supports `.tsv`/`.jsonl`/`.fasta` `output_path` exports. |
| `pvault_query` | Unified declarative SQL-style query tool (`{ query, explain?, histograms?, output_path? }`) executing `FROM <vault\|v1 UNION v2\|structures> [WHERE ...] [GROUP BY cluster] [ORDER BY ...] [LIMIT ...] [OFFSET ...] [PRECISION QUANTIZED\|EXACT] [SELECT ...]` across metadata, 1D biophysics, terminus intactness, PROSITE motifs (`is_centroid = true` for centroid-only scans), 3D constellations (`triad = '...'`), and `.p3d` chains. Single-vault inline queries (`Vaults` and `GROUP BY cluster`) mint/reuse `@h_xxxx` handles; `histograms: true` opts into summary histograms (default `false`); `output_path` runs summary-free single-pass `.tsv`/`.jsonl`/`.fasta` exports (up to `5,000` rows); `explain: true` returns a zero-scan `< 4,096 B` `QueryExplainPlanDto` with zero file writes. |
| `pvault_search_homologs` | Unified 1D sequence homology (`mode: "homolog_align"`, default `min_pct_id: 20`) and 3D structural homology (`mode: "structural_3di"`, default `min_pct_id: 0`, `min_pct_id_3di`, `min_cov`, `max_e_value`, `dedup_by_protein`) search with 67-field chain-space `where` pushdown (use `plddt >= X` / `b_factor <= Y` inside `where` for 3Di modality quality), many-to-many `@h_xxxx` handle materialization, and `.tsv`/`.jsonl`/`.fasta` `output_path` exports. |
| `pvault_inspect_cluster` | Clade conservation profile (`entity_kind`, `intact_n_term_count`, `intact_c_term_count`), Shannon entropy, $N_{\text{eff}}$, top $\text{MI}_{\text{APC}}$ epistatic couplings, and optional phylogenetic subclade slicing + Ancestral Sequence Reconstruction (`node_id`, `algorithm`, `asr_model` [`lg` default, `wag`, `jukes-cantor`], `sdp_rules`, plus full Newick/ASR export via local `output_path` in stdio or automatic `download_url` over HTTP). |
| `pvault_measure_3d_geometry` | Single-structure tag-free canonical NeRF $C_\alpha / C_\beta$ 1-based residue contact distances (`seq_id` or `accession` required; `residue_pairs` with typed `GeometryCoordError` bounds/gap checks), `canonical_span`, `3Di` states, full up-to-16 disulfide reporting (`disulfide_pairs_total_count`), single-structure `constellation` verification (`Cβ–Cβ Å`, explicit `constellation_matched`, `constellation_matches`, `constellation_alternatives`), conformational hinge RMSD, spatial entropy pooling, and optional atomistic `.pdb` export (`output_pdb_path`). (For vault-wide 3D constellation screening, use `pvault_query` with `WHERE triad = '...'`.) |
| `pvault_materialize_msa` | Unified `.a3m` monomer MSA export (from a `@h_xxxx` handle, `ClusterId`, or family accession with `where` facet filtering e.g. `pct_id >= 40 AND cov >= 70`, column slicing via `col_start` / `col_count`, subsampling, SDP `sdp_rules`, bounded inline `a3m_preview` + `total_bytes`, and remote HTTP `download_url`) and ColabFold multimer `.tar.gz` synthesis (`fasta_query` + `pairing_strategy`). Over remote HTTP MCP, omit `output_path` to receive a downloadable `download_url` (client-supplied `output_path` is rejected). |
| `pvault_evaluate_construct` | Unified single- or multi-chain construct pre-flight audit (`fasta_query`, `construct_seq`, up to `16` chains / `16,384 aa`, `parent` polymorphic wild-type reference, `intent: "cytosolic" \| "secreted" \| "membrane"`, `host: "auto" \| "e_coli" \| "mammalian" \| "insect" \| "yeast"`, `pairing_strategy: "best" \| "greedy" \| "operon"`, `detail: "summary" \| "standard" \| "full"`, `include_curves`, `dna_input_mode`, `emit_dna`, `avoid_enzymes`, `max_active_cols`, opt-in `include_epistasis` and `include_rescue` defaulting to `false`, `output_path`) returning the canonical fact-normalized `ConstructAuditReportDto` (`status`, `error_count`, `warning_count`, `info_count`, `pass_count`, `skipped_count`, actionable `issues[]` (`error` \| `warning` \| `info`, including `ORPHAN_UNVERIFIED_NOVEL_FOLD`), compact `checks.{passed, chain_passed, skipped}`, counterfactual `post_crop` delta with `evaluated_chain_ids`, anomaly-only `chains[]` with homomer duplicate stub compression via `identical_to_chain_id`, `shared_pdb_assemblies`, optional `batch_leaderboard` via `construct_seqs` (`1..=128`), and `dms_window` via `scan_mutagenesis_span`). Stage-0 ingress strips leading UTF-8 BOMs (`\u{feff}`), rejects 3-letter IUPAC amino-acid notation fail-closed, and escalates explicit `parent` mismatches or `0`-aligned/`0`-mutable `scan_mutagenesis_span` windows to `Warning`. Under `detail: "summary"`, `dna` payloads compact heavy sequences/edits (`dna_spilled: true`) while preserving synthesis QC & hazard spans. Enforces a clean lossless **`24 KiB` (`24,576 B`)** inline cutoff (`<= 16,383 B` when DNA or evidence terms are active): responses within budget pass through **100% untouched** (zero silent stripping); responses above budget (or `detail: "summary"`) emit a `< 8,192 B` Executive Summary plus lossless full-report spill (`report_path` on `stdio` / `download_url` on HTTP) and a session-scoped `@a_xxxx` drill-down handle. |

---

## 4. Exposed MCP Resources (`resources/list`, `resources/templates/list` & `resources/read`)

To keep the 8-tool `tools/list` schema compact (`< 16 KiB`), `pvault-mcp` exposes its embedded **Named Motif Catalog (`@<motif>`)**, **Scientific Query Playbook (`@preset:<id>`)**, **4-Tier `WHERE` DSL Schema**, **PROSITE / Foldseek `3Di` Alphabet**, **Sort/Projection Guide**, and **Multi-Tool Agent Playbooks** via standard MCP `resources/list`, `resources/templates/list`, and `resources/read` calls (with each static/paged catalog page strictly bounded `< 4,096 B` under `INV-MCP-CATALOG-RESOURCES`):

### Static Discovery Resources (`resources/list`)

| Resource URI | Content |
| :--- | :--- |
| `pvault://catalog/presets` | Lists all 30 `@preset:<id>` Scientific Query Playbook presets grouped across 6 categories (`construct_engineering`, `catalytic_motifs`, `cofactor_and_metal_3d`, `structural_hinge_and_3d`, `domain_architecture`, `taxonomic_comparative`). |
| `pvault://catalog/motifs/curated` | Lists all 89 curated `@<motif>` short aliases grouped across 7 biological/engineering categories (`catalytic`, `cofactor_metal`, `construct_liability`, `protease_cleavage`, `trafficking`, `degron_slim`, `structural_3di`). |
| `pvault://catalog/motifs/prosite/1` | Page 1 (`1..=53`, 25 entries/page) of the 1,304 official ExPASy `prosite.dat` `TYPE=PATTERN` motifs (`@PS00001`..`@PS60032` and `@<PROSITE_ID>`). |
| `pvault://catalog/motifs/lookup/walker` | Example keyword/handle search across all 1,393 curated + ExPASy PROSITE motifs. |
| `pvault://schema/where-dsl` | Complete 67-field SQL-style `WHERE` DSL reference across Tiers 0–3B (canonical field names including `has_intact_n_term` & `has_intact_c_term`, operators, `GROUP BY cluster`, `PRECISION`/`SELECT` statements, and `@h_xxxx` / `@preset:` / `@motif` composition). |
| `pvault://schema/prosite-and-3di` | Authoritative PROSITE/ELM pattern token syntax (`[ABC]`, `{DEF}`, `x(n,m)`, `<`, `>`) and the 20-state Foldseek `3Di` structural alphabet (`ACDEFGHIKLMNPQRSTVWY`; unknown `X`) mapped to 3D backbone geometry. |
| `pvault://schema/sort-and-projections` | Valid `ORDER BY` sort keys for `pvault_query` (sequence & `GROUP BY cluster`) and `sort` enums for `pvault_search_homologs`, `SELECT` column projections, opt-in `histograms`, and `.tsv`/`.jsonl`/`.fasta` `output_path` exports. |
| `pvault://guides/workflows` | Canonical 3-step multi-tool agent recipes chaining `pvault_search_homologs` $\rightarrow$ `@h_xxxx` $\rightarrow$ `pvault_query` $\rightarrow$ `pvault_inspect_cluster` / `pvault_evaluate_construct` / `pvault_materialize_msa`. |
| `pvault://guides/scientific-accuracy` | **Required agent reading**: compact `< 4,096 B` summary of exactness tiers (deterministic physics vs. WT-template 3D vs. fast CPU pre-screens), headline oracle benchmarks, base-rate/blind-spot rules (`coiled_coils`, `longest_idr`, `tm_helices`, `has_signal_peptide`, 3D vs. apo cofactors, `SAP-8Å`, `DOMAK`, `ΔE`/indels, `N-degron`), and `SKIPPED`/`Info` interpretation semantics. |

### Parameterized URI Templates (`resources/templates/list`)

| URI Template | Description |
| :--- | :--- |
| `pvault://catalog/presets/{category_or_id}` | Fetch full `WHERE` expressions and recommended sort orders for a category (`construct_engineering`, `catalytic_motifs`, etc.), single preset ID (`cytosolic_cys_free`), or keyword. |
| `pvault://catalog/motifs/curated/{category}` | Fetch full PROSITE/3Di patterns and names for a curated category (`catalytic`, `cofactor_metal`, `construct_liability`, `protease_cleavage`, `trafficking`, `degron_slim`, `structural_3di`). |
| `pvault://catalog/motifs/prosite/{page}` | Fetch page `{page}` (`1..=53`, 25 entries/page) of the 1,304 official ExPASy `prosite.dat` `TYPE=PATTERN` catalog. |
| `pvault://catalog/motifs/lookup/{query}` | Resolve an exact `@<motif>` / `@PSxxxxx` handle or search all 1,393 curated + PROSITE motifs by keyword. |
| `pvault://schema/where-dsl/{tier}` | Inspect detailed field definitions, numeric units/ranges, and example predicates for a specific execution tier (`tier0`, `tier1`, `tier2`, `tier3a`, `tier3b`). |
| `pvault://audit/{handle}/chain/{chain_id}` | Read the full resolved chain entry (inheriting representative fields on homomer stubs), its chain-scoped issues, and passed/skipped checks from cached audit `{handle}` (`@a_xxxx`, `<= 24 KiB`). |
| `pvault://audit/{handle}/variants` | Read paginated synthesized construct variants (`?chain_id=N&offset=M&limit=K`, `<= 24 KiB`) from cached audit `{handle}`. |
| `pvault://audit/{handle}/issues` | Read paginated actionable issues & checks (`?severity=error\|warning\|info&chain_id=N&offset=M&limit=K`; alias `/diagnostics`, `<= 24 KiB`) from cached audit `{handle}`. |
| `pvault://audit/{handle}/post_crop` | Read counterfactual post-crop delta (`issues`, `checks`, `evaluated_chain_ids`) and per-chain crop/buffer summaries (`<= 24 KiB`) from cached audit `{handle}`. |
| `pvault://audit/{handle}/dna` | Read byte-chunk paginated codon-optimized DNA, glass-box edits, or `.fna`/`.gb`/`.csv` exports (`?chain_id=N&format=json\|fna\|gb\|csv&section=summary\|seq\|edits&offset=B&limit=N`, `<= 24 KiB`) from cached audit `{handle}` (`RM-143` / `INV-DNA-CODON-OPT-1`). |
| `pvault://audit/{handle}/raw` | Read UTF-8 char-boundary paginated raw JSON slices (`?offset=B&limit=N`, `<= 24 KiB`) from cached audit `{handle}`. |

---

## 5. Canonical Multi-Tool Agent Playbooks (`pvault://guides/workflows`)

1. **Soluble & Expressible Homolog Replacement**:
   - Call `pvault_search_homologs(query="<seq>", mode="homolog_align", min_pct_id=30)` $\rightarrow$ returns session handle `@h_0001`.
   - Call `pvault_query(query="FROM default WHERE @h_0001 AND @preset:ecoli_soluble_workhorse AND motif != '@n_glycosylation' ORDER BY gravy ASC LIMIT 8 SELECT accession, len, gravy, pi")` $\rightarrow$ ranks soluble, tag-ready homologs (`@h_0002`).
   - Call `pvault_measure_3d_geometry(seq_id=<top_seq_id>)` to verify active-site 3D constellation geometry and pLDDT.
2. **Zero-Shot Construct Fitness Audit, Epistasis & Windowed DMS**:
   - Call `pvault_lookup_accession(query="<uniprot_id>")` to obtain `cluster_id` and the wild-type sequence.
   - Call `pvault_inspect_cluster(cluster_id=<cid>)` to inspect conserved columns, Shannon entropy, and top $\text{MI}_{\text{APC}}$ epistatic couplings.
   - Call `pvault_evaluate_construct(cluster_id=<cid>, construct_seq="<engineered_seq>", scan_mutagenesis_span={"start": start_1based, "end": end_1based}, include_epistasis=true)` to audit $\Delta E$ fitness and rank compensatory second-site rescue mutations (`coordinate_frame: "construct"` when `construct_seq`/`fasta_query` is given, or `"centroid"` when omitted).
3. **Filtered Clade `.a3m` & ColabFold Multimer MSA Synthesis**:
   - Narrow a family via `pvault_query(query="FROM default WHERE family = 'PF00069' AND @preset:active_protein_kinases_hrd_dfg")` $\rightarrow$ `@h_0003`.
   - Materialize a filtered monomer `.a3m` via `pvault_materialize_msa(handle_id_or_cluster_id="@h_0003", max_sequences=512, where="pct_id >= 40 AND cov >= 70", sdp_rules="189=D", output_path="/tmp/kinase_active.a3m")` or synthesize a paired hetero-multimer `.tar.gz` via `fasta_query` + `pairing_strategy="operon"`.
