# MCP Server & Agent Integration (`pvault-mcp`)

`pvault` includes a native **Model Context Protocol (MCP)** server (`JSON-RPC 2.0`, protocol `2025-06-18` with `2025-03-26` and `2024-11-05` negotiation), accessible either over `stdio` (`pvault serve-mcp` or `pvault-mcp`) or over Streamable HTTP (`POST`/`DELETE /mcp` and `POST`/`DELETE /api/v1/mcp` on `pvault-server`).

---

## 1. Client Configuration (Claude Desktop / Cursor / Gemini CLI)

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
      "url": "https://pvault.rexceltech.com/mcp"
    }
  }
}
```

---

## 2. Exposed MCP Tools (9 Consolidated Tools)

| Tool Name | Purpose |
| :--- | :--- |
| `pvault_vault_overview` | Vault-wide summary (`{ vault? }`): `entity_kind`, cluster/sequence counts, residue totals, 3D availability, registered vaults, groups, and concise dataset provenance. Passing a vault group name (e.g., `vault: "all"`) returns `vault_group`, group-wide `aggregate` totals, and per-member summaries. |
| `pvault_lookup_accession` | Sub-millisecond exact accession (with automatic stem fallback), prefix, UniProt stem, `seq_id`, `seq_hash`, or `domain_architecture` (protein accession / UniProt stem, e.g., `P04637`, not Pfam `PF\d+`) lookup (`{ vault?, query, mode?, limit?, output_path? [stdio] }`); always returns full untruncated sequences, `O(1)` biophysics (`a280_01pct`), matched motifs, `has_intact_n_term` / `has_intact_c_term`, canonical 1-based spans, and a `@h_xxxx` result handle (`handle_vault` on federated `vault: "all"` lookups). |
| `pvault_query` | Unified declarative SQL-style query tool (`{ query, histograms?, output_path? [stdio] }`) executing `FROM <vault\|v1 UNION v2\|structures> [WHERE ...] [GROUP BY cluster] [ORDER BY ...] [LIMIT ...] [OFFSET ...] [PRECISION QUANTIZED\|EXACT] [SELECT ...]` across metadata, 1D biophysics (`a280_01pct`), terminus intactness, PROSITE motifs (`is_centroid = true` for centroid-only scans), 3D constellations (`triad = '...'`), and `.p3d` chains. Single-vault inline queries mint `@h_xxxx` handles; `histograms: true` opts into summary histograms. (Use CLI `pvault query --explain` or REST `POST /api/v1/query` with `explain=true` for optimizer plans.) |
| `pvault_search_homologs` | Unified 1D sequence homology (`mode: "homolog_align"`, accepts raw AA sequences as well as UniProt stems / PDB chains like `"P00918"` or `"1N8Z_B"`, default `min_pct_id: 20`) and 3D structural homology (`mode: "structural_3di"`, default `min_pct_id: 0`; accepts `.p3d` accessions, inline `.pdb`/`.cif` text, local `.pdb`/`.cif[.gz][#<chain>]` file paths on `stdio`, or tenant-staged `@s_<16-hex>[#<chain>]` handles on Streamable HTTP) search (`{ vault?, query, mode?, where?, min_pct_id?, min_cov?, limit?, output_path? [stdio] }`) with 67-field chain-space `where` pushdown, automatic `dedup_by_protein=true`, calibrated E-values, and `@h_xxxx` handle materialization (single-vault `Dual` `structural_3di` handles persist lazy 3D query provenance across `pvault_query` -> `pvault_inspect_cluster` / `pvault_materialize_msa` / `contrast_with`, while `StructureOnly` handles remain fail-closed on sequence tools). |
| `pvault_inspect_cluster` | Clade conservation profile (`{ vault?, target?, where?, slice_subclade?, node_id?, max_leaves?, sdp_rules?, contrast_with?, outgroup?, scan_convergence?, output_path? [stdio] }`): Shannon entropy, Horvitz–Thompson `cluster_neff` with explicit `neff_basis`, 3D hotspots (`spatial_conservation.structure_accession`), optional phylogenetic subclade slicing (pure-Rust `LG+Γ4+F` ML-NNI + exact Yang 1994 $\Gamma_4(\alpha)$ MLE + Anisimova et al. 2011 `aBayes`/`aLRT` support for `M <= 128` with automatic `LgGamma4Ml` `BioNJ` fallback for `M > 128`, default `max_leaves=64`, optional `2..=256`, optional fail-closed monophyletic `outgroup` [accession, tax/clade, `WHERE`, or `@h_xxxx`]) minting a `@h_xxxx` handle plus `artifact_uri` (`pvault://artifact/<id>?offset=0&limit=12000`) with standard `N<id>` Newick, `internal_nodes` (including `abayes_support` & `alrt_stat`), `ambiguous_columns`, and Eick et al. (2017) `AltAll`; optional analytical CTMC convergence (`scan_convergence=true`, reporting `O_C / E_C`, Satterthwaite site $p$-values, Poisson pair $p$-values, BH-FDR, and `DIVERGE v4` Type I/II site rate shifts, tree-wide or contrasted with `contrast_with`, spilling full tables to `artifact_uri`/`output_path`); and optional pure two-clade SDP contrast (`contrast_with`: `@h_xxxx` handle or `WHERE` string). `target` accepts an integer/string `cluster_id`, family name (e.g., `42` or `"PF00069"`), or `@h_xxxx` handle (including provenance-free multi-cluster union handles such as `WHERE @h_form1 OR @h_form2`, which auto-anchor deterministically on the largest surviving cluster and gate `< 30%`-ID secondary clusters via joint 1D+3Di Kabsch `TM-score >= 0.50` & `core_cov >= 50%` with explicit `abstained_clusters` telemetry). |
| `pvault_measure_3d_geometry` | Single-structure tag-free canonical NeRF $C_\alpha / C_\beta$ 1-based residue contact distances, optional Katz & Kossiakoff (1986) 5-dihedral `Cys–Cys` DSE, unresolved polymer spans, and optional inter-chain all-heavy-atom contact scanning (`{ vault?, accession, residue_pairs?, constellation?, partner? }`): `accession` accepts a UniProt/PDB chain string, `@s_<hex>[#<chain>]`, or numeric `seq_id`; `partner` accepts a partner chain/accession (e.g. `'B'`, `'5GAF_i'`) or `'*'` for all BioAssembly 1 / same-frame partners (4.5 Å heavy-atom cutoff, up to 64 contacts inline with `pvault://artifact/r_*` lossless spill; use CLI `pvault measure-3d --interface-cutoff` or REST `/api/v1/seq/{id}/geometry` for custom cutoffs `0.5..=12.0 Å` or atomistic `.pdb` export). |
| `pvault_materialize_msa` | Unified `.a3m` monomer MSA export (`{ vault?, target, mode?, max_sequences?, max_id?, min_query_pct_id?, min_query_cov?, where?, output_path? [stdio] }`, locked `header_format=accession`, `subsampling=hhfilter`, `pairing_strategy=best`): `target` accepts a `@h_xxxx` handle, integer/string `cluster_id`, family accession, or multi-chain FASTA/`:` sequences for ColabFold `.tar.gz` synthesis (tarball `pair.a3m` rows carry UniProtKB `OX=<tax_id>` for real NCBI taxa). Returns a paged pure-MCP `artifact_uri` (`pvault://artifact/<id>?offset=0&limit=12000`) for `.a3m` text output alongside `download_url`, `ttl_seconds`, and RFC-3339 `expires_at` over remote HTTP MCP (where `output_path` is omitted). |
| `pvault_evaluate_construct` | Unified construct pre-flight audit (`{ vault?, cluster?, parent?, sequence?, mutations?, construct_seqs?, scan_mutagenesis_span?, intent?, host?, include_epistasis?, emit_dna?, translate_dna?, observed_mass_da?, digest_protease?, output_path? [stdio] }`) supporting single/multi-chain sequences (up to 16 chains / 16,384 aa), `1..=128` parent-relative `mutations` shorthand (e.g., `["V01=S100R", "V02=A42V:K89E", "V03=del54-56"]`, mutually exclusive with `construct_seqs` and with `sequence`+`parent`), windowed DMS (`scan_mutagenesis_span`, `<= 64` cols, returning 1-based `locked_positions` and `unaligned_positions`), codon-optimized DNA I/O (`translate_dna`, `emit_dna`; `host` is optional `e_coli\|mammalian\|insect\|yeast`, no `"auto"`), and opt-in LC-MS intact-mass proteoform matching & proteolytic digest blind-spot auditing (`observed_mass_da`, `digest_protease`; `0 B` overhead when omitted). Stage-0 ingress strips leading UTF-8 BOMs (`\u{feff}`), rejects 3-letter IUPAC notation, pasted accession tokens in `sequence`, and conflicting parameter modes fail-closed. Reports emit `audit_scope` (`single_construct_full\|multimer_construct_full\|...`), an `audit_checks` ledger (8 core keys: `input_and_translation`, `leader_and_host`, `cleavage_and_proteases`, `topology_and_fold`, `disulfides_and_surface_3d`, `cofactors_and_metals`, `buffer_and_pi`, `mutational_fitness` + optional `quaternary_and_assembly` on multimers; `no_modeled_flags\|observation\|conflict\|partial\|not_evaluated`), `template_caveats[]`, explicit bidirectional `evidence_coverage` (`{ homology: none\|shallow\|deep, domains: none\|mapped, structure_3d: none\|partial\|full }`) per chain and rolled up across the complex, and partition findings into compile-time disjoint `conflicts[]` (deterministic incompatibilities), `observations[]` (factual non-prescriptive notes), and `skipped[]` (unmeasured modalities with exact bijection to `partial`/`not_evaluated` ledger entries and grouped `chain_ids[]` rollup) with multi-site `spans[]` and paired summary counts (`detected_conflicts`, `partial_checks`, `not_evaluated_checks`, `observation_count`, `skipped_count`), without traffic-light `status` verdicts or prescriptive `remediation` prose. 10-state variant `effect_class` distinguishes `destabilizing_3d`, `active_site_disruption`, `evolutionarily_intolerant`, `msa_disfavored_unmodeled_3d`, `covalent_ptm_gap`, `discordant_msa_3d`, `unmodeled_3d`, `nearly_neutral`, `msa_favored_unmodeled_3d`, and `favored_consensus_3d` (and TM chains with `tm_helices > 0` emit `tm_orientation: "n_out" | "n_in" | "indeterminate"`). Batch leaderboards hoist `batch_leaderboard_meta` (`ranking_mode`, `fitness_source`, `msa_neff`, `vep_model`, `multi_mutant_mode`) once and emit uniform signed unit-homogeneous calibrated **nats ($\ln$)** 3-axis scores (`evo_delta_e`, `delta_e_epistatic`, `struct3d_delta_e`, `composite_score`), nullable `rank` (set strictly on `scored` rows), `status`, `unscored_positions`, and compact `<= 128 B` 3D `site` tags per variant. Default MCP inline calls omit unrequested `chains[].epistasis`, compact batch/DMS parent chains inline, and enforce a compact **`8 KiB` (`8,192 B`)** inline cutoff: larger payloads emit a `<= 6,144 B` Executive Summary (including `audit_scope`, `audit_checks`, `unchecked_modalities`, and `template_caveats`) with a populated-only `drill_down` URI map plus full-report spill (`report_path` on `stdio` / `download_url` on HTTP) and paginated `@a_xxxx` (or stateless HTTP `@a_<16-hex>`) drill-down handles (`?offset=0`). |
| `pvault_optimize_construct` | Dedicated Potts-guided multi-mutant construct optimization (`{ target, budget?, top_k?, lock_sites?, intent?, enforce_developability_constraints?, vault? }`, zero `output_path` on both transports): accepts an accession, sequence/FASTA, tenant-staged `@s_<16-hex>[#<chain>]`, local `.pdb`/`.cif` (`stdio` only), or cluster ID/family name; runs single-pass `PVVEP08` Potts `(h_i, J_ij)` + Hopfield optimization (`beam_then_mcmc`, `seed = 42`, `budget = "1-3"` up to `12`, `top_k = 8` up to `20`) with automatic functional/signal-peptide/apo-metal/epistemic site locking (`auto_lock_functional = true`) and hoisted 1D/3D biophysical developability cross-checks (`check_developability = true`) ON by default (plus opt-in `enforce_developability_constraints = true` to reject introduced free Cys, `discordant_msa_3d` edits, and physiological pI `6.9-7.9` shifts). Returns calibrated physical-nat `total_delta_e`, `additive_delta_e`, `epistatic_delta_e`, canonical mutations, and developability deltas strictly within the `< 16,384 B` (`INV-5.1`) response ceiling. (Use CLI `pvault optimize-construct` or REST `POST /api/v1/construct/optimize` for custom `strategy`, `seed`, `allowed_aas`, `top_k <= 50`, or `--no-auto-lock-functional`.) |

---

## 3. Exposed MCP Resources (`resources/list`, `resources/templates/list` & `resources/read`)

To keep the 9-tool `tools/list` schema compact (`< 16 KiB`), `pvault-mcp` exposes its embedded **Named Motif Catalog (`@<motif>`)**, **Scientific Query Playbook (`@preset:<id>`)**, **4-Tier `WHERE` DSL Schema**, **PROSITE / Foldseek `3Di` Alphabet**, **Sort/Projection Guide**, and **Multi-Tool Agent Playbooks** via standard MCP `resources/list`, `resources/templates/list`, and `resources/read` calls (with each static/paged catalog page strictly bounded `< 4,096 B`):

### Static Discovery Resources (`resources/list`)

| Resource URI | Content |
| :--- | :--- |
| `pvault://catalog/presets` | Lists all 30 `@preset:<id>` Scientific Query Playbook presets grouped across 6 categories (`construct_engineering`, `catalytic_motifs`, `cofactor_and_metal_3d`, `structural_hinge_and_3d`, `domain_architecture`, `taxonomic_comparative`). |
| `pvault://catalog/motifs/curated` | Lists all 90 curated `@<motif>` short aliases grouped across 7 biological/engineering categories (`catalytic`, `cofactor_metal`, `construct_liability`, `protease_cleavage`, `trafficking`, `degron_slim`, `structural_3di`). |
| `pvault://catalog/motifs/prosite/1` | Page 1 (`1..=53`, 25 entries/page) of the 1,304 official ExPASy `prosite.dat` `TYPE=PATTERN` motifs (`@PS00001`..`@PS60032` and `@<PROSITE_ID>`). |
| `pvault://catalog/motifs/lookup/walker` | Example keyword/handle search across all 1,394 curated + ExPASy PROSITE motifs. |
| `pvault://schema/where-dsl` | Complete 67-field SQL-style `WHERE` DSL reference across Tiers 0–3B (canonical field names including `has_intact_n_term` & `has_intact_c_term`, operators, `GROUP BY cluster`, `PRECISION`/`SELECT` statements, and `@h_xxxx` / `@preset:` / `@motif` composition). |
| `pvault://schema/prosite-and-3di` | Authoritative PROSITE/ELM pattern token syntax (`[ABC]`, `{DEF}`, `x(n,m)`, `<`, `>`) and the 20-state Foldseek `3Di` structural alphabet (`ACDEFGHIKLMNPQRSTVWY`; unknown `X`) mapped to 3D backbone geometry. |
| `pvault://schema/sort-and-projections` | Valid `ORDER BY` sort keys for `pvault_query` (sequence & `GROUP BY cluster`) and `sort` enums for `pvault_search_homologs`, `SELECT` column projections, opt-in `histograms`, and `.tsv`/`.jsonl`/`.fasta` `output_path` exports. |
| `pvault://guides/workflows` | `text/markdown` multi-tool agent recipes chaining `pvault_search_homologs` $\rightarrow$ `@h_xxxx` $\rightarrow$ `pvault_query` $\rightarrow$ `pvault_inspect_cluster` / `pvault_evaluate_construct` / `pvault_materialize_msa`. |
| `pvault://guides/scientific-accuracy` | **Required agent reading** (`text/markdown`, `< 4,096 B`): exactness tiers, headline oracle benchmarks, base-rate/blind-spot rules (`coiled_coils`, `tm_helices`, `has_signal_peptide`, 3D vs. apo cofactors, `SAP-8Å`, `unmodeled_3d_spans`), `PVVEP08` `calibrated_nats` decision cutoffs (`batch_leaderboard_meta.score_thresholds_nats`), `cluster_neff` vs. `msa_neff`, expression `intent` vs. native `subcellular_localization`, and `SKIPPED`/ledger semantics. |

### Parameterized URI Templates (`resources/templates/list`)

| URI Template | Description |
| :--- | :--- |
| `pvault://catalog/presets/{category_or_id}` | Fetch full `WHERE` expressions and recommended sort orders for a category (`construct_engineering`, `catalytic_motifs`, etc.), single preset ID (`cytosolic_cys_free`), or keyword. |
| `pvault://catalog/motifs/curated/{category}` | Fetch full PROSITE/3Di patterns and names for a curated category (`catalytic`, `cofactor_metal`, `construct_liability`, `protease_cleavage`, `trafficking`, `degron_slim`, `structural_3di`). |
| `pvault://catalog/motifs/prosite/{page}` | Fetch page `{page}` (`1..=53`, 25 entries/page) of the 1,304 official ExPASy `prosite.dat` `TYPE=PATTERN` catalog. |
| `pvault://catalog/motifs/lookup/{query}` | Resolve an exact `@<motif>` / `@PSxxxxx` handle or search all 1,394 curated + PROSITE motifs by keyword. |
| `pvault://schema/where-dsl/{tier}` | Inspect detailed field definitions, numeric units/ranges, and example predicates for a specific execution tier (`tier0`, `tier1`, `tier2`, `tier3a`, `tier3b`). |
| `pvault://audit/{handle}/chain/{chain_id}` | Read the full resolved chain entry (inheriting representative fields on homomer stubs), its chain-scoped `conflicts`, `observations`, and `skipped` checks from cached audit `{handle}` (`@a_xxxx` or stateless `@a_<16-hex>`, `<= 16 KiB`). |
| `pvault://audit/{handle}/leaderboard` | Read paginated full `ConstructBatchRankEntryDto` rows (`?offset=0&limit=32`, max `64`, `<= 16 KiB`) from cached batch/mutations audit `{handle}`. |
| `pvault://audit/{handle}/dms` | Read full windowed DMS report (`top_single_mutants`; optional `?offset=0&limit=64`, `<= 16 KiB`) from cached DMS audit `{handle}`. |
| `pvault://audit/{handle}/findings` | Read paginated `conflicts`, `observations`, and `skipped` checks (`?kind=conflict\|observation\|skipped&chain_id=N&offset=M&limit=K`; alias `/diagnostics`, `<= 16 KiB`) from cached audit `{handle}`. |
| `pvault://audit/{handle}/dna` | Read byte-chunk paginated codon-optimized DNA, glass-box edits, or `.fna`/`.gb`/`.csv` exports (`?chain_id=N&format=json\|fna\|gb\|csv&section=summary\|seq\|edits&offset=B&limit=N`, `<= 16 KiB`) from cached audit `{handle}`. |
| `pvault://audit/{handle}/raw` | Read UTF-8 char-boundary paginated raw JSON slices (`?offset=B&limit=N`, `<= 16 KiB`) from cached audit `{handle}`. |
| `pvault://artifact/{id}` | Read UTF-8 char-boundary paginated `.a3m` MSA or phylogenetic Newick/ASR text slices (`?offset=0&limit=12000`, `<= 16 KiB`) minted by `pvault_materialize_msa` and `pvault_inspect_cluster(slice_subclade=true)` (`r_xxxx` on stateful/stdio or tenant-scoped `r_<16-hex>` on stateless HTTP). |

---

## 4. Exposed MCP Prompts (`prompts/list` & `prompts/get`)

`pvault-mcp` advertises `"prompts": {}` in `initialize.capabilities` and exposes 4 curated starter workflow prompts (`prompts/list` and `prompts/get`, each strictly `< 4,096 B` inside `INV-5.1`, `0 CCU` inline ephemeral with fail-closed JSON-RPC `-32602` validation on unknown names/arguments, blank required values, invalid enums/budgets, or values exceeding `2,048` chars/bytes):

| Prompt Name | Title | Required & Optional Arguments |
| :--- | :--- | :--- |
| `audit-construct` | `Audit Protein Construct` | `sequence_or_accession` *(required)*, `intent` (`cytosolic\|secreted\|membrane`), `host` (`e_coli\|mammalian\|insect\|yeast`) |
| `compare-homologs-3d` | `Compare Homologs & 3D Geometry` | `accession_or_sequence` *(required)*, `vault` *(optional)* |
| `design-stabilizing-mutants` | `Design Stabilizing Mutants` | `target` *(required)*, `budget` (`1-3` default, up to `12`), `intent` (`cytosolic\|secreted\|membrane`) |
| `find-catalytic-motifs` | `Find Catalytic Motifs & Triads` | `query_or_motif` *(required)*, `vault` *(optional)* |

---

## 5. Key Design Principles for AI Agents

- **Lean Opinionated 9-Tool Surface (`58` HTTP / `64` stdio params, `< 10,752 B` HTTP / `< 11,264 B` stdio `tools/list`)**: The entire `tools/list` schema is compiled directly from typed Rust `*Params` structs with human-readable top-level tool `title`s, `#[serde(deny_unknown_fields)]`, and transport-scoped schema projection (`output_path` is advertised on `stdio` and omitted/rejected on remote HTTP `/mcp`), minimizing system-prompt token overhead across agent turns. Power-user knobs (e.g. `explain`, custom `algorithm`/`asr_model`, `newick_labels`, `col_start`/`col_count`, `avoid_enzymes`, `frame1` DNA translation, PDB export, custom optimization `strategy`/`seed`/`allowed_aas`) live on `pvault` CLI and REST `/api/v1/*` rather than bloating the LLM tool surface.
- **Protocol `2025-06-18` Negotiation & `serverInfo.title`**: `initialize` exact-matches `"2024-11-05"`, `"2025-03-26"`, and `"2025-06-18"`, negotiates `"2025-06-18"` (highest supported version) for omitted, unknown, or newer client protocol versions, and emits `"serverInfo": { "name": "pvault-mcp", "title": "RexCelTech pvault", "version": "..." }` alongside `capabilities: { "tools": {}, "resources": {}, "prompts": {} }`.
- **Session-Level Scientific Guardrails (`initialize.instructions` & `pvault://guides/scientific-accuracy`)**: The `initialize` handshake returns a compact `instructions` block directing agents to read `pvault://guides/scientific-accuracy` before interpreting biophysical pre-screens or Construct Audit verdicts, while encoding key base-rate and scope guardrails (`coiled_coils`, `longest_idr`, `SKIPPED`/`Info`) inline with zero per-call response bloat.
- **Hard `< 16,384 B` Response Ceiling**: Every `tools/call` and `pvault://audit/*` `resources/read` JSON-RPC response from `pvault-mcp` stays strictly under `16,384` bytes (`16 KiB`), and `pvault_evaluate_construct` enforces a compact `<= 8,192 B` inline cutoff (`<= 6,144 B` Executive Summary with populated-only `drill_down` URIs on spill) so large MSAs, multi-subunit construct audits, or millions of sequence hits never overflow an LLM's context window.
- **Narrow Inline Defaults vs. Wide File Exports (`SELECT` & `output_path`)**:
  - **Inline previews**: `pvault_lookup_accession` returns full untruncated sequences inline by default alongside `O(1)` biophysics and PROSITE motifs (falling back from exact accession to UniProt stem automatically). `pvault_query` returns narrow core projections (~100 B/row, zero `.pvpack` `HeaderPage` decompression) by default when `SELECT` is omitted, and honors explicit `SELECT <cols>` (e.g. `SELECT accession, description, gravy, sequence`) plus opt-in `histograms: true` (default `false`). `pvault_search_homologs` locks `dedup_by_protein=true`, calibrated Karlin-Altschul/3Di E-values, and concise protein descriptions.
  - **Wide file exports (`output_path`, `stdio` only)**: On local `stdio`, passing `output_path` (`*.tsv`, `*.jsonl`, or `*.fasta`) to `pvault_lookup_accession`, `pvault_query`, or `pvault_search_homologs` executes a summary-free single-pass export of up to `5,000` records directly to disk. Over remote Streamable HTTP MCP, `output_path` is omitted from `tools/list` and rejected prior to dispatch; artifact tools (`pvault_materialize_msa`, `pvault_evaluate_construct`, `pvault_inspect_cluster`) automatically mint `/result/download/{ticket_id}` URLs when needed.
- **Stateful Handle Chaining (`RoaringBitmap`) & Workspace/Staged 3D Structures**: Filtering, search, and phylogenetic subclade slicing store their full `SeqId` result sets in an in-memory LRU handle store and return a compact `handle_id` (e.g., `@h_0001`). Downstream tools accept `@h_0001` in `where` or `target` (`pvault_materialize_msa`) to narrow searches or materialize `.a3m` files without passing sequence lists through the LLM prompt. For 3D fold search (`pvault_search_homologs` with `mode="structural_3di"`) and *de novo* 3D parent audits (`pvault_evaluate_construct.parent`), local `stdio` MCP reads workspace `.pdb`/`.cif[.gz][#<chain>]` paths directly (`<= 4 MiB`), while remote Streamable HTTP MCP accepts inline coordinates or tenant-isolated `@s_<16-hex>[#<chain>]` handles minted via `POST /api/v1/structures/stage` (rejecting server-side file paths pre-dispatch).
- **Multi-Vault Routing, Streamable HTTP Session Teardown (`DELETE /mcp`) & Privacy-Safe Observability**: On local `stdio`, `pvault serve-mcp` mounts `--vault` (a single `.pvault` file or directory of vaults) plus an optional `--p3d` archive; in multi-vault HTTP deployments (`pvault-server`), multiple named vaults and companion `.p3d` archives can be mounted via a vault directory or `pvault.toml` routing table. Over HTTP (`POST /mcp` or `POST /api/v1/mcp`), pass the `Mcp-Session-Id` header returned by `initialize` to isolate per-agent handle state (stateless HTTP clients that omit `Mcp-Session-Id` still receive tenant-isolated 64-bit random capability audit handles `@a_<16-hex>` for immediate `resources/read` drill-down with zero cross-tenant leakage). Clients closing a session can issue `DELETE /mcp` (or `DELETE /api/v1/mcp`) with `Mcp-Session-Id` under the same authentication rules (`0 CCU` quota-exempt, tenant-isolated: `204 No Content` on eviction, `404 Not Found` if unknown/cross-tenant/already evicted, `400 Bad Request` on missing/invalid/`"default"` headers). Every HTTP MCP turn emits a single privacy-safe `key=value` access log line recording only method, allow-listed tool/prompt/resource bucket, sanitized `clientInfo` (`<= 64` ASCII chars), status, latency, and byte count—never logging sequences, queries, arguments, handles, tokens, session IDs, or raw IPs.

---

## 6. Canonical Multi-Tool Agent Playbooks (`pvault://guides/workflows`)

1. **Soluble & Expressible Homolog Replacement**:
   - Call `pvault_search_homologs(query="<seq>", mode="homolog_align", min_pct_id=30)` $\rightarrow$ returns session handle `@h_0001`.
   - Call `pvault_query(query="FROM default WHERE @h_0001 AND @preset:ecoli_soluble_workhorse AND motif != '@n_glycosylation' ORDER BY gravy ASC LIMIT 8 SELECT accession, len, gravy, pi")` $\rightarrow$ ranks soluble, tag-ready homologs (`@h_0002`).
   - Call `pvault_measure_3d_geometry(accession="<top_acc_or_seq_id>")` to verify active-site 3D constellation geometry and pLDDT.
2. **Zero-Shot Variant Ranking, Construct Audit & Windowed DMS**:
   - Call `pvault_lookup_accession(query="<uniprot_id>")` to obtain `cluster_id` and the wild-type sequence.
   - Call `pvault_inspect_cluster(target=<cid>)` to inspect conserved columns, Shannon entropy, and 3D hotspots.
   - Call `pvault_evaluate_construct(parent="<uniprot_id>", mutations=["V01=S100R", "V02=A42V:K89E", "V03=del54-56"], scan_mutagenesis_span={"start": start_1based, "end": end_1based})` to rank variants (`PVVEP08 v8.2` Evo + 3D $\Delta E$) and scan a saturation mutagenesis window in a single call.
3. **Filtered Clade `.a3m` & ColabFold Multimer MSA Synthesis**:
   - Narrow a family via `pvault_query(query="FROM pfam_a WHERE family = 'PF00069' AND is_centroid = true AND @preset:active_protein_kinases_hrd_dfg")` $\rightarrow$ `@h_0003`.
   - Materialize a filtered monomer `.a3m` via `pvault_materialize_msa(target="@h_0003", max_sequences=512, where="pct_id >= 40 AND cov >= 70")` or synthesize a paired hetero-multimer `.tar.gz` via `target=">A\n...\n>B\n..."`.
