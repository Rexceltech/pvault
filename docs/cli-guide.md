# CLI Reference & Walkthrough

The `pvault` binary provides **17 subcommands** (`ingest`, `ingest-taxonomy`, `ingest-3d`, `merge-3d`, `refresh-pdom`, `export-pdb`, `inspect`, `audit`, `lookup`, `filter`, `asr`, `msa`, `search`, `measure-3d`, `colabfold`, `serve-mcp`, and `train-3di`) for building, inspecting, searching, slicing, and serving `.pvault` and `.p3d` containers.

---

## 1. Vault Inspection (`inspect`) & Unified Pre-Flight Construct Audit (`audit`)

```bash
# Vault-wide overview (section sizes, bits/residue, provenance)
pvault inspect --vault pfam_seed.pvault --json

# Inspect a specific cluster by numeric ID or Pfam family accession
pvault inspect --vault pfam_seed.pvault --cluster-id 0
pvault inspect --vault pfam_seed.pvault --family PF00001

# Include top APC-corrected Mutual Information (MI_APC) epistatic couplings
# and evaluate mutational fitness (Delta E) for a candidate construct
pvault inspect \
  --vault pfam_seed.pvault \
  --cluster-id 0 \
  --epistasis \
  --construct-seq "ACDEFGHIKLMNPQRSTVWY..."

# Unified Pre-Flight Construct Audit: evaluate single- or multi-chain FASTA
# constructs (--fasta or --construct-seq, up to 16 chains / 16,384 aa),
# compartment intent (--intent cytosolic|secreted|membrane), multimer pairing
# (--pairing greedy|operon), pre-/post-cleavage profile, pH 7.4 buffer stability,
# rank a batch of up to 128 FASTA candidates (--batch-fasta), and scan a
# 1-based saturation mutagenesis window (--dms-window: construct coordinates when
# --fasta/--construct-seq is supplied, else centroid columns; pass --include-rescue
# or --rescue to opt in to sequence-mutating PROSS / SERp / Cys-scrub variant synthesis)
pvault audit \
  --vault pfam_seed.pvault \
  --p3d structures.p3d \
  --family PF00001 \
  --fasta candidate_complex.fasta \
  --intent cytosolic \
  --pairing operon \
  --max-active-cols 48 \
  --batch-fasta candidates.fasta \
  --dms-window 1..32 \
  --top-k 16 \
  --json
```

`pvault audit` supports both cluster-pinned and *de novo* / multi-chain FASTA constructs (`--fasta` or `--construct-seq`, up to `16` chains / `16,384 aa`) and flattens `--json` directly onto the canonical 4-surface `ConstructAuditReportDto` (`status: "pass" | "warning" | "error"`, `error_count`, `warning_count`, `info_count`, `pass_count`, `skipped_count`, sorted `diagnostics` with `construct_state` (including `PARALOGOUS_SUBUNIT_COMPETITION`), 1-based per-chain `chains` with `buffer_audit` + `cropped_buffer_audit`, non-mutating 3D-anchored `wt_cropped_core`, opt-in `--include-epistasis` per-chain `epistasis`, and opt-in `--include-rescue` / `--rescue` mutagenic `recommended_variants`, plus `shared_pdb_assemblies` (`subunit_mappings`), optional `batch_leaderboard` and `dms_window`, `vault`, and optional `cluster_id` / `exported_path` / `exported_bytes` when `--output` is supplied) across **9 diagnostic categories** (`input_validation`, `cleavage_and_termini`, `topology_and_intent`, `buffer_and_isoelectric`, `chemical_liability`, `surface_and_disulfide`, `evolutionary_epistasis`, `multimer_co_evolution`, and `structural_novelty`) and **5 severity tiers** (`error`, `warning`, `info`, `pass`, and `skipped`).

---

## 2. Sub-Millisecond Accession & Architecture Lookup (`lookup`)

```bash
# Exact accession or prefix lookup (--format fasta | json | tsv)
pvault lookup --vault pfam_seed.pvault --accession "P00533"
pvault lookup --vault pfam_seed.pvault --prefix "EGFR_" --limit 20 --format json

# Match all domain slices for a UniProt stem or reconstruct N-to-C domain architecture
pvault lookup --vault pfam_seed.pvault --stem "P00533"
pvault lookup --vault pfam_seed.pvault --domains "P00533" --format json

# Exact 0-based ordinal SeqId or 64-bit SeqHash64 ungapped sequence lookup
pvault lookup --vault pfam_seed.pvault --seq-id 42
pvault lookup --vault pfam_seed.pvault --seq-exact "MKTIIALSYIFCLVFA..."
```

---

## 3. SQL-Style 4-Tier Metadata, Biophysics & 3D Filtering (`filter`)

```bash
# Filter by NCBI Taxonomy, species, biological terminus intactness,
# length, sequence biophysics (pI, GRAVY, charge), and companion .p3d quality
# (--float-precision defaults to quantized; pass --float-precision exact for .pvpack float refinement)
pvault filter \
  --vault pfam_seed.pvault \
  --p3d structures.p3d \
  --where "tax_id = 9606 AND species ~= 'HUMAN' AND has_intact_n_term = true AND len IN 100..500 AND gravy < 0.0 AND plddt >= 80" \
  --float-precision quantized \
  --offset 0 \
  --limit 50 \
  --format json

# Inspect the zero-scan physical query plan (Tier-0 cardinality_hint, .p3d schedule &
# est_p3d_survival_permille, OR est_survival_permille, and or_top_k_pushdown_eligible)
pvault filter \
  --vault pfam_seed.pvault \
  --p3d structures.p3d \
  --where "(gravy >= 1.5 AND cys = 0) OR (cofactor = 'ZN' AND plddt >= 85)" \
  --sort gravy_desc \
  --limit 25 \
  --explain

# Execute full FROM ... [UNION ...] [WHERE ...] [ORDER BY ...] [LIMIT ...] [OFFSET ...]
# [PRECISION QUANTIZED|EXACT] [SELECT ...] statements targeting named vaults, multi-vault UNIONs,
# or standalone .p3d chains (`FROM structures`) with true SELECT column projection in JSON & TSV
pvault query \
  "FROM sprot2503 UNION pfam_a WHERE chain(source = 'wwpdb' AND resolution <= 2.0) ORDER BY resolution_asc LIMIT 25 PRECISION QUANTIZED SELECT accession, len, tax_id" \
  --data-dir ./data \
  --format json

pvault query \
  "FROM structures WHERE chain(plddt >= 80.0 AND triad = 'C#1-C#2:3.0..6.8, C#1-H:3.0..6.8') ORDER BY plddt_desc LIMIT 20" \
  --p3d structures.p3d \
  --explain
```

---

## 4. Homology, PROSITE/ELM Motif & 3Di Structural Search (`search`)

```bash
# Two-stage Open Syncmer + SWAR Gotoh affine-gap DP sequence homology search
pvault search \
  --vault pfam_seed.pvault \
  --seq "MKTIIALSYIFCLVFA..." \
  --min-id 35 \
  --min-cov 70 \
  --max-eval 1e-5 \
  --entropy-weighted \
  --two-pass \
  --format m8

# PROSITE or ELM regular expression / NFA motif scan
# (--prosite-scan-mode defaults to `deep` for exact all-member verification; pass `centroid_fast` for strict centroids-only scan)
pvault search \
  --vault pfam_seed.pvault \
  --pattern "[LIVM]-x(2)-G-{P}-[ST]" \
  --prosite-scan-mode deep \
  --where "tax_id = 9606" \
  --json

# Foldseek-style State3Di-v2 structural homology search against a .p3d or .pvault
# (supports 67-field --where, --min-pct-id [default 0], --min-pct-id-3di [default 0],
# --min-cov, --max-e-value, --min-plddt, --max-b-factor, and --dedup-by-protein)
pvault search \
  --vault structures.p3d \
  --chain-3d "AF-P00533-F1" \
  --where "source != 'custom'" \
  --min-pct-id-3di 30 \
  --max-b-factor 30.0 \
  --dedup-by-protein \
  --json
```

---

## 5. MSA Materialization & Subsampling (`msa`)

```bash
# Export an .a3m alignment filtered by WHERE clause, column slice, SDP rules, and diversity subsampling
pvault msa \
  --vault pfam_seed.pvault \
  --family PF00001 \
  --where "tax_id = 9606" \
  --cols 0..120 \
  --subsample "hhfilter:90:128" \
  --sdp "189D, 216G, !226A" \
  --headers accession \
  --output pf00001_human.a3m
```

---

## 6. Ancestral Sequence Reconstruction (`asr`), 3D Geometry (`measure-3d`) & PDB Export (`export-pdb`)

```bash
# Compute Neighbor-Joining / UPGMA phylogeny and reconstruct ancestral sequence at node 0
pvault asr \
  --vault pfam_seed.pvault \
  --family PF00001 \
  --algorithm nj \
  --model blosum62 \
  --node 0 \
  --json

# Measure local anchored NeRF Cα/Cβ distances (1-based --pairs), 3Di states, or batch 3D active-site constellations
# (position-anchored constellation tokens such as 57H-102D:2.5..6.0@CB use canonical 1-based sequence coordinates)
pvault measure-3d \
  --vault structures.p3d \
  --accession "AF-P00533-F1" \
  --pairs "10:45,22:88" \
  --json

pvault measure-3d \
  --vault structures.p3d \
  --constellation "S-H:2.5..5.5, H-D:2.5..5.0" \
  --where "plddt >= 85" \
  --limit 25 \
  --json

# Reconstruct and export explicit atomistic backbone + Cβ coordinates as a standard PDB file
pvault export-pdb \
  --vault structures.p3d \
  --accession "AF-P00533-F1" \
  --state 0 \
  --output P00533.pdb
```

---

## 7. ColabFold Monomer & Multimer Synthesis (`colabfold`) & MCP Server (`serve-mcp`)

```bash
# Synthesize a ColabFold-compatible .tar.gz bundle (uniref.a3m, pair.a3m, pdb70.m8;
# --mode paired requires >= 2 FASTA chains and suppresses template search;
# --pass-mode defaults to two_pass [or fast | adaptive | three_pass])
pvault colabfold \
  --vault uniref30.pvault \
  --env-vault colabfold_envdb.pvault \
  --p3d structures.p3d \
  --fasta complex_query.fasta \
  --output colabfold_msa.tar.gz \
  --pairing operon \
  --pass-mode two_pass \
  --mode all

# Start the JSON-RPC 2.0 Model Context Protocol (MCP) server over stdio
pvault serve-mcp \
  --vault pfam_seed.pvault \
  --p3d structures.p3d
```

For ingestion and training subcommands (`ingest`, `ingest-taxonomy`, `ingest-3d`, `merge-3d`, and `train-3di`), see [**Ingestion & Dataset Setup (`ingestion.md`)**](ingestion.md).
