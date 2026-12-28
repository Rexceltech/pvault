# CLI Reference & Walkthrough

The `pvault` binary provides **27 subcommands** (`ingest`, `ingest-taxonomy`, `ingest-3d`, `merge-3d`, `refresh-pdom`, `export-pdb`, `inspect`, `audit`, `lookup`, `query`, `asr`, `contrast`, `msa`, `search`, `measure-3d`, `colabfold`, `serve-mcp`, `train-3di`, `extract-topo-train`, `extract-vep-train`, `extract-vep-targets`, `extract-gemme34-sidecar`, `score-dms`, `score-variants`, `optimize-construct`, `ms`, and `topo`) for building, inspecting, searching, slicing, training, and serving `.pvault` and `.p3d` containers.

---

## 1. Vault Inspection (`inspect`) & Unified Pre-Flight Construct Audit (`audit`)

```bash
# Vault-wide overview (section sizes, bits/residue, provenance)
pvault inspect --vault pfam_seed.pvault --json

# Inspect a specific cluster by numeric ID or Pfam family accession
pvault inspect --vault pfam_seed.pvault --cluster-id 0
pvault inspect --vault pfam_seed.pvault --family PF00001

# Inspect a multi-cluster union filtered by WHERE (3Di-anchored in the <30%-ID twilight zone;
# auto-anchors on largest surviving cluster or honors optional --anchor <cluster_id|family>)
pvault inspect --vault uniref30.pvault --p3d structures.p3d \
  --where "cluster_id IN (10, 42)" --anchor 10 --json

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
# --fasta/--construct-seq is supplied, else centroid columns)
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

`pvault audit` supports both cluster-pinned and *de novo* / multi-chain FASTA constructs (`--fasta` or `--construct-seq`, up to `16` chains / `16,384 aa`, with `--parent <ACCESSION_OR_SEQ>` polymorphic wild-type anchoring, optional `--host e_coli|mammalian|insect|yeast`, `--detail summary|standard|full`, and optional coding-DNA I/O via `--dna-input-mode`, `--emit-dna`, `--emit-dna-gb <path>`, and `--emit-dna-csv <path>`). Stage-0 ingress automatically strips leading UTF-8 BOMs (`\u{feff}`) across FASTA, raw sequence, `--parent`, and `--batch-fasta` inputs and fails closed on 3-letter IUPAC amino-acid notation (`Met-Ala-Gly...`) without false positives on gapped 1-letter sequences. Under `--detail summary`, inline `dna` payloads compact heavy base sequences and edit arrays (`dna_spilled: true`) while preserving synthesis QC & hazard spans, and `--emit-dna-gb` / `--emit-dna-csv` still write full lossless GenBank/CSV files atomically. `--json` flattens directly onto the canonical 4-surface fact-normalized `ConstructAuditReportDto` (`audit_scope`, `audit_checks` ledger [8 core keys: `input_and_translation`, `leader_and_host`, `cleavage_and_proteases`, `topology_and_fold`, `disulfides_and_surface_3d`, `cofactors_and_metals`, `buffer_and_pi`, `mutational_fitness` + optional `quaternary_and_assembly` on multimers], `template_caveats[]`, bidirectional `evidence_coverage: { homology: "none" | "shallow" | "deep", domains: "none" | "mapped", structure_3d: "none" | "partial" | "full" }`, `detected_conflicts`, `partial_checks`, `not_evaluated_checks`, `observation_count`, `skipped_count`, `conflicts[]` [deterministic incompatibilities], `observations[]` [factual non-prescriptive notes, including `ORPHAN_UNVERIFIED_NOVEL_FOLD` and `PARALOGOUS_SUBUNIT_COMPETITION`], `skipped[]` [absent or inapplicable modalities with exact bijection to `partial`/`not_evaluated` ledger entries and grouped `chain_ids[]` rollup], multi-site `spans[]`, 1-based per-chain `chains` with `evidence_coverage`, `buffer_audit`, `cleavage_profile` [nullable `expressed_mw_da`/`mature_mw_da` on ambiguous `B`/`Z`/`J`/`X`], factual `unmodeled_3d_spans`, factual `nglyc_sequon_spans`, 3D `surface_audit` template provenance (`template_accession`, `template_source`, `template_coverage_pct`, `template_target_coverage_pct`, disulfides, exposed/buried free cysteines, metal-coordinated residues, `max_sap_8a`), opt-in `--include-epistasis` per-chain `epistasis`, `shared_pdb_assemblies` (`subunit_mappings` with optional superposed `tm_score` / `max_tm_score`), optional hoisted `batch_leaderboard_meta` + unit-homogeneous calibrated nats ($\ln$) 3-axis `batch_leaderboard` (`rank` on `scored` rows only, `status`, `evo_delta_e`, `delta_e_epistatic`, `struct3d_delta_e`, `composite_score`, `unscored_positions`, compact 3D `site`) and `dms_window` (`locked_positions`, `unaligned_positions`), `vault`, and optional `cluster_id` / `exported_path` / `exported_bytes` when `--output` is supplied) across **9 diagnostic categories** (`input_validation`, `cleavage_and_termini`, `topology_and_intent`, `buffer_and_isoelectric`, `chemical_liability`, `surface_and_disulfide`, `evolutionary_epistasis`, `multimer_co_evolution`, and `structural_novelty`).

> **Scientific Scope & Exactness Note**: Primary sequence physics (`mw` incl. `U = 150.04 Da`, vault `BiophysicsSummaryDto::a280_01pct` using ExPASy ProtParam oxidized cystines vs. reduced `pi`/`net_charge_ph74`, `gravy`, and strictly reduced Construct Audit `mature_a280_molar` and 1D Bjellqvist `buffer_audit` `pI`/charge curves — with 3D-verified disulfide suppression of false `ISOELECTRIC_CRASH_PH74` alerts on oxidizing constructs and reduced-vs-max-oxidized uncertainty notes when 3D is absent), `.p3d` Kabsch–Sander H-bond DSSP, and BioLiP2 `PV3DCOF2` heavy-atom donor-chemistry holo-ligand filtering are deterministic arithmetic/backbone geometry. Factual `nglyc_sequon_spans` on TM-bearing non-cytosolic constructs enforce Nilsson & von Heijne (1993) / Popov et al. (1997) ER OST membrane clearance (`>= 14 aa` N-flank / `>= 12 aa` C-flank, excluding TM-embedded sequons even when `tm_orientation == "indeterminate"`). 3D disulfide, metal-Cys/His (including 3-Cys `[4Fe-4S]` recovery and `>= 10%` cross-PDB metal consensus), unmodeled 3D coordinate / AFDB `pLDDT < 50` span inventories, `SAP-8Å` patch, and active-site constellation checks are evaluated on the matched wild-type `.p3d` template without mutant sidechain repacking or refolding. Sequence/MSA predictors (Sec/SPI signal peptide, Hessa $\alpha$-TM helices excluding outer-membrane $\beta$-barrels, `MARCOIL-64` MRF-HMM coiled-coils, evolutionary $\Delta E$ / Durbin profile-HMM indels, and `State3Di-v2` structural search) are fast zero-GPU CPU pre-screens; whenever an authoritative modality is absent or inapplicable, `pvault audit` emits an explicit `skipped` diagnostic rather than guessing.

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

## 3. Declarative 4-Tier Metadata, Motif, Biophysics & 3D Query (`query`)

```bash
# Execute full FROM <vault|v1 UNION v2|structures> [WHERE ...] [GROUP BY cluster]
# [ORDER BY ...] [LIMIT ...] [OFFSET ...] [PRECISION QUANTIZED|EXACT] [SELECT ...]
# statements across JSON, TSV, and FASTA outputs (`--histograms` enables summary histograms;
# `--all` streams all matches in chunked O(1) RAM without truncation; `-o` stages atomically)
pvault query \
  "FROM pfam_seed WHERE tax_id = 9606 AND species ~= 'HUMAN' AND has_intact_n_term = true AND len IN 100..500 AND gravy < 0.0 AND plddt >= 80 LIMIT 50 PRECISION QUANTIZED" \
  --vault pfam_seed.pvault \
  --p3d structures.p3d \
  --histograms \
  --format json

# Group filtered sequences by cluster (or scan PROSITE/ELM motifs via `WHERE motif = '...'`)
pvault query \
  "FROM sprot2503 UNION pfam_a WHERE motif = '[LIVM]-x(2)-G-{P}-[ST]' AND tax_id = 9606 GROUP BY cluster ORDER BY matched_members DESC LIMIT 25 SELECT vault, cluster_id, family_name, matched_members" \
  --data-dir ./data \
  --format tsv

# Stream all matching sequences as FASTA to an atomic output file
pvault query \
  "FROM pfam_seed WHERE tax_id = 9606 ORDER BY seq_id_asc" \
  --vault pfam_seed.pvault \
  --all \
  --format fasta \
  --output human_pfam.fasta

# Inspect the zero-scan physical query plan (Tier-0 cardinality_hint, .p3d schedule &
# est_p3d_survival_permille, OR est_survival_permille, and or_top_k_pushdown_eligible)
pvault query \
  "FROM structures WHERE chain(plddt >= 80.0 AND triad = 'C#1-C#2:3.0..6.8, C#1-H:3.0..6.8') ORDER BY plddt_desc LIMIT 20" \
  --p3d structures.p3d \
  --explain
```

---

## 4. Homology & 3Di Structural Search (`search`)

```bash
# Two-stage Open Syncmer + SWAR Gotoh affine-gap DP sequence homology search
pvault search \
  --vault pfam_seed.pvault \
  --seq "MKTIIALSYIFCLVFA..." \
  --min-id 35 \
  --min-cov 70 \
  --max-eval 1e-5 \
  --two-pass \
  --format m8

# Foldseek-style State3Di-v2 structural homology search against a .p3d or .pvault
# (supports 67-field --where including plddt/b_factor/source, --min-pct-id [default 0],
# --min-pct-id-3di [default 0], --min-cov, --max-e-value, and --dedup-by-protein)
pvault search \
  --vault structures.p3d \
  --chain-3d "AF-P00533-F1" \
  --where "source != 'custom' AND b_factor <= 30.0" \
  --min-pct-id-3di 30 \
  --dedup-by-protein \
  --json
```

---

## 5. MSA Materialization & Subsampling (`msa`)

```bash
# Export an .a3m alignment filtered by WHERE clause (including pct_id / cov), column slice, SDP rules, and diversity subsampling
pvault msa \
  --vault pfam_seed.pvault \
  --family PF00001 \
  --where "tax_id = 9606 AND pct_id >= 40 AND cov >= 70" \
  --cols 0..120 \
  --subsample "hhfilter:90:128" \
  --sdp "189D, 216G, !226A" \
  --headers accession \
  --output pf00001_human.a3m
# Export a 3Di-anchored multi-cluster union .a3m (omit --cluster-id/--family; optional --anchor)
pvault msa \
  --vault uniref30.pvault \
  --p3d structures.p3d \
  --where "cluster_id IN (10, 42)" \
  --anchor 10 \
  --headers accession \
  --output union_forms.a3m
```

---

## 6. Ancestral Sequence Reconstruction (`asr`), 3D Geometry (`measure-3d`) & PDB Export (`export-pdb`)

```bash
# Compute BioNJ, UPGMA, or pure-Rust LG+Γ4+F ML-NNI phylogeny (optional fail-closed
# monophyletic --outgroup) and reconstruct ancestral sequence at node 0 (--json includes
# ambiguous_columns and Eick et al. 2017 AltAll sequence at p_top1 < 0.80 && p_alt >= 0.20;
# omit --family and pass --where [--anchor] for 3Di-anchored multi-cluster union phylogeny/ASR)
pvault asr \
  --vault pfam_seed.pvault \
  --family PF00001 \
  --algorithm ml_nni \
  --outgroup "tax_id = 7955" \
  --model lg \
  --node 0 \
  --json

# Run LG+Γ4+F ML-NNI phylogeny, exact aBayes/aLRT branch support, analytical CTMC
# convergence (CSUBST O_C / E_C + BH-FDR), and DIVERGE v4 Type I/II site rate-shift
# scanning (single-cluster, --query cross-cluster, or --where [--anchor] E64 union;
# add --newick-support for numeric aBayes FigTree/iTOL Newick labels)
pvault converge \
  --vault pfam_seed.pvault \
  --family PF00001 \
  --outgroup "OUT_01" \
  --foreground "tax_id = 9606" \
  --background "tax_id = 7227" \
  --algorithm ml_nni \
  --max-leaves 64 \
  --top-k 20 \
  --newick-support \
  --format text

# Contrast two clades within a cluster (or across a multi-cluster union by omitting
# --target and optionally passing --anchor <cluster_id|family>) for SDPs:
# taxonomy-DFS + intact-termini stratified sampling, Ekeberg 80%-ID reweighted JSD/MI,
# Neff-calibrated Wilks G-test + Benjamini-Hochberg FDR, and optional 3D Moran's I /
# PV3DCOF2 active-site proximity when --p3d is provided
pvault contrast \
  --vault pfam_seed.pvault \
  --p3d structures.p3d \
  --target PF00001 \
  --where-a "tax_id = 9606" \
  --where-b "tax_id = 7227" \
  --top-k 20 \
  --min-occupancy 0.5 \
  --format text

# Measure local anchored NeRF Cα/Cβ distances (1-based --pairs), 3Di states, or single-structure 3D constellations
# (for vault-wide 3D constellation screening, use `pvault query "FROM structures WHERE triad = '...'"`)
pvault measure-3d \
  --vault structures.p3d \
  --accession "AF-P00533-F1" \
  --pairs "10:45,22:88" \
  --constellation "S-H:2.5..5.5, H-D:2.5..5.0" \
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
# Synthesize a ColabFold-compatible .tar.gz bundle (uniref.a3m, optional
# bfd.mgnify30.metaeuk30.smag30.a3m, optional pair.a3m, pdb70.m8, up to 4
# <pdb4_lower>.cif templates/chain, and msa.sh; output format auto-selects
# standalone NUL-free .a3m when --output ends in .a3m, else POSIX USTAR .tar.gz).
# Flags:
#   --mode all|unpaired|paired     (default: all; see CLI vs HTTP note below)
#   --max-seqs <N>                 (default: 10000; capped at 16384 filtered)
#   --pairing greedy|operon        (default: greedy; alias: best)
#   --subsample <SPEC>             (optional: top, diverse, hhfilter:90:128, afcluster:4:0)
#   --pass-mode fast|adaptive|two_pass|three_pass  (default: two_pass; conflicts with --two-pass)
#   --two-pass                     (forces two-pass PSSM expansion; conflicts with --pass-mode)
pvault colabfold \
  --vault uniref30.pvault \
  --env-vault colabfold_envdb_2023.pvault \
  --p3d structures.p3d \
  --fasta complex_query.fasta \
  --output colabfold_msa.tar.gz \
  --max-seqs 10000 \
  --pairing operon \
  --pass-mode two_pass \
  --mode all

# Start the JSON-RPC 2.0 Model Context Protocol (MCP) server over stdio
pvault serve-mcp \
  --vault pfam_seed.pvault \
  --p3d structures.p3d
```

> **CLI `--mode all` vs. HTTP `mode=all` Note**: On the local `pvault colabfold` CLI, `--mode all` intuitively enables both unpaired and paired synthesis whenever `--fasta` contains `>= 2` chains and includes environmental synthesis whenever `--env-vault` (or a second `--vault` path) is provided; `--mode unpaired` forces unpaired primary-vault synthesis only, and `--mode paired` requires `>= 2` chains and suppresses templates and envdb (`pair.a3m` + `pair.sh` only). By contrast, HTTP `POST /ticket/msa` and `POST /api/v1/colabfold/msa` follow upstream `api.colabfold.com` wire semantics where `mode=all` means UniRef30-only unpaired synthesis (and `mode=env` requests environmental MSAs).

---

## 8. Zero-Shot DMS & Clinical Variant Scoring (`score-dms`)

Evaluate ProteinGym-compatible deep mutational scanning (DMS) or clinical substitution/indel manifests in either **standalone** (`.a2m`/`.a3m` + optional `.pdb`/`.cif`) or **vault** (live `.pvault` + optional `.p3d`) mode.

Each invocation writes strict 2-column CSVs (`mutant,<score_column>` for substitutions; `mutated_sequence,<score_column>` for indels, defaulting to `pvault_score`) and reports the resolved `PVVEP08` runtime status (`loaded` or `disabled_by_flag`). Modes are strictly isolated:

- `--mode standalone` accepts `--msa-dir` and optional `--pdb-dir` (forbids `--p3d-vault` / `--p3d` and never invokes `State3Di` structural MSA augmentation).
- `--mode vault` accepts `--vault`/`--sprot-vault`/`--pfam-vault`/`--env-vault` and optional `--p3d-vault` (forbids `--pdb-dir`).
- `score-dms` uses the pure-Rust zero-copy `PVVEP08` dual-tower neural engine (`Struct3dTowerV4` + `EvoTowerV6` + `C2` `UnifiedMdi` unified sub+indel scoring, 0-parameter `PoE-F1` fusion), resolving weights fail-closed via `--vep-model`, `PVAULT_VEP_MODEL`, or `<vault_dir>/models/pvvep08_v82_poe_c2_fold1.pvvep`. Pass `--msa-only` to force zero 3D file opens (ignoring `.p3d` / `--pdb-dir`).

```bash
# Mode A (Structure & MSA): Standalone .a2m/.a3m MSAs + AF2/PDB structures + PVVEP08
pvault score-dms \
  --mode standalone \
  --track dms-subs \
  --reference DMS_substitutions.csv \
  --assays-dir assays/ \
  --msa-dir DMS_msa_files/ \
  --pdb-dir structures/ \
  --pdb-source predicted \
  --vep-model models/pvvep08_v82_poe_c2_fold1.pvvep \
  --out-dir scores_standalone/

# Mode A (Pure MSA): Separate run forcing zero 3D file opens
pvault score-dms \
  --mode standalone \
  --track dms-subs \
  --reference DMS_substitutions.csv \
  --assays-dir assays/ \
  --msa-dir DMS_msa_files/ \
  --msa-only \
  --vep-model models/pvvep08_v82_poe_c2_fold1.pvvep \
  --out-dir scores_standalone_msa_only/

# Mode B (Structure & MSA): Live vault retrieval + structures.p3d + PVVEP08
pvault score-dms \
  --mode vault \
  --track dms-subs \
  --reference DMS_substitutions.csv \
  --assays-dir assays/ \
  --vault uniref30.pvault \
  --sprot-vault sprot.pvault \
  --pfam-vault pfam_a.pvault \
  --p3d-vault structures.p3d \
  --vep-model models/pvvep08_v82_poe_c2_fold1.pvvep \
  --out-dir scores_vault/

# Mode B (Pure MSA): Live sequence vaults only (zero .p3d, zero State3Di)
pvault score-dms \
  --mode vault \
  --track dms-subs \
  --reference DMS_substitutions.csv \
  --assays-dir assays/ \
  --vault uniref30.pvault \
  --sprot-vault sprot.pvault \
  --pfam-vault pfam_a.pvault \
  --msa-only \
  --vep-model models/pvvep08_v82_poe_c2_fold1.pvvep \
  --out-dir scores_vault_msa_only/
```

### `pvault score-variants`

Score missense substitutions, multi-mutants (exact Potts `(h_i, J_ij)` + Hopfield epistasis), in-frame deletions/insertions, and nonsense truncations (`Q150*`) in calibrated physical nats — including automatic full-backbone windowed streaming on `L > 2048` giant chains. Accepts `--accession`, `--seq`, `--fasta`, or `--pdb` alongside `--variants` (inline list, CSV, TSV, JSON, or protein-HGVS-annotated VCF with `INFO` `HGVSp`/`CSQ`/`ANN` `p.` tags) and emits `table`, `json`, or `csv`.

```bash
pvault score-variants \
  --pdb target.pdb \
  --variants "A45V,A45V:K112E,del54-56,ins54_GG,Q150*" \
  --vep-model models/pvvep08_v82_poe_c2_fold1.pvvep \
  --format table
```

### `pvault optimize-construct`

Propose diverse, epistatically optimal multi-mutant constructs in a single `PVVEP08` pass (Potts `(h_i, J_ij)` + Global Rank-`R` Hopfield modes) with automatic functional site locking (`--auto-lock-functional` default ON: catalytic active sites, `PV3DCOF2` metal/cofactor contacts, intrachain disulfides, oligomeric interfaces, and apo-metal sites) and fast hoisted 1D/3D biophysical developability cross-checks (`--no-developability` to disable). Supports `--strategy beam|mcmc|beam-then-mcmc`, `--min-muts`, `--max-muts`, `--lock-sites`, `--allowed-aas`, `--top-k`, `--min-hamming`, `--seed`, `--intent`, `--host`, and `--format table|json|fasta`.

```bash
pvault optimize-construct \
  --pdb target.pdb \
  --min-muts 1 \
  --max-muts 3 \
  --lock-sites "42,67-70" \
  --strategy beam-then-mcmc \
  --top-k 10 \
  --vep-model models/pvvep08_v82_poe_c2_fold1.pvvep \
  --format table
```

### `pvault ms`

Offline exact intact-mass proteoform matching, positive-ion ESI `m/z` charge-state ladders, Fernández de la Mora (2000) Native-MS holo-complex stoichiometry (`1..=12` oligomers + canonical cofactors `ZN`, `MG`, `CA`, `FES`, `SF4`, `HEM`, `NAD`, `FAD`, `FMN`, `ATP`, `GDP`), deterministic 7-protease proteolytic digestion (`trypsin`, `lys_c`, `chymotrypsin`, `glu_c`, `asp_n`, `arg_c`, `cn_br` with `-48.0034 Da` homoserine lactone), LC-MS blind-spot auditing with alternate-protease recommendations, and cleavage-aware variant-panel diagnostic peptide diffs (`I↔L`, `K↔Q`, `N↔D`/`Q↔E`). Also available opt-in on `pvault audit --observed-mass <DA> --digest <PROTEASE>`.

```bash
pvault ms \
  --seq MGSSHHHHHHSSGLVPRGSHMQIFVKTLTGKTITLEVEPSDTIENVKAK \
  --observed-mass 5571.2 \
  --digest trypsin \
  --missed-cleavages 1 \
  --oligomer 2 \
  --cofactors ZN \
  --mutations "v1=I23L,v2=K26Q" \
  --format json
```

### `pvault topo`

Standalone 4-in-1 `PVTOPO05` (`SignalP 6` + `TargetP 2` + `DeepTMHMM` + `DeepLoc 2.1`) signal/transit peptide, α-helical transmembrane, β-barrel OMP topology, and 10-compartment subcellular localization predictor. Runs 100% vault-free in 1D mode (requiring only `pvtopo05_5fold.pvtopo`) or upgrades automatically under `--mode auto` to `1D+MSA` when `--vault <path>` is supplied and `1D+MSA+3D` when both `--vault <path>` and `--p3d <path>` are supplied. Streams arbitrary multi-sequence FASTA files or `stdin` (`-`) in bounded Rayon-parallel chunks with deterministic input-order output (`--format tsv|3line|json`, `--json`, and atomic `--output <path>`).

```bash
# Vault-free 1D batch prediction (TSV or DeepTMHMM-style .3line)
pvault topo proteins.fasta --topo-model models/pvtopo05_5fold.pvtopo --format tsv
pvault topo proteins.fasta --format 3line --output predictions.3line

# Automatic trimodal 1D+MSA+3D prediction with mounted vaults and taxonomy
pvault topo proteins.fasta \
  --vault data/uniref30.pvault \
  --p3d data/structures.p3d \
  --tax data/tax.pvtax \
  --mode auto \
  --lineage auto \
  --json
```

For ingestion and training subcommands (`ingest`, `ingest-taxonomy`, `ingest-3d`, `merge-3d`, `train-3di`, `extract-topo-train`, `extract-vep-train`, `extract-vep-targets`, and `extract-gemme34-sidecar`), see [**Ingestion & Dataset Setup (`ingestion.md`)**](ingestion.md).
