# `pvault` Documentation

Welcome to the `pvault` user and developer documentation. This directory provides guides, walkthroughs, and reference material for building, ingesting, querying, and serving `.pvault` (`PVAULT31`) sequence vaults and `.p3d` (v6) 3D structure vaults.

## Guides & Walkthroughs

1. [**Ingestion & Dataset Setup (`ingestion.md`)**](ingestion.md)
   - Preparing `.pvault` containers (`pvault ingest`) from Stockholm (`.sto`/`.sto.gz`), `.a3m`, `.a3m.tar.gz`, `FASTA + --clusters-tsv`, MMseqs2 `.ffdata`/`.ffindex`, and ColabFold 4-file TSV quartets.
   - Preparing `.p3d` 3D Structure Vaults (`pvault ingest-3d`), zero-redecode vault merging (`pvault merge-3d`), domain sidecar upgrades (`pvault refresh-pdom`), taxonomy sidecars (`pvault ingest-taxonomy`), `State3Di-v2` structural alphabet training (`pvault train-3di`), and zero-leakage tri-modal topology training shard extraction (`pvault extract-topo-train`).
   - Embedding dataset provenance and license metadata (`CC0-1.0`, `CC-BY-4.0`, etc.).
2. [**CLI Reference & Walkthrough (`cli-guide.md`)**](cli-guide.md)
   - Vault & cluster inspection (`inspect`) and unified pre-flight construct & DMS audit (`audit`).
   - Sub-millisecond sequence, UniProt stem, `SeqHash64`, and 1D domain-architecture lookups (`lookup`).
   - SQL-style 4-tier metadata, biophysical, and 3D structural quality querying (`query`).
   - Sequence homology, PROSITE/ELM motif, and `State3Di-v2` 3D structural searches (`search`).
   - MSA materialization (`msa`), Ancestral Sequence Reconstruction (`asr`), 3D geometry & constellation scanning (`measure-3d`), PDB reconstruction (`export-pdb`), ColabFold multimer synthesis (`colabfold`), zero-shot DMS scoring (`score-dms`), and MCP serving (`serve-mcp`).
3. [**MCP Server & Agent Integration (`mcp-server.md`)**](mcp-server.md)
   - Connecting AI agents (Claude Desktop, Cursor, Gemini CLI, custom MCP clients) to `pvault serve-mcp`.
   - Multi-vault routing, `RoaringBitmap` handle chaining, and the `< 16,384 B` bounded response guarantee across all 8 consolidated MCP tools.
4. [**Container Architecture & Binary Formats (`architecture.md`)**](architecture.md)
   - Overview of the `.pvault` (`PVAULT31`) and `.p3d` (v6 `PVAULT32`) zero-copy `mmap` section layouts, companion cold packs (`.pvpack` `PVPACK11` / `.p3d.pack`), and sidecars (`.p3d.p1d`, `dom.pdom`, `tax.pvtax`, `<vault>.p3djoin`).
5. [**`pvault-VEP` Model Card & Release History (`pvvep-model-card.md`)**](pvvep-model-card.md)
   - 100% zero-OOF, `0%`-GEMME zero-aux dual-tower architecture (`Struct3dTowerV4` + `EvoTowerV6`, `PoE-F1` fusion), `C2` `UnifiedMdi` sub+indel scoring, ProteinGym v1.3 & post-2024/2025 blind results, `SHA-256` checksums, licensing (`CC-BY-NC-4.0`), and `v1.0 → v8.2` release/ablation history.
6. [**`PVTOPO` Model Card (`pvtopo-model-card.md`)**](pvtopo-model-card.md)
   - Axis-5 homology-quarantined 5-fold tri-modal dilated ConvNeXt + semi-Markov `D_min = 10` 13-state CRF topology & signal peptide predictor (`PVTOPO01` v3), blind `uniprot_signal_peptide` & `DeepTMHMM` benchmarks, `SHA-256` checksums, and usage.
