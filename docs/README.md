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
   - MSA materialization (`msa`), Ancestral Sequence Reconstruction (`asr`), 3D geometry & constellation scanning (`measure-3d`), PDB reconstruction (`export-pdb`), ColabFold multimer synthesis (`colabfold`), zero-shot DMS & variant scoring (`score-dms`, `score-variants`), multi-mutant optimization (`optimize-construct`), mass-spec proteoform matching (`ms`), standalone 4-in-1 topology/localization prediction (`topo`), and MCP serving (`serve-mcp`).
3. [**MCP Server & Agent Integration (`mcp-server.md`)**](mcp-server.md)
   - Connecting AI agents (Claude Desktop, Cursor, Gemini CLI, custom MCP clients) to `pvault serve-mcp`.
   - Multi-vault routing, `RoaringBitmap` handle chaining, and the `< 16,384 B` bounded response guarantee across all 9 consolidated MCP tools and 4 curated prompts.
4. [**Container Architecture & Binary Formats (`architecture.md`)**](architecture.md)
   - Overview of the `.pvault` (`PVAULT31`) and `.p3d` (v6 `PVAULT32`) zero-copy `mmap` section layouts, companion cold packs (`.pvpack` `PVPACK11` / `.p3d.pack`), and sidecars (`.p3d.p1d`, `dom.pdom`, `tax.pvtax`, `<vault>.p3djoin`).
5. [**`pvault-VEP` Model Card (`pvvep-model-card.md`)**](pvvep-model-card.md)
   - Self-supervised dual-tower Potts + Hopfield architecture, zero-parameter Bayesian Product-of-Experts fusion, unified substitution and indel scoring, ProteinGym v1.3 & post-2024/2025 blind holdout results, `SHA-256` checksums, and `CC-BY-NC-4.0` licensing.
6. [**`pvault-Topo` Model Card (`pvtopo-model-card.md`)**](pvtopo-model-card.md)
   - `<30%`-ID homology-quarantined 5-fold 4-in-1 Global FiLM ConvNeXt + 23-state Latent-CS semi-Markov `D_min = 15` CRF (`18`-state `*_CS` decode) + `LOC10` / `MemAssoc4` subcellular localization predictor (`PVTOPO05`) trained on commercial-clean experimental corpora, Phase D OOF benchmarks, `SHA-256` checksums, and `CC-BY-NC-4.0` licensing.
