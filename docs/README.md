# `pvault` Documentation

Welcome to the `pvault` user and developer documentation. This directory provides guides, walkthroughs, and reference material for building, ingesting, querying, and serving `.pvault` sequence vaults and `.p3d` 3D structure vaults.

## Guides & Walkthroughs

1. [**Ingestion & Dataset Setup (`ingestion.md`)**](ingestion.md)
   - Preparing `.pvault` containers from Stockholm (`.sto`/`.sto.gz`), `.a3m`, `.a3m.tar.gz`, `FASTA + cluster.tsv`, MMseqs2 `.ffdata`/`.ffindex`, and ColabFold 4-file TSV quartets.
   - Preparing `.p3d` 3D Structure Vaults from PDB, mmCIF/ModelCIF, and AlphaFold `.tar` bundles.
   - Embedding dataset provenance and license metadata (`CC0-1.0`, `CC-BY-4.0`, etc.).
2. [**CLI Reference & Walkthrough (`cli-guide.md`)**](cli-guide.md)
   - Sub-millisecond sequence and domain-architecture lookups (`lookup`).
   - Taxonomic, species, length, and 3D quality filtering (`filter`).
   - Homology, PROSITE motif, and `3Di` structural searches (`search`).
   - Ancestral Sequence Reconstruction (`asr`), epistatic fitness (`inspect`), 3D geometry (`measure-3d`), and ColabFold MSA synthesis (`colabfold`).
3. [**MCP Server & Agent Integration (`mcp-server.md`)**](mcp-server.md)
   - Connecting AI agents (Claude Desktop, Cursor, Gemini CLI, custom MCP clients) to `pvault serve-mcp`.
   - Multi-vault routing, RoaringBitmap handle chaining, and the `< 4096 B` response guarantee.
4. [**Container Architecture & Binary Formats (`architecture.md`)**](architecture.md)
   - Overview of the `.pvault` (v6) and `.p3d` (v1) zero-copy `mmap` section layouts and companion cold packs (`.pvpack` / `.p3d.pack`).
