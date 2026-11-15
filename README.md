# `pvault` — Zero-Copy Referential Proteome & 3D Structure Engine

`pvault` is a pure-Rust, zero-copy referential compression, indexing, and structural homology engine for massive protein sequence clusters (`.pvault`) and 3D macromolecular conformational ensembles (`.p3d`).

Licensed under **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**.

---

## Highlights

- **Referential Sequence Compression (`.pvault`)**: Stores homologous MSA clusters as 5-bit packed centroids plus BLOSUM62/entropy-conditioned 32-bit rANS delta streams (`~1.0–1.5 bits/residue` across Pfam and UniRef30), queryable directly via `mmap` without decompression of the full archive.
- **Orthogonal 3D Structure Vaults (`.p3d`)**: Compresses backbone kinematics via periodic rigid-body anchors (`ANCHOR_STRIDE = 16`) and NeRF v2 torsion/bond-angle residuals (`< 0.10 Å` backbone RMSD), paired with precomputed Foldseek-compatible `3Di` structural states.
- **Sub-Millisecond & Streaming Queries**:
  - Two-stage context-free Open Syncmer (`k = 7, s = 2, t = 2`) + SWAR Gotoh affine-gap DP homology search with Karlin-Altschul statistics and local sliding-window compositional bias correction.
  - Foldseek-style `3Di` structural homology search and joint `1D + 3Di` alignment.
  - Sub-millisecond accession, prefix, stem, sequence-hash (`SeqHash64`), and multi-domain architecture lookup.
  - Clade-specific conservation ($N_{\text{eff}}$ & Shannon entropy), Neighbor-Joining / UPGMA phylogenetic trees, Felsenstein + Fitch Ancestral Sequence Reconstruction (ASR), and $\text{MI}_{\text{APC}}$ co-evolutionary epistasis.
  - Monomer and multimer (`pair.a3m` + `uniref.a3m` + `pdb70.m8`) ColabFold MSA bundle synthesis.
- **Agent-Native MCP Server (`pvault-mcp` / `pvault serve-mcp`)**: Built-in JSON-RPC 2.0 `stdio` Model Context Protocol server exposing 8 consolidated scientific tools with stateful handle chaining and a hard `< 16,384 B` (`16 KiB`) response size ceiling to prevent LLM context-window blowouts.

---

## Workspace Crates

| Crate | Package Name | Responsibility |
| :--- | :--- | :--- |
| `crates/core` | `pvault-core` | Domain types (`Residue`, `State3Di`, `SequenceDelta`), 5-bit packing, SIMD/SWAR kernels, Gotoh affine-gap DP, PROSITE NFA, Elias-Fano directories |
| `crates/codec` | `pvault-codec` | 32-bit rANS entropy encoder/decoder (`RANS_PROB_BITS = 12`), $O(1)$ decode LUTs, BLOSUM62 + column-entropy conditioned CDF tables |
| `crates/3d` | `pvault-3d` | NeRF v2 forward/inverse backbone kinematics (`ANCHOR_STRIDE = 16`), Horn $SO(3)$ quaternion eigensolver, TM-score, $C_\alpha$-lDDT, `3Di` state extraction, PDB/mmCIF parser |
| `crates/storage` | `pvault-storage` | `.pvault`/`.pvpack` and `.p3d`/`.p3d.pack` binary formats, `LocalMmapStorage`, `MetadataIndex`, `SyncmerIndex`, `VaultWriter`, `StructureVaultWriter`, and zero-copy `VaultReader` / `StructureVaultReader` |
| `crates/ingest` | `pvault-ingest` | Streaming corpus ingestion for Stockholm, `.a3m`, `.a3m.tar.gz`, MMseqs2 `ffindex`/`ffdata`, `FASTA + cluster.tsv`, and ColabFold 4-file TSV quartets |
| `crates/query` | `pvault-query` | Open Syncmer + SWAR Gotoh homology search, `3Di` structural search, clade conservation ($N_{\text{eff}}$ & Shannon entropy), phylogenetic trees (NJ/UPGMA) & ASR, $\text{MI}_{\text{APC}}$ epistasis & construct fitness, ColabFold multimer pairing, `.a3m` MSA export, and canonical `VaultService<S>` |
| `crates/mcp` | `pvault-mcp` | JSON-RPC 2.0 Model Context Protocol (`stdio`) server enforcing the `< 16,384 B` (`16 KiB`) bounded agentic response invariant across 8 consolidated tools |
| `crates/cli` | `pvault-cli` | Single-node `pvault` CLI (`ingest`, `ingest-3d`, `export-pdb`, `inspect`, `asr`, `lookup`, `filter`, `msa`, `colabfold`, `search`, `measure-3d`, `serve-mcp`) |
| `crates/test-utils` | `pvault-test-utils` | Deterministic synthetic corpus and structure generators for unit and integration testing |

---

## Quick Start

```bash
# Build release binaries (pvault CLI + pvault-mcp server)
cargo build --release

# 1. Ingest a Stockholm or A3M alignment archive into a .pvault container
./target/release/pvault ingest \
  --input Pfam-A.seed.gz \
  --output pfam_seed.pvault \
  --dataset-name "Pfam-A.seed" \
  --license CC0-1.0

# 2. Ingest PDB/mmCIF structures into a companion .p3d 3D Structure Vault
./target/release/pvault ingest-3d \
  --input structures/ \
  --output afdb_swissprot.p3d

# 3. Inspect container layout, compression ratio (bits/residue), and provenance
./target/release/pvault inspect --vault pfam_seed.pvault

# 4. Run two-stage Open Syncmer + affine-gap SWAR DP homology search
./target/release/pvault search \
  --vault pfam_seed.pvault \
  --seq "ACDEFGHIKLMNPQRSTVWY" \
  --min-id 30

# 5. Start the stdio Model Context Protocol (MCP) server for AI agents
./target/release/pvault serve-mcp \
  --vault pfam_seed.pvault \
  --p3d afdb_swissprot.p3d
```

---

## Documentation (`docs/`)

Detailed guides and walkthroughs are located in [`docs/`](docs/README.md):

- [**Documentation Index**](docs/README.md)
- [**Ingestion & Dataset Setup Guide**](docs/ingestion.md) — Ingesting Pfam Stockholm, `.a3m.tar.gz`, MMseqs2 `ffindex`, ColabFold 4-file TSV quartets, and `.p3d` structure archives.
- [**CLI Reference & Walkthrough**](docs/cli-guide.md) — Examples for `lookup`, `filter`, `search`, `msa`, `asr`, `measure-3d`, and `colabfold`.
- [**MCP Server & Agent Setup**](docs/mcp-server.md) — Configuring `pvault serve-mcp` in Claude Desktop, Cursor, or Gemini CLI and chaining handles across the 11 MCP tools.
- [**Container Architecture & Binary Formats**](docs/architecture.md) — High-level overview of the `.pvault` v6 and `.p3d` v1 binary section layouts.
