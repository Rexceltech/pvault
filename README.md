# `pvault` — Zero-Copy Referential Proteome & 3D Structure Engine

`pvault` is a pure-Rust, zero-copy referential compression, indexing, and structural homology engine for massive protein sequence clusters (`.pvault`) and 3D macromolecular conformational ensembles (`.p3d`).

- **Hosted Workbench, REST API & Remote MCP**: Try the hosted instance backed by pre-indexed UniRef30, Pfam, Swiss-Prot, and 3D structure corpora at **[pvault.rexceltech.com](https://pvault.rexceltech.com)**.
- **Licensing**: Source code is open source under **`AGPL-3.0-or-later`** ([`LICENSE`](LICENSE)); official pre-trained model weights (`*.pvvep`, `*.pvtopo`) are licensed separately under **`CC-BY-NC-4.0`** ([`LICENSE-MODEL.md`](LICENSE-MODEL.md)). Commercial dual licensing for both code and model weights is available from RexCelTech — contact **[support@rexceltech.com](mailto:support@rexceltech.com)**.

---

## Highlights

- **Referential Sequence Compression (`.pvault` `PVAULT31`)**: Stores homologous MSA clusters as 5-bit packed centroids plus BLOSUM62/entropy-conditioned 32-bit rANS delta streams (`~1.0–1.5 bits/residue` across Pfam and UniRef30), queryable directly via `mmap` without full-archive decompression.
- **Orthogonal 3D Structure Vaults (`.p3d` v5 `PVAULT32`)**: Compresses backbone kinematics via periodic rigid-body anchors (`ANCHOR_STRIDE = 25`) and closed-loop NeRF v2 torsion/bond-angle residuals (`< 0.02 Å` backbone RMSD), paired with precomputed `State3Di-v2` structural states, `PV3DCOF2` heavy-atom cofactor contacts, `PV3DGAP1` missing-density spans, and `PV3DASM2` biological assembly transforms.
- **Sub-Millisecond & Streaming Queries**:
  - Declarative 4-tier SQL-style `WHERE` query engine (`FROM ... WHERE ... GROUP BY cluster ORDER BY ... LIMIT ... SELECT ...`) across metadata, biophysics, terminus intactness, PROSITE/ELM motifs, and 3D constellations.
  - Two-stage context-free Open Syncmer (`k = 7, s = 2, t = 2`) + SWAR Gotoh affine-gap DP homology search with Karlin-Altschul statistics and local compositional bias correction.
  - Foldseek-style `State3Di-v2` structural homology search and joint `1D + 3Di` alignment.
  - Sub-millisecond accession, prefix, stem, sequence-hash (`SeqHash64`), and multi-domain architecture lookup.
  - Clade-specific conservation ($N_{\text{eff}}$ & Shannon entropy), Neighbor-Joining / UPGMA phylogenetic trees, Felsenstein + Fitch Ancestral Sequence Reconstruction (ASR), and $\text{MI}_{\text{APC}}$ / Potts co-evolutionary epistasis.
  - Unified multi-chain wet-lab construct & developability audits (`pvault audit`), zero-shot DMS scoring (`pvault score-dms`), and monomer/multimer ColabFold MSA bundle synthesis (`pvault colabfold`).
- **Agent-Native MCP Server (`pvault-mcp` / `pvault serve-mcp`)**: Built-in JSON-RPC 2.0 `stdio` Model Context Protocol server exposing 8 consolidated scientific tools with stateful handle chaining, discovery resources, and a hard `< 16,384 B` (`16 KiB`) response ceiling.

---

## Workspace Crates (12)

| Crate | Package Name | Responsibility |
| :--- | :--- | :--- |
| `crates/core` | `pvault-core` | Domain types (`Residue`, `State3Di`, `SequenceDelta`), 5-bit packing, SIMD/SWAR kernels, Gotoh affine-gap DP, PROSITE NFA, biophysics, `PVTOPO01` inference, and epistasis |
| `crates/codec` | `pvault-codec` | 32-bit rANS entropy encoder/decoder (`RANS_PROB_BITS = 12`), $O(1)$ decode LUTs, BLOSUM62 + column-entropy conditioned CDF tables |
| `crates/3d` | `pvault-3d` | Closed-loop NeRF v2 forward/inverse backbone kinematics (`ANCHOR_STRIDE = 25`), Horn $SO(3)$ quaternion eigensolver, TM-score, $C_\alpha$-lDDT, DSSP, HSE/SAP, `State3Di-v2`, ProteinMPNN scoring, PDB/mmCIF parser |
| `crates/3d-train` | `pvault-3d-train` | Training and CATH/Pfam benchmark harness for the 18-feature chiral 4D VQ-VAE `State3Di-v2` structural alphabet |
| `crates/topo-train` | `pvault-topo-train` | Zero-leakage tri-modal (1D + MSA + full-length AFDB 3D) `PVTSHD01` topology training shard extractor and 3D membrane-slab bias auditor |
| `crates/storage` | `pvault-storage` | `.pvault`/`.pvpack`, `.p3d`/`.p3d.pack`, `.pdom`, and `.pvtax` binary formats, `LocalMmapStorage`, `MetadataIndex`, `SyncmerIndex`, writers, and zero-copy readers |
| `crates/ingest` | `pvault-ingest` | Streaming corpus ingestion for Stockholm, `.a3m`, `.a3m.tar.gz`, MMseqs2 `ffindex`/`ffdata`, `FASTA + --clusters-tsv`, ColabFold 4-file TSV quartets, NCBI taxonomy, and PDB/mmCIF/AlphaFold 3D archives |
| `crates/query` | `pvault-query` | 4-tier `WHERE` DSL optimizer, Open Syncmer + SWAR Gotoh & `State3Di-v2` homology search, clade conservation, phylogenetic trees & ASR, epistasis, ColabFold pairing, `.a3m` export, `.p3djoin` sidecars, and `VaultService<S>` |
| `crates/audit` | `pvault-audit` | Multi-chain construct & wet-lab developability audit engine (cleavage, topology, pH/buffer stability, chemical liabilities, 3D surface/cofactors/disulfides, epistasis, windowed DMS, rescue panels) |
| `crates/mcp` | `pvault-mcp` | JSON-RPC 2.0 Model Context Protocol (`stdio`) server enforcing the `< 16,384 B` (`16 KiB`) bounded agentic response ceiling across 8 consolidated tools and discovery resources |
| `crates/cli` | `pvault-cli` | Single-node `pvault` CLI with 21 subcommands (`ingest`, `refresh-pdom`, `ingest-taxonomy`, `ingest-3d`, `merge-3d`, `export-pdb`, `inspect`, `audit`, `lookup`, `query`, `asr`, `msa`, `search`, `measure-3d`, `colabfold`, `serve-mcp`, `train-3di`, `extract-topo-train`, `extract-vep-train`, `extract-vep-targets`, `score-dms`) |
| `crates/test-utils` | `pvault-test-utils` | Deterministic synthetic corpus and structure generators for unit and integration testing |

---

## Build Requirements & Quick Start

`pvault` requires Rust `1.99+` (Edition 2024). On Linux `x86_64`, `.cargo/config.toml` targets `x86-64-v3` (`AVX2`/`BMI1`/`BMI2`) + `AES`/`PCLMULQDQ` for SIMD hot paths; on Linux `aarch64`, it uses the portable ARMv8 baseline (`+neon,+crc,+sha2`). To build on older x86-64 CPUs without AVX2, override `RUSTFLAGS="-C target-cpu=x86-64"`. Optional faster Linux linking is available via `RUSTFLAGS="-C link-arg=-fuse-ld=mold"` when `mold` is installed.

```bash
# Build release binaries (pvault CLI + pvault-mcp server)
cargo build --release

# 1. Ingest a Stockholm or A3M alignment archive into a .pvault container
./target/release/pvault ingest \
  --input Pfam-A.seed.gz \
  --output pfam_seed.pvault \
  --source-preset pfam-a \
  --release "39.0" \
  --license cc0-1.0 \
  --no-reference-join

# 2. Ingest PDB/mmCIF structures into a companion .p3d 3D Structure Vault
./target/release/pvault ingest-3d \
  --input structures/ \
  --output afdb_swissprot.p3d \
  --no-reference-join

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
- [**Ingestion & Dataset Setup Guide**](docs/ingestion.md) — Ingesting Pfam Stockholm, `.a3m.tar.gz`, MMseqs2 `ffindex`, ColabFold 4-file TSV quartets, NCBI taxonomy, and `.p3d` structure archives.
- [**CLI Reference & Walkthrough**](docs/cli-guide.md) — Examples for `inspect`, `audit`, `lookup`, `query`, `search`, `msa`, `asr`, `measure-3d`, `export-pdb`, `colabfold`, `score-dms`, and `serve-mcp`.
- [**MCP Server & Agent Setup**](docs/mcp-server.md) — Configuring `pvault serve-mcp` in Claude Desktop, Cursor, or Gemini CLI and chaining handles across the 8 consolidated MCP tools.
- [**Container Architecture & Binary Formats**](docs/architecture.md) — Overview of the `.pvault` (`PVAULT31`), `.p3d` v5 (`PVAULT32`), `.pdom` (`PVDOM23`), `tax.pvtax` (`PVTAX10`), and `.p3djoin` (`P3DJOIN2` v10) zero-copy `mmap` section layouts.
- [**`PVVEP01` Model Card & Release History**](docs/pvvep01-model-card.md) — Architecture, zero-shot training methodology, licensing (`CC-BY-NC-4.0`), and ablation history for `pvault`'s pure-CPU multimodal Potts VEP engine.

---

## Licensing

| Component | Open License | Commercial Dual License |
| :--- | :--- | :--- |
| **`pvault` Source Code** (`crates/`, `scripts/`) | [`AGPL-3.0-or-later`](LICENSE) | Available via [support@rexceltech.com](mailto:support@rexceltech.com) |
| **Official Pre-Trained Model Weights** (`*.pvvep`, `*.pvtopo`, `*.pt`) | [`CC-BY-NC-4.0`](LICENSE-MODEL.md) | Available via [support@rexceltech.com](mailto:support@rexceltech.com) |

- **Source Code (`AGPL-3.0-or-later`)**: `pvault` is free software licensed under the **GNU Affero General Public License v3.0 or later** — see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md).
- **Official Pre-Trained Model Weights (`CC-BY-NC-4.0`)**: Official pre-trained weights distributed by RexCelTech are licensed separately under [`LICENSE-MODEL.md`](LICENSE-MODEL.md) (`CC-BY-NC-4.0` for academic/non-commercial use; weights trained by third parties using the open-source training scripts on their own data belong to whoever trained them).
- **Commercial Dual Licensing**: Commercial licenses covering proprietary software, closed-source SaaS platforms, or commercial R&D use of both `pvault` source code and official pre-trained model weights are available from RexCelTech — contact **[support@rexceltech.com](mailto:support@rexceltech.com)**.

---

## Contributing, Security & Citation

- See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CLA.md`](CLA.md) for local build, test, and pull-request guidelines.
- See [`SECURITY.md`](SECURITY.md) for responsible vulnerability disclosure.
- See [`NOTICE.md`](NOTICE.md) for software and biological dataset licensing attributions, and [`CITATION.cff`](CITATION.cff) for software citation metadata.
