# `pvault` — Zero-Copy Referential Proteome & 3D Structure Engine

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25201269.svg)](https://doi.org/10.5281/zenodo.25201269)

`pvault` is a pure-Rust, zero-copy referential compression, indexing, structural homology, and CPU-native neural variant-effect/topology engine for massive protein sequence clusters (`.pvault`) and 3D macromolecular conformational ensembles (`.p3d`).

- **Hosted Workbench, REST API & Remote MCP**: Try the hosted instance backed by pre-indexed UniRef30, Pfam, Swiss-Prot, and 3D structure corpora at **[pvault.rexceltech.com](https://pvault.rexceltech.com)**.
- **Official Pre-Trained Model Weights**: Download zero-copy pure-CPU `pvault-VEP` (`21.28 MiB`, `CC-BY-NC-4.0`) and `PVTOPO04` (`9.41 MiB`, commercial-permissive `CC-BY-4.0`) binaries from **[huggingface.co/Rexceltech/pvault-models](https://huggingface.co/Rexceltech/pvault-models)**.
- **Licensing**: Source code is open source under **`AGPL-3.0-or-later`** ([`LICENSE`](LICENSE)); official `PVTOPO04` topology weights are commercial-permissive **`CC-BY-4.0`**, while official `pvault-VEP` (`*.pvvep`) weights are **`CC-BY-NC-4.0`** ([`LICENSE-MODEL.md`](LICENSE-MODEL.md)). Commercial dual licensing for both code and `pvault-VEP` weights is available from RexCelTech — contact **[support@rexceltech.com](mailto:support@rexceltech.com)**.

---

## Highlights

- **Referential Sequence Compression (`.pvault` `PVAULT31`)**: Stores homologous MSA clusters as 5-bit packed centroids plus BLOSUM62/entropy-conditioned 32-bit rANS delta streams (`~1.0–1.5 bits/residue` across Pfam and UniRef30), queryable directly via `mmap` without full-archive decompression.
- **Orthogonal 3D Structure Vaults (`.p3d` v6 `PVAULT32`)**: Compresses backbone kinematics via periodic rigid-body anchors (`ANCHOR_STRIDE = 25`) and closed-loop NeRF v2 torsion/bond-angle residuals (`< 0.02 Å` backbone RMSD), paired with precomputed `State3Di-v2` structural states, `PV3DCOF2` heavy-atom cofactor contacts, `PV3DGAP1` missing-density spans, and `PV3DASM2` biological assembly transforms.
- **Pure-CPU Zero-Copy Neural Biophysics (`pvault-VEP` + `PVTOPO04`)**:
  - **[`pvault-VEP`](docs/pvvep-model-card.md)** (`21.28 MiB`, memory-safe pure Rust, AVX2/NEON/WASM): Strictly self-supervised Factorized Dual-Tower Potts + Global Hopfield VEP combining orthogonal 3D structure and MSA evolutionary towers via zero-parameter Bayesian Product-of-Experts fusion with unified substitution and indel scoring across ProteinGym v1.3 (`0.498` DMS Subs, `0.462` `3D-only` / `0.691` Stability, `0.447` DMS Indels / `0.775` NDCG, `0.905` Clinical Subs, `0.872` standalone / `0.888` vault Clinical Indels) and Post-2025 ClinVar Indels (`0.9241`) on CPU with zero GPU or Python runtime.
  - **[`PVTOPO04`](docs/pvtopo-model-card.md)** (`9.41 MiB`, `CC-BY-4.0`, 5-fold Global FiLM ConvNeXt + 23-state Latent-CS semi-Markov `D_min = 15 aa` CRF, `<30%`-ID Smith–Waterman homology quarantined): Tri-modal signal/transit peptide (`0.984` `1D` / `0.975` `1D+MSA+3D` `Sec/SPI` MCC, `0.864` `mTP` MCC, `0.00%` non-plant `cTP` FPR), α-TM (`0.940` hybrid / `0.925` neural segment F1, `85.9%` strict / `92.8%` loop orientation accuracy), and β-barrel OMP (`0.908` MCC at `0.00%` FPR) predictor running in `~19.7 ms` (`4.3 ms` 1-fold) on 1 CPU core.
- **Sub-Millisecond & Streaming Queries**:
  - Declarative 4-tier SQL-style `WHERE` query engine (`FROM ... WHERE ... GROUP BY cluster ORDER BY ... LIMIT ... SELECT ...`) across metadata, biophysics, terminus intactness, PROSITE/ELM motifs, and 3D constellations.
  - Two-stage context-free Open Syncmer (`k = 7, s = 2, t = 2`) + SWAR Gotoh affine-gap DP homology search with Karlin-Altschul statistics and local compositional bias correction.
  - Foldseek-style `State3Di-v2` structural homology search and joint `1D + 3Di` alignment.
  - Sub-millisecond accession, prefix, stem, sequence-hash (`SeqHash64`), and multi-domain architecture lookup.
  - Clade-specific conservation ($N_{\text{eff}}$ & Shannon entropy), Neighbor-Joining / UPGMA phylogenetic trees, Felsenstein + Fitch Ancestral Sequence Reconstruction (ASR), and $\text{MI}_{\text{APC}}$ / Potts co-evolutionary epistasis.
  - Unified multi-chain wet-lab construct & developability audits (`pvault audit`), zero-shot DMS scoring (`pvault score-dms`), and monomer/multimer ColabFold MSA bundle synthesis (`pvault colabfold`).
- **Agent-Native MCP Server (`pvault-mcp` / `pvault serve-mcp`)**: Built-in JSON-RPC 2.0 `stdio` Model Context Protocol server exposing 8 consolidated scientific tools with stateful handle chaining, discovery resources, and a hard `< 16,384 B` (`16 KiB`) response ceiling.

---

## 60-Second Quick Start (Prebuilt Binary + Official Weights)

Download a prebuilt binary for Linux (`x86_64` or `aarch64` static `musl`) or macOS Apple Silicon (`aarch64-apple-darwin`) from [GitHub Releases](https://github.com/Rexceltech/pvault/releases) and pull the official `pvault-VEP` (`CC-BY-NC-4.0`) + `PVTOPO04` (`CC-BY-4.0`) weights from Hugging Face:

```bash
# 1. Download prebuilt binary (Linux x86_64-unknown-linux-musl, Linux aarch64-unknown-linux-musl, or macOS aarch64-apple-darwin)
VERSION="v0.1.0"
TARGET="x86_64-unknown-linux-musl"   # or aarch64-unknown-linux-musl / aarch64-apple-darwin
curl -fLO "https://github.com/Rexceltech/pvault/releases/download/${VERSION}/pvault-${VERSION}-${TARGET}.tar.gz"
tar -xzf "pvault-${VERSION}-${TARGET}.tar.gz"
# macOS browser-downloaded tarballs only (not needed with curl): xattr -d com.apple.quarantine ./pvault

# 2. Download official pre-trained weights & verify SHA-256
mkdir -p models
curl -fL -o models/pvvep08_v82_poe_c2_fold1.pvvep \
  https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvvep08_v82_poe_c2_fold1.pvvep
curl -fL -o models/pvtopo04_5fold.pvtopo \
  https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvtopo04_5fold.pvtopo
cat <<'EOF' | sha256sum -c -
4bc595822dd02e2f2ff6b096299f806257601e40c3ee50da25c2eff61269299b  models/pvvep08_v82_poe_c2_fold1.pvvep
ebf3388ca248c4ab2d75350327c0710302543dd843a25e6b6aecf56d4c7ad72c  models/pvtopo04_5fold.pvtopo
EOF

# 3A. Score a standalone ProteinGym-format DMS assay (zero GPU, local MSAs + PDBs)
./pvault score-dms \
  --mode standalone \
  --track dms-subs \
  --vep-model models/pvvep08_v82_poe_c2_fold1.pvvep \
  --msa-dir /path/to/msa_files \
  --pdb-dir /path/to/structures \
  --reference /path/to/DMS_substitutions.csv \
  --assays-dir /path/to/assays \
  --out-dir ./scores

# 3B. Run a full construct audit (with local .pvault + .p3d vaults)
./pvault audit \
  --vault sprot2503.pvault \
  --p3d structures.p3d \
  --vep-model models/pvvep08_v82_poe_c2_fold1.pvvep \
  --topo-model models/pvtopo04_5fold.pvtopo \
  --parent P04637 \
  --mutations R175H
```

*(Multi-arch distroless container images are also published at `ghcr.io/rexceltech/pvault`.)*

---

## Workspace Crates (13)

| Crate | Package Name | Responsibility |
| :--- | :--- | :--- |
| `crates/core` | `pvault-core` | Domain types (`Residue`, `State3Di`, `SequenceDelta`), 5-bit packing, SIMD/SWAR & BLIS GEMM kernels, Gotoh affine-gap DP, PROSITE NFA, biophysics, `pvault-VEP` (`PVVEP08` / `PVVEP07`) & `PVTOPO04` inference, and epistasis |
| `crates/codec` | `pvault-codec` | 32-bit rANS entropy encoder/decoder (`RANS_PROB_BITS = 12`), $O(1)$ decode LUTs, BLOSUM62 + column-entropy conditioned CDF tables |
| `crates/3d` | `pvault-3d` | Closed-loop NeRF v2 forward/inverse backbone kinematics (`ANCHOR_STRIDE = 25`), Horn $SO(3)$ quaternion eigensolver, TM-score, $C_\alpha$-lDDT, DSSP, HSE/SAP, `State3Di-v2`, 3D membrane-slab geometry, PDB/mmCIF parser |
| `crates/3d-train` | `pvault-3d-train` | Training and CATH/Pfam benchmark harness for the 18-feature chiral 4D VQ-VAE `State3Di-v2` structural alphabet |
| `crates/topo-train` | `pvault-topo-train` | Zero-leakage tri-modal (1D + MSA + full-length AFDB 3D) `PVTSHD02` topology training shard extractor and 3D membrane-slab bias auditor |
| `crates/vep-train` | `pvault-vep-train` | Zero-leakage multimodal `PVVSHD04` variant-effect training shard extractor (3D kinematics + GNM + 5-shell MSA + `GaussDCA`) and disjoint target evaluator |
| `crates/storage` | `pvault-storage` | `.pvault`/`.pvpack`, `.p3d`/`.p3d.pack`, `.pdom`, and `.pvtax` binary formats, `LocalMmapStorage`, `MetadataIndex`, `SyncmerIndex`, writers, and zero-copy readers |
| `crates/ingest` | `pvault-ingest` | Streaming corpus ingestion for Stockholm, `.a3m`, `.a3m.tar.gz`, MMseqs2 `ffindex`/`ffdata`, `FASTA + --clusters-tsv`, ColabFold 4-file TSV quartets, NCBI taxonomy, and PDB/mmCIF/AlphaFold 3D archives |
| `crates/query` | `pvault-query` | 4-tier `WHERE` DSL optimizer, Open Syncmer + SWAR Gotoh & `State3Di-v2` homology search, clade conservation, phylogenetic trees & ASR, epistasis, `pvault-VEP` (`PVVEP08` / `PVVEP07`) DMS scoring, ColabFold pairing, `.a3m` export, `.p3djoin` sidecars, and `VaultService<S>` |
| `crates/audit` | `pvault-audit` | Multi-chain construct & wet-lab developability audit engine (cleavage, `PVTOPO04` + 3D topology, pH/buffer stability, chemical liabilities, 3D surface/cofactors/disulfides, `pvault-VEP` epistasis & `UnifiedMdi` indels, windowed DMS, rescue panels) |
| `crates/mcp` | `pvault-mcp` | JSON-RPC 2.0 Model Context Protocol (`stdio`) server enforcing the `< 16,384 B` (`16 KiB`) bounded agentic response ceiling across 8 consolidated tools and discovery resources |
| `crates/cli` | `pvault-cli` | Single-node `pvault` CLI with 22 subcommands (`ingest`, `refresh-pdom`, `ingest-taxonomy`, `ingest-3d`, `merge-3d`, `export-pdb`, `inspect`, `audit`, `lookup`, `query`, `asr`, `msa`, `search`, `measure-3d`, `colabfold`, `serve-mcp`, `train-3di`, `extract-topo-train`, `extract-vep-train`, `extract-vep-targets`, `extract-gemme34-sidecar`, `score-dms`) |
| `crates/test-utils` | `pvault-test-utils` | Deterministic synthetic corpus and structure generators for unit and integration testing |

---

## Building From Source & Vault Ingestion

`pvault` requires Rust `1.99+` (Edition 2024). On Linux `x86_64`, `.cargo/config.toml` targets `x86-64-v3` (`AVX2`/`BMI1`/`BMI2`) + `AES`/`PCLMULQDQ` for SIMD hot paths; on Linux `aarch64`, it uses the portable ARMv8 baseline (`+neon,+crc,+sha2`). To build on older x86-64 CPUs without AVX2, override `RUSTFLAGS="-C target-cpu=x86-64"`. Optional faster Linux linking is available via `RUSTFLAGS="-C link-arg=-fuse-ld=mold"` when `mold` is installed.

```bash
# Build release binary (includes embedded stdio MCP server via `pvault serve-mcp`)
cargo build --release -p pvault-cli --bin pvault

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
- [**Container Architecture & Binary Formats**](docs/architecture.md) — Overview of the `.pvault` (`PVAULT31`), `.p3d` v6 (`PVAULT32`), `.pdom` (`PVDOM23`), `tax.pvtax` (`PVTAX10`), and `.p3djoin` (`P3DJOIN2` v10) zero-copy `mmap` section layouts.
- [**`pvault-VEP` Model Card**](docs/pvvep-model-card.md) — Self-supervised dual-tower Potts + Hopfield architecture, zero-parameter Bayesian Product-of-Experts fusion, unified substitution and indel scoring, ProteinGym v1.3 & post-2025 blind holdout results, `SHA-256` checksums, and `CC-BY-NC-4.0` licensing.
- [**`pvault-Topo` (`PVTOPO04`) Model Card**](docs/pvtopo-model-card.md) — Commercial-permissive (`CC-BY-4.0`) homology-quarantined 5-fold Global FiLM ConvNeXt + 23-state Latent-CS semi-Markov `D_min = 15` CRF topology & signal peptide predictor, `blind20` benchmarks, and `SHA-256` checksums.

---

## Licensing

| Component | Open License | Commercial Dual License |
| :--- | :--- | :--- |
| **`pvault` Source Code** (`crates/`, `scripts/`) | [`AGPL-3.0-or-later`](LICENSE) | Available via [support@rexceltech.com](mailto:support@rexceltech.com) |
| **Official `PVTOPO04` Weights** (`pvtopo04_*.pvtopo`) | [`CC-BY-4.0`](LICENSE-MODEL.md) | Commercial-permissive (attribution only) |
| **Official `pvault-VEP` Weights** (`*.pvvep`, `*.pt`) | [`CC-BY-NC-4.0`](LICENSE-MODEL.md) | Available via [support@rexceltech.com](mailto:support@rexceltech.com) |

- **Source Code (`AGPL-3.0-or-later`)**: `pvault` is free software licensed under the **GNU Affero General Public License v3.0 or later** — see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md).
- **Official Pre-Trained Model Weights**: Official `PVTOPO04` topology weights are released under **`CC-BY-4.0`** (commercial-permissive); official `pvault-VEP` (`*.pvvep`) weights are licensed under [`LICENSE-MODEL.md`](LICENSE-MODEL.md) (`CC-BY-NC-4.0` for academic/non-commercial use; weights trained by third parties using the open-source training scripts on their own data belong to whoever trained them).
- **Commercial Dual Licensing**: Commercial licenses covering proprietary software, closed-source SaaS platforms, or commercial R&D use of both `pvault` source code and official pre-trained model weights are available from RexCelTech — contact **[support@rexceltech.com](mailto:support@rexceltech.com)**.

---

## Contributing, Security & Citation

- See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CLA.md`](CLA.md) for local build, test, and pull-request guidelines.
- See [`SECURITY.md`](SECURITY.md) for responsible vulnerability disclosure.
- See [`CHANGELOG.md`](CHANGELOG.md) for release notes.
- See [`NOTICE.md`](NOTICE.md) for software and biological dataset licensing attributions, and [`CITATION.cff`](CITATION.cff) for software citation metadata (Zenodo Concept DOI [`10.5281/zenodo.25201269`](https://doi.org/10.5281/zenodo.25201269); `v0.1.0` Version DOI [`10.5281/zenodo.25425692`](https://doi.org/10.5281/zenodo.25425692)).

```bibtex
@software{heffern_2026_pvault,
  author       = {Heffern, Graham and Joseph, Soumya},
  title        = {{pvault: Zero-Copy Referential Proteome \& 3D Structure Engine}},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {0.1.0},
  doi          = {10.5281/zenodo.25201269},
  url          = {https://doi.org/10.5281/zenodo.25201269}
}
```
