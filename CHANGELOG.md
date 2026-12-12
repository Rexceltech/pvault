# Changelog

All notable changes to `pvault` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-12

### Added
- **Zero-Copy Referential Sequence Vaults (`.pvault` `PVAULT31` + `.pvpack` `PVPACK11`)**: 64-byte-aligned `mmap` containers storing homologous MSA clusters with 5-bit packed centroids, BLOSUM62/entropy-conditioned 32-bit rANS delta streams, 2-level Superblock-LCP accession B-trees, `RoaringBitmap` facet indexes, sharded Open Syncmer (`k = 7, s = 2, t = 2`) inverted indexes, and planar `PVSOA21` biophysics/terminus columns.
- **Orthogonal 3D Structure Vaults (`.p3d` v6 `PVAULT32`, `.p3d.pack`, `.p3d.p1d`)**: Closed-loop NeRF v2 backbone kinematics (`ANCHOR_STRIDE = 25`, `< 0.02 Å` RMSD), precomputed `State3Di-v2` structural states, `PV3DCOF2` heavy-atom cofactor contacts, `PV3DGAP1` missing-density spans, `PV3DASM2` BioAssembly 1 transforms, and `.p3djoin` cross-vault links.
- **Pure-CPU Zero-Copy `PVVEP06` Dual-Tower Potts VEP Engine**: `#![forbid(unsafe_code)]` AVX2/NEON/WASM BLIS inference engine combining `Struct3dTowerV3` (`+GNM` spectral mechanics + deterministic `Phys ΔΔG` skip) and `EvoTowerV4` (`+GaussDCA` + hierarchical 3-pillar pure-Rust `GEMME` skip) with unified `UnifiedMdi` substitution + indel scoring on a single `nats` scale (`pvault score-dms`, `pvault audit`).
- **Pure-CPU Zero-Copy `PVTOPO01 v2` Tri-Modal Topology & Signal Peptide Engine**: 5-fold dilated 1D ConvNeXt + 13-state linear-chain CRF (`3.5 ms` 1-fold / `~17 ms` 5-fold at `L = 400`) fused with 3D membrane-slab geometry inside `pvault audit`.
- **4-Tier SQL-Style `WHERE` Query Engine & Homology Search**: Sub-millisecond accession/prefix/stem/`SeqHash64` lookups, declarative `WHERE` queries across metadata/biophysics/PROSITE/3D constellations, two-stage Open Syncmer + SWAR Gotoh DP sequence search, `State3Di-v2` structural search, clade conservation, Neighbor-Joining/UPGMA phylogeny, Felsenstein/Fitch ASR, and monomer/multimer ColabFold `.a3m` synthesis (`pvault colabfold`).
- **Unified Multi-Chain Construct Audit (`pvault audit`)**: Wet-lab developability pre-flight engine evaluating cleavage/protease sites, `PVTOPO01` + 3D topology, pH/buffer stability, chemical liabilities, 3D surface/cofactors/disulfides, `PVVEP06` epistasis & per-event decomposed multi-edit indels, windowed DMS, codon-optimized DNA I/O, and rescue panels.
- **Embedded `stdio` Model Context Protocol Server (`pvault serve-mcp`)**: JSON-RPC 2.0 MCP server exposing 8 consolidated scientific tools, stateful handle chaining, discovery resources, and a strict `< 16,384 B` (`16 KiB`) response ceiling.
- **Zero-Copy Pre-Packed BLIS GEMM Fusion (`pvault-core::simd::blis_gemm`)**: `KC = 128 × NC = 2` cache-blocked `6×16` AVX2+FMA microkernel with in-register `GeluExact` and NaN-preserving `Sigmoid` epilogues, in-place `AccumulateWithBias`, and `layer_norm_into_eps`.
- **OSS Distribution & Reproducibility**: Static `x86_64` and `aarch64` Linux `musl` binaries, multi-arch distroless OCI images (`ghcr.io/rexceltech/pvault`), dual licensing (`AGPL-3.0-or-later` code + `CC-BY-NC-4.0` official pre-trained weights), version-stable `PVVEP` & `PVTOPO` model cards, and `CITATION.cff`.
