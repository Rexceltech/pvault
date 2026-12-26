# Changelog

All notable changes to `pvault` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-26

### Added
- **`PVTOPO05` 4-in-1 Topology, Trafficking & 10-Compartment Localization (`pvault topo`)**: Standalone CLI and construct-audit integration (`10.07 MiB`, 5-fold pure CPU) adding `LOC10` subcellular localization, 4-class `DeepLoc 2.1` membrane association (`MemAssoc4`), attention motif spans, and semi-Markov `D_min = 15 aa` transmembrane decoding.
- **`PVVL01` Binary VEP Landscape Wire Format & `pvault score-variants`**: Zero-copy binary landscape export/scoring with `FunctionalSiteLocks` and `PVVEP08`-backed construct optimization (`pvault_optimize_construct`).
- **3D Spatial Hotspots & Multi-Chain Complex Context**: Ord & Getis $G_i^*$ spatial hotspot detection, per-ion metal donor-sphere splitting, and same-frame multi-chain partner context for construct audits.

### Changed & Fixed
- **Major `pvault-VEP` Indels Accuracy Jump (`0.447 → 0.500` `3D+MSA`, `0.441 → 0.505` `3D-only`, `0.872 → 0.878` Clinical Indels)**: Added banded global affine-gap Gotoh multi-edit decomposition (exact `M × M − M × D + D × D` Potts Hamiltonian + disjoint `UnifiedMdi` spans) and replaced zero-sum WT margin deletion emissions with exact Durbin (1998) uniform-background deletion log-odds on the exact same frozen `v0.1.0` model weights (`pvvep08_v82_poe_c2_fold1.pvvep`, `SHA-256: 4bc59582...`), alongside `~2×` faster standalone Indels scoring (`5.71 s` CPU).
- **MCP & Query Ergonomics**: Dual 3D structure handles, RLE `functional_locks`, query-frame MSA filtering, and tighter `< 9,216 B` lean HTTP tool schema.
- **Plus**: Numerous construct-audit precision, ColabFold pairing, memory/I/O, and clean-blind evaluation improvements across the engine.

### Removed / Breaking
- Retired legacy `PVVEP01` and `PVVEP07` formats fail-closed in favor of `PVVEP08` (`pvvep08_v82_poe_c2_fold1.pvvep`).

## [0.1.0] - 2026-12-19

### Added
- **Zero-Copy Referential Sequence Vaults (`.pvault` `PVAULT31` + `.pvpack` `PVPACK11`)**: 64-byte-aligned `mmap` containers storing homologous MSA clusters with 5-bit packed centroids, BLOSUM62/entropy-conditioned 32-bit rANS delta streams, 2-level Superblock-LCP accession B-trees, `RoaringBitmap` facet indexes, sharded Open Syncmer (`k = 7, s = 2, t = 2`) inverted indexes, and planar `PVSOA21` biophysics/terminus columns.
- **Orthogonal 3D Structure Vaults (`.p3d` v6 `PVAULT32`, `.p3d.pack`, `.p3d.p1d`)**: Closed-loop NeRF v2 backbone kinematics (`ANCHOR_STRIDE = 25`, `< 0.02 Å` RMSD), precomputed `State3Di-v2` structural states, `PV3DCOF2` heavy-atom cofactor contacts, `PV3DGAP1` missing-density spans, `PV3DASM2` BioAssembly 1 transforms, and `.p3djoin` cross-vault links.
- **Pure-CPU Zero-Copy `pvault-VEP` (`PVVEP08` `v8.2 PoE-F1`) Dual-Tower Potts + Hopfield VEP Engine**: `#![forbid(unsafe_code)]` AVX2/NEON/WASM BLIS inference engine combining `Struct3dTowerV4` (`d = 160` + global Hopfield modes + `GNM` spectral mechanics) and `EvoTowerV6` (`d = 160`, `238`-dim MSA + shrunk `GaussDCA`, `0%` external GEMME skip), trained strictly zero-aux (`--disable-all-aux`) on balanced component-capped 5-fold splits with 100% zero-OOF 0-parameter Additive Bayesian `PoE-F1` fusion, unsupervised Potts temperature calibration, and `C2` `UnifiedMdi` substitution + indel scoring on a single physical `nats` scale (`pvault score-dms`, `pvault audit`).
- **Pure-CPU Zero-Copy `PVTOPO01 v3` Tri-Modal Topology & Signal Peptide Engine**: Axis-5 homology-quarantined 5-fold dilated 1D ConvNeXt + semi-Markov `D_min = 10 aa` 13-state linear-chain CRF (`3.5 ms` 1-fold / `~17 ms` 5-fold at `L = 400`) with exact class-confidence scoring and Wimley–White 3D membrane-slab fusion inside `pvault audit`.
- **4-Tier SQL-Style `WHERE` Query Engine & Homology Search**: Sub-millisecond accession/prefix/stem/`SeqHash64` lookups, declarative `WHERE` queries across metadata/biophysics/PROSITE/3D constellations, two-stage Open Syncmer + SWAR Gotoh DP sequence search with exact Altschul compositional bias and smooth short-query E-value parity, `State3Di-v2` structural search, clade conservation, Neighbor-Joining/UPGMA phylogeny, Felsenstein/Fitch ASR, and monomer/multimer ColabFold `.a3m` synthesis with `qsc` gating (`pvault colabfold`).
- **Unified Multi-Chain Construct Audit (`pvault audit`)**: Wet-lab developability pre-flight engine evaluating cleavage/protease sites, `PVTOPO01 v3` + 3D topology & orientation sidedness, pH/buffer stability, chemical liabilities, 3D surface/cofactors/prosthetic-group excision/disulfides, `pvault-VEP` epistasis & per-event decomposed multi-edit indels, windowed DMS, codon-optimized DNA I/O, and rescue panels.
- **Embedded `stdio` Model Context Protocol Server (`pvault serve-mcp`)**: JSON-RPC 2.0 MCP server exposing 8 consolidated scientific tools, stateful handle chaining, discovery resources, and a strict `< 16,384 B` (`16 KiB`) response ceiling.
- **Zero-Copy Pre-Packed BLIS GEMM Fusion (`pvault-core::simd::blis_gemm`)**: `KC = 128 × NC = 2` cache-blocked `6×16` AVX2+FMA microkernel with in-register `GeluExact` and NaN-preserving `Sigmoid` epilogues, in-place `AccumulateWithBias`, and `layer_norm_into_eps`.
- **OSS Distribution & Reproducibility**: Static Linux `x86_64` and `aarch64` `musl` binaries, native macOS Apple Silicon (`aarch64-apple-darwin`) binaries, multi-arch distroless OCI images (`ghcr.io/rexceltech/pvault`), dual licensing (`AGPL-3.0-or-later` code + `CC-BY-NC-4.0` official pre-trained weights), version-stable `pvault-VEP` & `PVTOPO01` model cards, and ORCID-linked `CITATION.cff`.
