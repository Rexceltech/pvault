# Container Architecture & Binary Formats

`pvault` uses two orthogonal, zero-copy `mmap` primary container formats (`.pvault` v31 and `.p3d` v5) plus optional pre-linked companion sidecars (`dom.pdom`, `tax.pvtax`, `<vault>.p3djoin`), all 64-byte cache-line aligned (`bytemuck::Pod` / `Zeroable`) and protected by per-section and per-block `CRC32C` checksums and a container SHA-256 Merkle root.

---

## 1. Sequence Vault Container (`.pvault` v31 `PVAULT31` & `.pvpack` `PVPACK11`)

A `.pvault` file is a 64-byte-aligned binary container divided into 8 canonical sections (with cold rANS delta payloads and compressed prose header pages optionally split into a companion `.pvpack` file):

| Section | Name | Contents |
| :--- | :--- | :--- |
| **Section 0** | `HeaderPage` (`32 KiB`) | Magic (`PVAULT31`), `entity_kind` (`full_length_protein` = `0` vs. `domain_slice` = `1`), topology mode, 8 section descriptors (`64 B`-aligned offsets + `CRC32C`), frozen static 12-bit rANS CDF tables, container SHA-256 Merkle root, and embedded 1,024-byte `RawProvenanceBlock`. |
| **Section 1** | `ClusterDirectory` | De-interleaved hot/cold cluster directory: hot `4 B` CSR `cluster_seq_offsets: [u32; num_clusters + 1]` + hot `2 B` `centroid_lens: [u16; num_clusters]`, followed by cold `24 B` `RawClusterDecodeMeta` records (offsets into Section 3 `CentroidArena` and Section 7 `DeltaArena`). Clusters are partitioned into **Range A** (`0..num_multi_clusters`, multi-member clusters) followed by **Range B** (`num_multi_clusters..num_clusters`, singleton clusters). |
| **Section 2** | `SequenceDirectory` | De-interleaved planar member arrays: hot `2 B` `seq_lens: [u16; num_seqs]` (full-length stored residue counts), plus Range-A multi-member `member_delta_lens: [u16; M]` (with `0xFFFF` sparse `u32` escape table for member frames $\ge 65,535\text{ B}$), `member_pct_id: [u8; M]`, `member_cov: [u8; M]`, and 32-member checkpointed `u32` delta offsets for $O(1)$ random member access (`M = multi_member_seq_end`). |
| **Section 3** | `CentroidArena` | De-interleaved hot arenas: 5-bit packed centroid amino acid sequences (`8` residues per `5` bytes), 2-bit column entropy bins, and optional 5-bit `State3Di-v2` structural states. |
| **Section 4** | `MetadataArena` | 2-level Superblock-LCP 64-bit `AsciiFenceKey64` + binary `PageSlot` front-coded accession B-tree (`1.88 µs` lookup), `RoaringBitmap` / `MonotonicRunBitmap` taxonomy, length, family, gene, `PE`, and `reviewed` facet indexes, hot organism name CSR, and `LZ4`/`Zstd`-compressed 128-sequence cold header pages (`HeaderPage`, stored in `.pvpack` when split). |
| **Section 5** | `SyncmerIndex` | Sharded (`65,536` clusters/shard, `u16` local IDs) inverted CSR index of context-free Open Syncmers (`k = 7, s = 2, t = 2` over 8-state `MurphyGroup` + exact 5-mers) with compact `1/2/3`-word run headers. |
| **Section 6** | `BiophysIndex` | Planar Structure-of-Arrays (`SoaBiophysView`, `PVSOA21`) storing 13 full-vault `1 B/seq` quantized mature-chain biophysical columns (`pi`, `gravy`, `charge`, `seq_entropy`, `aliphatic_index`, `cys`, `pro`, `trp_tyr`, `aromatic_pct`, `fcr`, `a280_01pct`, `max_hydro_19`, `cys_pct`), Range-B singleton-restricted Column 13 (`mean_res_mass_q`), 64-bit per-sequence terminus intactness bit-planes (`intact_n_term_bits`, `intact_c_term_bits`), planar 64-byte-aligned multi-member cluster zone maps (`zone_min_cols`, `zone_max_cols`, `zone_min_mw`, `zone_max_mw`, `cluster_mean_res_mass_q`, `cluster_termini_zones` for `C = num_multi_clusters`), and exact ingest-time 256-bin `VaultColumnStats` (`ColumnCdf256` + exact intact-terminus permille/counts) selectivity histograms. |
| **Section 7** | `DeltaArena` | Contiguous `PVPACK11` `MemberFrameView` envelopes (`[5-bit n_prefix \| rANS CoreDeltaBytes \| 5-bit c_suffix]`) reconstructing lossless full-length member sequences (`[n_prefix \| aligned_core \| c_suffix]`) and 1-based `AlignedCoreSpan` / `EmittedRowSpan` coordinates in a single pass (stored in `.pvpack` when split; streamed to viewport clients via `PVM2` 20-byte `BinaryRowHeader` tiles). |

---

## 2. 3D Structure Vault Container (`.p3d` v5, `.p3d.pack`, & `.p3d.p1d`)

A `.p3d` v5 file stores 3D macromolecular coordinates, `State3Di-v2` structural alphabets, `HETATM` cofactor contacts, missing-density polymer gap runs, and conformational ensembles in 7 canonical sections:

| Section | Name | Contents |
| :--- | :--- | :--- |
| **Section 0** | `Header` (`32 KiB`) | Magic (`PVAULT32`, version 5), 7 section descriptors (`64 B`-aligned + `CRC32C`), container SHA-256 Merkle root, and embedded 1,024-byte `RawProvenanceBlock`. |
| **Section 1** | `ChainJoinDir` | Sorted array of 16-byte `RawP3dChainEntry` join records (`SeqHash64`, `first_conf_id`, `conf_count`, and `span_len`). |
| **Section 2** | `ConformationDir` | Array of 32-byte `RawConformationEntry` descriptors indexing reference conformations (`State 0`, modality-disjoint `mean_quality_q`) and sparse conformational deltas (`States 1..M`). |
| **Section 3** | `State3DiArena` | 64-byte-aligned 5-bit packed `State3Di-v2` (18-feature chiral 4D VQ-VAE) structural states (`state3di_checkpoints` + `packed_3di`) and 5-bit packed amino acid sequences for direct 3D homology scanning. |
| **Section 4** | `ChainMetadataArena` | Columnar `SoaStructure3dView` (`PV3DSOA2` — 7 `1 B/chain` `u8` columns with a 2-byte modality union `[MeanPlddt \| MeanBFactorHalf, MinPlddt \| MaxBFactorHalf]` + `SourceKind`, `LicenseKind`, `HelixPct`, `SheetPct`, `CoilPct`, plus `2 B/chain` `resolution_hundredths` and `conf_counts`), 2-level Superblock-LCP front-coded chain accession index + SIFTS/wwPDB secondary accession mapping, embedded **`PV3DCOF2` Per-Ligand Chemistry & Cofactor Contact Sub-Arena** (`64 B` `#[repr(C, align(64))]` `RawCofactorSubArenaHeader`, `8 B` `RawLigandChemistryDesc` heavy-atom donor shell counts per `(chain, ccd_code)`, per-ligand `ModelAtomIdx0` contact CSRs for $\le 4.5\text{ Å}$ `HETATM` contacts, and inverted `RoaringBitmap`s; `0 B` apo overhead; legacy `PV3DCOF1` fails closed on open), embedded **`PV3DGAP1` Polymer Gap Sub-Arena** (`gap_arena_offset` in `RawSoaStructure3dHeader`; sparse CSR `gap_chain_ids: [u32; num_gapped_chains]` + `gap_run_offsets: [u32; num_gapped_chains + 1]` + `4 B` `PolymerGapRun` `{ atom_idx: u16, missing_residues: u16 }` entries for zero-pack-I/O canonical polymer span resolution across missing crystallographic density), embedded **`PV3DREF1` Chimeric Reference Segment Sub-Arena** (`0 B` on non-chimeric chains) and **`PV3DASM2` Biological Assembly 1 $SE(3)$ Sub-Arena**, `RawP3dColumnStats` (`6,208 B` wrapping `6,168 B` `P3dColumnStats` = 12 `ColumnCdf256` histograms with sentinel-bin joint-probability accounting), and compressed header pages (stored in `.p3d.pack`). |
| **Section 5** | `ConformationArena` | Reference `AnchoredTorsionFrame` v3 blocks (`16 B` header + explicit `anchor_residues` + `RigidAnchor` every $\le 25$ residues and immediately after any missing-density chain break $d(C_r, N_{r+1}) > 2.5\text{ Å}$ + sparse `PolymerGapRun`s + quantized $(\phi, \psi, \omega)$ torsions + 3-byte `QuantizedBondAngleResiduals` for `0.0178 Å` closed-loop NeRF v2 reconstruction + modality-elided per-residue `quality_q` + `0 B`-offset packed IUPAC sidechain $\chi_1..\chi_4$ dihedrals derived from `ChiMask::for_residue`) and rANS-encoded sparse conformational deltas (`States 1..M`, `DELTA_MASK_FLAG_HAS_VARIANT_BREAKS = 0x8000`, stored in `.p3d.pack` when split). |
| **Section 6** | `Syncmer3DiIndex` | Sharded (`65,536` chains/shard, `u16` local chain IDs) inverted CSR index (`PVSYNCM1`) of `State3Di-v2` Open Syncmers (`k = 7, s = 2, t = 2`) for sub-millisecond 3D fold prefiltering. |

---

## 3. Companion Sidecar Containers (`.p3d.p1d`, `dom.pdom`, `tax.pvtax`, `<vault>.p3djoin`)

| Sidecar | Magic / Version | Purpose & Layout |
| :--- | :--- | :--- |
| **`<name>.p3d.p1d`** | `PVAULT31` | Co-indexed 1D sequence vault (`P3dChainId(i) == SeqId(i) == ClusterId(i)`) generated by `pvault merge-3d`, providing full `Section 5 SyncmerIndex` and `Section 6 BiophysIndex` (including per-chain `SequenceTermini` intactness bit-planes) over standalone `.p3d` structure corpora. |
| **`<name>.dom.pdom`** | `PVDOM23` | Pfam domain envelope, normalized `DomainLocusId` CSR, & canonical `[p10, p50]` family length sidecar storing `seed` / `full` tier bitmaps, `seq_to_family`, `seq_to_locus`, per-protein canonical `RawCanonicalDomainLocus` CSR (`protein_locus_offsets`, `loci`), `locus_seq_ids` member CSR, and 64B-aligned `family_len_p10_p50`. |
| **`tax.pvtax`** | `PVTAX10` | 64-byte-aligned Euler-tour NCBI taxonomy hierarchy sidecar (`3.03M` nodes, `DfsRank` entry/exit intervals `[lo_dfs_rank, hi_dfs_rank]` for $O(1)$ clade subtree containment, scientific/common name dictionaries, and `TaxId -> DfsRank` lookup table). |
| **`<vault>.p3djoin`** | `P3DJOIN2` (v10) | Persistent bidirectional cross-vault join sidecar between a `.pvault` sequence vault and its companion `.p3d` structure vault (`acc_matches` & `clusters_with_3d` bitmaps, sorted `16 B` `P3dJoinEntry` bijective certified coordinate windows (`seq_start_0based`, `chain_start_0based`, `chain_atom_len`, `P3dJoinFlags`), and $O(1)$ `chain_to_seq_id: [u32; p3d_num_chains]` reverse array), validated at open time via 64-byte `P3dJoinParentStamp` SHA-256 Merkle root comparison. |
