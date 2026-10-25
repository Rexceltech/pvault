# Container Architecture & Binary Formats

`pvault` uses two orthogonal, zero-copy `mmap` container formats protected by per-section and per-block `CRC32C` checksums.

---

## 1. Sequence Vault Container (`.pvault` v6 & `.pvpack`)

A `.pvault` file is a 64-byte-aligned binary container divided into 7 canonical sections:

| Section | Name | Contents |
| :--- | :--- | :--- |
| **Section 0** | `HeaderPage` (`32 KiB`) | Magic (`PVAULT06`), topology mode, section descriptors, frozen static rANS CDF tables, and the embedded 1,024-byte `RawProvenanceBlock`. |
| **Section 1** | `ClusterDirectory` | Array of 32-byte `RawClusterMeta` records (centroid length, member count, offsets into Sections 3 & 6). |
| **Section 2** | `SequenceDirectory` | Array of 8-byte `RawSeqEntry` records (`ClusterId`, `IdentityBucket`, length, and checkpointed delta offsets for $O(1)$ random member access). |
| **Section 3** | `CentroidArena` | De-interleaved hot arenas: 5-bit packed centroid amino acid sequences, 2-bit column entropy bins, and optional 5-bit `3Di` structural states. |
| **Section 4** | `MetadataArena` | Front-coded accession dictionary, `RoaringBitmap` taxonomy/length/family facet indexes, and `LZ4`/`Zstd`-compressed 128-sequence header pages (stored in companion `.pvpack` when split). |
| **Section 5** | `SyncmerIndex` | Sharded (`65,536` clusters/shard, `u16` local IDs) inverted CSR index of context-free Open Syncmers (`k = 7, s = 2, t = 2`). |
| **Section 6** | `DeltaPayload` | Contiguous 32-bit rANS-encoded `SequenceDelta` bitstreams conditioned on BLOSUM62 substitution ranks and column entropy bins. |

---

## 2. 3D Structure Vault Container (`.p3d` v1 & `.p3d.pack`)

A `.p3d` file stores 3D macromolecular coordinates and conformational ensembles orthogonally to `.pvault`, linked at query time via sorted accession/stem join keys:

| Section | Name | Contents |
| :--- | :--- | :--- |
| **Section 0** | `HeaderPage` (`32 KiB`) | Magic (`PVAULT3D`), section descriptors, and embedded 1,024-byte `RawProvenanceBlock`. |
| **Section 1** | `ChainDirectory` | Sorted array of 32-byte `RawP3dChainEntry` records (`SeqHash64`, chain length, mean pLDDT, experimental resolution, structure source, and state counts). |
| **Section 2** | `State3DiArena` | Contiguous 5-bit packed Foldseek-compatible `State3Di` structural alphabets and 5-bit packed amino acid sequences for direct 3D homology scanning. |
| **Section 3** | `ConformationDirectory` | Array of 32-byte `RawConformationEntry` descriptors indexing reference conformations (State 0) and sparse conformational deltas (State $k > 0$). |
| **Section 4** | `ChainMetadataArena` | Front-coded chain accession index (`AF-P00533-F1`, PDB chains), taxonomy/source facets, and compressed header pages (stored in `.p3d.pack`). |
| **Section 5** | `GeometryPayload` | Reference `AnchoredTorsionFrame` blocks (`RigidAnchor` every 16 residues + quantized $(\phi, \psi, \omega)$ torsions + 3-byte bond-angle residuals + per-residue pLDDT/$B$-factors) and rANS-encoded sparse conformational deltas. |
