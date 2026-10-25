# Ingestion & Dataset Setup Guide

`pvault` supports streaming ingestion from standard MSA, clustering, and 3D macromolecular structure formats into zero-copy `.pvault` and `.p3d` containers.

---

## 1. Sequence & MSA Ingestion (`pvault ingest`)

### Supported Input Formats
| Input Format | Flag / Detection | Description |
| :--- | :--- | :--- |
| **Stockholm (`.sto`, `.sto.gz`, `.gf.gz`)** | `--input <path>` | Standard Pfam / Rfam Stockholm alignments (`#=GF AC`, `#=GS ... DE TaxID=...`). |
| **Single `.a3m` or Directory of `.a3m`** | `--input <path>` | Pre-aligned A3M files; converted into referential deltas in a single $O(L)$ linear pass without dynamic programming. |
| **A3M Tar Archive (`.a3m.tar`, `.a3m.tar.gz`)** | `--input <path>` | Streaming tar archive of `.a3m` alignments. |
| **MMseqs2 `ffdata` + `ffindex`** | `--input <ffdata> [--ffindex <ffindex>]` | Lock-free positional `pread64` ingestion of MMseqs2/HH-suite alignment databases. |
| **Unaligned `FASTA` + `cluster.tsv`** | `--input <fasta> --cluster-tsv <tsv>` | Aligns cluster members against each representative centroid via SIMD/SWAR Gotoh DP. |
| **ColabFold 4-File TSV Quartet** | `--input <prefix_or_dir>` | Out-of-core bucketed ingestion of `*_rep_seq.fasta`, `*_clu_seq.tsv`, `*_aln.tsv`, and `*_seq.tsv`. |

### Example: Ingesting `Pfam-A.seed`
```bash
pvault ingest \
  --input Pfam-A.seed.gz \
  --output pfam_seed.pvault \
  --dataset-name "Pfam-A.seed" \
  --dataset-version "37.0" \
  --license CC0-1.0
```

> **Companion `.pvpack` Files**: By default, `pvault` separates hot index/centroid arenas (`.pvault`) from cold compressed sequence header pages (`.pvpack`) so hot homology searches do not pollute OS page cache with cold description strings.

---

## 2. 3D Structure Ingestion (`pvault ingest-3d`)

`pvault ingest-3d` converts atomic coordinates (`N`, `CA`, `C`, `O`, `CB`) from `.pdb`, `.cif` (mmCIF / ModelCIF), `.gz`, directories, or AlphaFold `.tar` bundles into a `.p3d` Structure Vault containing:
- Anchored NeRF v2 internal coordinates (`ANCHOR_STRIDE = 16` residues, `< 0.10 Å` reconstruction RMSD)
- Precomputed 5-bit packed Foldseek-compatible `State3Di` structural alphabets
- Sorted UniProt/PDB chain join keys for $O(\log N)$ cross-table joins with `.pvault`

### Example: Ingesting an AlphaFold Swiss-Prot Tar Archive
```bash
pvault ingest-3d \
  --input swissprot_pdb_v4.tar \
  --output afdb_swissprot.p3d \
  --dataset-name "AFDB-SwissProt" \
  --dataset-version "v4" \
  --license CC-BY-4.0 \
  --citation "Varadi et al., Nucleic Acids Research (2024)"
```

---

## 3. Stamping or Updating Provenance (`pvault stamp-provenance`)

You can inspect or update the embedded Section 0 provenance block (`1,024 B`, CRC32C-protected) in an existing `.pvault` or `.p3d` container in-place:

```bash
pvault stamp-provenance \
  --vault pfam_seed.pvault \
  --dataset-name "Pfam-A.seed" \
  --dataset-version "37.0" \
  --license CC0-1.0 \
  --source-url "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.seed.gz"
```
