# Ingestion & Dataset Setup Guide

`pvault` supports streaming ingestion from standard MSA, clustering, taxonomy, and 3D macromolecular structure formats into zero-copy `.pvault` (`PVAULT30`), `.p3d` (v2), and `tax.pvtax` containers.

---

## 1. Sequence & MSA Ingestion (`pvault ingest`)

### Supported Input Formats
| Input Format | Flag / Detection | Description |
| :--- | :--- | :--- |
| **Stockholm (`.sto`, `.sto.gz`, `.seed.gz`)** | `--input <path>` (`--format stockholm`) | Standard Pfam / Rfam Stockholm alignments (`#=GF AC`, `#=GS ... DE TaxID=...`). Supports comma-separated multi-tier inputs (`Pfam-A.seed.gz,Pfam-A.rp15.gz,Pfam-A.rp35.gz`). |
| **Single `.a3m` or Directory of `.a3m`** | `--input <path>` (`--format a3m`) | Pre-aligned A3M files; converted into referential deltas in a single $O(L)$ linear pass without dynamic programming. |
| **A3M Tar Archive (`.a3m.tar`, `.a3m.tar.gz`)** | `--input <path>` (`--format a3m-tar`) | Streaming tar archive of `.a3m` alignments. |
| **MMseqs2 `ffdata` + `ffindex`** | `--input <ffdata> [--ffindex <ffindex>]` | Lock-free positional `pread64` ingestion of MMseqs2/HH-suite alignment databases (`--format ffindex`). |
| **Unaligned `FASTA` + `clusters.tsv`** | `--input <fasta> --clusters-tsv <tsv>` | Aligns cluster members against each representative centroid via SIMD/SWAR Gotoh DP (`--format fasta-tsv`). |
| **ColabFold 4-File TSV Quartet** | `--input <prefix_or_dir>` (`--format colabfold-tsv`) | Out-of-core bucketed ingestion of `*_rep_seq.fasta`, `*_clu_seq.tsv`, `*_aln.tsv`, and `*_seq.tsv`. |

### Example: Ingesting `Pfam-A.seed` with Embedded Provenance
```bash
pvault ingest \
  --input Pfam-A.seed.gz \
  --output pfam_seed.pvault \
  --source-preset pfam-a \
  --release "37.0" \
  --license cc0-1.0 \
  --source-url "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.seed.gz"
```

> [!NOTE]
> **Companion `.pvpack` Files**: By default, `pvault` separates hot index/centroid arenas (`.pvault`) from cold compressed sequence header pages and rANS delta streams (`.pvpack`) so hot homology searches never pollute OS page cache with cold description strings.

---

## 2. 3D Structure Ingestion (`pvault ingest-3d`) & Merging (`pvault merge-3d`)

`pvault ingest-3d` converts atomic coordinates (`N`, `CA`, `C`, `O`, `CB`) and `HETATM` cofactors from `.pdb`, `.cif` (mmCIF / ModelCIF), `.gz`, directories, or AlphaFold `.tar` bundles into a `.p3d` v2 Structure Vault containing:
- Anchored NeRF v2 internal coordinates (`ANCHOR_STRIDE = 25` residues + bond-angle residuals, `< 0.02 Å` closed-loop reconstruction RMSD)
- Precomputed 5-bit packed Foldseek-compatible `State3Di-v2` structural alphabets and `Syncmer3DiIndex` (`Section 6`)
- Embedded `PV3DCOF1` cofactor contact sub-arena ($\le 4.5\text{ Å}$ `HETATM` bitmaps) and sorted UniProt/PDB chain join keys

### Example: Ingesting an AlphaFold Swiss-Prot Tar Archive
```bash
pvault ingest-3d \
  --input swissprot_pdb_v4.tar \
  --output afdb_swissprot.p3d \
  --source afdb-swissprot \
  --source-preset afdb-v4 \
  --release "v4" \
  --license cc-by-4.0 \
  --citation "Varadi et al., Nucleic Acids Research (2024)"
```

### Zero-Redecode Structure Vault Merging (`pvault merge-3d`)
Combine multiple `.p3d` vaults (for example, experimental `wwPDB` structures and predicted `AFDB` models) into a unified `structures.p3d` + co-indexed `structures.p3d.p1d` sequence companion without re-decoding NeRF geometry. Pass `--sifts <pdb_chain_uniprot.tsv.gz>` and `--sifts-taxonomy <pdb_chain_taxonomy.tsv.gz>` (supported on both `pvault ingest-3d` and `pvault merge-3d`) to backfill per-chain EBI SIFTS UniProt cross-references, 1-based domain starts, and NCBI `TaxId`s:

```bash
pvault merge-3d \
  --input wwpdb.p3d,afdb_swissprot.p3d \
  --sifts pdb_chain_uniprot.tsv.gz \
  --sifts-taxonomy pdb_chain_taxonomy.tsv.gz \
  --output structures.p3d \
  --json
```

---

## 3. NCBI Taxonomy Sidecar Ingestion (`pvault ingest-taxonomy`)

Build the 64-byte-aligned Euler-tour NCBI taxonomy hierarchy sidecar (`tax.pvtax`, `PVTAX001`) from an NCBI `taxdump` directory (`nodes.dmp` + `names.dmp`) or MMseqs2 `*_taxonomy` dump for $O(1)$ clade subtree interval filtering (`clade = 'Mammalia'` or `clade = 40674`):

```bash
pvault ingest-taxonomy \
  --input /path/to/taxdump \
  --output tax.pvtax \
  --release "2026_01"
```

---

## 4. Training the `State3Di-v2` Structural Alphabet (`pvault train-3di`)

Re-train or benchmark the 18-feature chiral 4D VQ-VAE `State3Di-v2` structural alphabet centroids and log-odds substitution matrix against Pfam clan pairs and held-out `SCOPe40` domains:

```bash
pvault train-3di \
  --p3d afdb_swissprot.p3d \
  --vault pfam_a.pvault \
  --clans-tsv Pfam-A.clans.tsv.gz \
  --scope40-p3d scope40.p3d \
  --min-plddt 80 \
  --json
```
