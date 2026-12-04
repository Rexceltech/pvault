# Ingestion & Dataset Setup Guide

`pvault` supports streaming ingestion from standard MSA, clustering, taxonomy, and 3D macromolecular structure formats into zero-copy `.pvault` (`PVAULT31`), `.p3d` (v5), and `tax.pvtax` (`PVTAX10`) containers. Full-length sequence presets (`sprot`, `uniref30`, `envdb`, `fasta-tsv`) tag `entity_kind = full_length_protein` and preserve unaligned N/C member overhangs (`[n_prefix | aligned_core | c_suffix]`) in `PVPACK11` while recording per-sequence biological terminus intactness (`has_intact_n_term`, `has_intact_c_term`) in `Section 6`; domain-family presets (`pfam-a` Stockholm) tag `entity_kind = domain_slice` and resolve boundary terminus intactness against `uniprot_sprot.dat[.gz]` (`ID ... NNN AA.` & `Flags: Fragment;`).

---

## 1. Sequence & MSA Ingestion (`pvault ingest`)

### Supported Input Formats
| Input Format | Flag / Detection | Description |
| :--- | :--- | :--- |
| **Stockholm (`.sto`, `.sto.gz`, `.seed.gz`)** | `--input <path>` (`--format stockholm`) | Standard Pfam / Rfam Stockholm alignments (`#=GF AC`, `#=GS ... DE TaxID=...`). Supports comma-separated multi-tier inputs (`Pfam-A.seed.gz,Pfam-A.full.gz`). |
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
  --release "39.0" \
  --license cc0-1.0 \
  --source-url "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.seed.gz"
```

> [!NOTE]
> **Companion `.pvpack` Files**: By default, `pvault` separates hot index/centroid arenas (`.pvault`) from cold compressed sequence header pages and rANS delta streams (`.pvpack`) so hot homology searches never pollute OS page cache with cold description strings.

### Pre-Ingest Preflight Validation & Reference Table Enrichment
Before allocating temporary spools or scanning multi-gigabyte archives, `pvault ingest`, `pvault ingest-3d`, and `pvault merge-3d` run fail-fast preflight checks:
- **Evicted Stub & Empty Input Detection**: Rejects missing or `0`-byte source files (including `ColabFold` 4-file quartet stubs previously punched/truncated via `--evict-source`) with actionable restoration guidance.
- **UniProt Reference Enrichment (`--speclist`, `--uniprot-dat`, `--no-reference-join`)**: Automatically discovers `<output_dir>/.reference/speclist.txt` and `<output_dir>/.reference/uniprot_sprot.dat[.gz]` (including parent `.reference/` lookup when staging into dot-prefixed directories such as `.p3d_staging`). Canonical sequence presets (`sprot`, `pfam`, `uniref30`, `envdb`) require both reference tables unless `--no-reference-join` is passed.
- **Companion 3D Vault Compatibility**: When a companion `structures.p3d` (or `--p3d <path>`) is present alongside `pvault ingest`, its `.p3d` and `.p3d.p1d` headers are verified up front so stale companion schemas fail immediately rather than after multi-hour sequence parsing.
- **Hardlink Shadow & Disk Headroom Checks**: Warns when existing target vaults have `st_nlink > 1` (where unlinking the target path alone will not reclaim filesystem extents) and checks `statvfs` free-space floors before streaming begins.

---

## 2. 3D Structure Ingestion (`pvault ingest-3d`) & Merging (`pvault merge-3d`)

`pvault ingest-3d` converts atomic coordinates (`N`, `CA`, `C`, `O`, `CB`) and `HETATM` cofactors from `.pdb`, `.cif` (mmCIF / ModelCIF), `.gz`, flat or divided 2-character shard directories (such as `wwPDB` `mmCIF` trees, deduplicating `.pdb`/`.ent` entries when a matching `.cif` stem exists in the same directory), or AlphaFold `.tar` bundles into a `.p3d` v5 Structure Vault containing:
- Anchored NeRF v2 internal coordinates (`ANCHOR_STRIDE = 25` residues + bond-angle residuals, `< 0.02 Å` closed-loop reconstruction RMSD)
- Precomputed 5-bit packed Foldseek-compatible `State3Di-v2` structural alphabets and `Syncmer3DiIndex` (`Section 6`)
- Embedded `PV3DCOF2` per-ligand heavy-atom donor-chemistry & cofactor contact sub-arena (`64 B` header, `8 B` `RawLigandChemistryDesc`, per-ligand `ModelAtomIdx0` contact CSRs & $\le 4.5\text{ Å}$ `HETATM` bitmaps; `0 B` apo overhead) and sorted UniProt/PDB chain join keys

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

### Zero-Redecode Structure Vault Merging & Schema Upgrades (`pvault merge-3d`)
Combine multiple `.p3d` vaults (for example, experimental `wwPDB` structures and predicted `AFDB` models) into a unified `structures.p3d` + co-indexed `structures.p3d.p1d` sequence companion without re-decoding NeRF geometry. `pvault merge-3d` can also upgrade a single existing `.p3d` vault via a staged output path (for example, `--input structures.p3d --output structures_new.p3d` followed by atomic `mv -f` across the 4 `.p3d`/`.pack`/`.p1d`/`.p1d.pvpack` files) across `.p1d` `Section 6` biophysical column schema updates without re-parsing raw `.cif` archives. Pass `--sifts <pdb_chain_uniprot.tsv.gz>` and `--sifts-taxonomy <pdb_chain_taxonomy.tsv.gz>` (and optional `--speclist` / `--uniprot-dat` / `--no-reference-join`, supported on both `pvault ingest-3d` and `pvault merge-3d`) to backfill per-chain EBI SIFTS UniProt cross-references, 1-based domain starts, and NCBI `TaxId`s:

```bash
pvault merge-3d \
  --input wwpdb.p3d,afdb_swissprot.p3d \
  --sifts pdb_chain_uniprot.tsv.gz \
  --sifts-taxonomy pdb_chain_taxonomy.tsv.gz \
  --output structures.p3d \
  --json
```

To regenerate companion `<vault>.p3djoin` (`P3DJOIN2` v10) cross-vault join sidecars against an existing `structures.p3d` archive without re-merging `.p3d` payloads (automatically skipping `colabfold-envdb` metagenomic vaults and co-indexed `.p3d.p1d` companions):

```bash
pvault merge-3d \
  --output structures.p3d \
  --refresh-p3djoin \
  --json
```

### Zero-Copy Domain Sidecar Upgrade (`pvault refresh-pdom`)
Upgrade or rebuild a companion `<vault>.pdom` (`PVDOM23` normalized `DomainLocusId` CSR + `[p10, p50]` family length bounds) directly from `Section 4` of an existing `.pvault` without re-ingesting `.pvault` or `.pvpack` payloads:

```bash
pvault refresh-pdom pfam_a.pvault \
  --uniprot-sprot-dat .reference/uniprot_sprot.dat.gz \
  --speclist .reference/speclist.txt \
  --json
```

---

## 3. NCBI Taxonomy Sidecar Ingestion (`pvault ingest-taxonomy`)

Build the 64-byte-aligned Euler-tour NCBI taxonomy hierarchy sidecar (`tax.pvtax`, `PVTAX10`) from an NCBI `taxdump` directory (`nodes.dmp` + `names.dmp`) or MMseqs2 `*_taxonomy` dump for $O(1)$ clade subtree interval filtering (`clade = 'Mammalia'` or `clade = 40674`):

```bash
pvault ingest-taxonomy \
  --input /path/to/taxdump \
  --output tax.pvtax \
  --release "2026_01"
```

---

## 4. Training the `State3Di-v2` Structural Alphabet (`pvault train-3di`)

Re-train or benchmark the 18-feature chiral 4D VQ-VAE `State3Di-v2` structural alphabet centroids and log-odds substitution matrix against Pfam clan pairs and held-out CATH v4.3.0 (`CC-BY-4.0`) superfamilies:

```bash
pvault train-3di \
  --p3d structures.p3d \
  --vault pfam_a.pvault \
  --clans-tsv Pfam-A.clans.tsv.gz \
  --cath-list cath-domain-list-v4_3_0.txt \
  --cath-boundaries cath-domain-boundaries-seqreschopping-v4_3_0.txt \
  --min-plddt 80 \
  --json
```

---

## 5. Extracting Zero-Leakage Tri-Modal Topology Training Shards (`pvault extract-topo-train`)

Extract 64-byte-aligned `PVTSHD01` binary training shards (`shard_*.pvtshd` + `manifest.json`) with 1D sequence, production-parity MSA column profiles (`has_intact_n_term` filtered on N-terminal columns `0..70`), full-length AFDB 3D features (strictly excluding cleaved experimental `PDB100` N-terminal masks), 13-state graph-disjoint partial-label CRF bitmasks, 5-fold `<30%`-ID cluster-stratified CV IDs, and repeatable 4-axis benchmark quarantine (`--exclude-tsv` / `--exclude-fasta`):

```bash
pvault extract-topo-train \
  --u30-vault uniref30.pvault \
  --sprot-vault sprot.pvault \
  --p3d structures.p3d \
  --tax tax.pvtax \
  --sorting-tm-tsv sprot_sorting_tm.tsv \
  --soluble-pe1-tsv sprot_soluble_pe1.tsv \
  --exclude-tsv holdout_signal.tsv \
  --exclude-fasta holdout_topology.3line.fasta \
  --bias-audit-report slab_bias_audit.md \
  --out-dir topo_shards/ \
  --json
```

---

## 6. Extracting Unsupervised Multimodal VEP Training Shards (`pvault extract-vep-train`)

Extract 64-byte-aligned zero-copy `mmap` `PVVSHD01` binary training shards (`shard_<gen>_NNN.pvvshd` + `manifest.json`, 22 sections) for purely unsupervised multimodal variant effect prediction (zero DMS or clinical labels read). Includes 3 stratified corpora (`pdb100` experimental structures with up to 4 Kabsch-aligned conformers, non-overlapping `afdb_swissprot`, and viral/disordered/long `msa_only` clusters), canonical 3D local geometry (`DSSP`, `State3Di-v2`, `HSE_up`/`HSE_down`), 5-fold unseen-fold transitive CV (`uniref30`, `sprot`, `seq_hash64`, `CATH v4.3.0` H-superfamily, and `Pfam-A` clan/family with `> 2%` hub-cap guard), 3 nested phylogenetic MSA depth tiers (`Shallow <= 16 ⊆ Mid <= 64 ⊆ Full <= 512`) with 3 distance shells, bounded sparse CSR APC-MI edges, diverse homologs, clade-balanced deep AA + indel targets, and masked training-only auxiliary targets (`BioAssembly` 1 oligomer interfaces, `BioLiP2` ligand/metal sites, Swiss-Prot active/binding/disulfide/PTM/nucleic-binding sites, multi-conformer Cα RMSF / z-scored B-factors, `PVTOPO01` v2 13-state posteriors, and `tax.pvtax` cross-kingdom conservation & evolutionary rate):

```bash
pvault extract-vep-train \
  --p3d structures.p3d \
  --u30-vault uniref30.pvault \
  --sprot-vault sprot.pvault \
  --tax tax.pvtax \
  --pfam-vault pfam_a.pvault \
  --pfam-pdom pfam_a.pdom \
  --pfam-clans Pfam-A.clans.tsv.gz \
  --cath-dir cath/ \
  --sprot-dat uniprot_sprot.dat.gz \
  --pvtopo-weights pvtopo01_v2.pvtopo \
  --out-dir vep_shards/ \
  --threads 6 \
  --json
```
