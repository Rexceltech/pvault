# CLI Reference & Walkthrough

The `pvault` binary provides 12 subcommands for inspecting, searching, slicing, and analyzing `.pvault` and `.p3d` containers. All read/query subcommands support `--output-format text|json`.

---

## 1. Vault Inspection & Epistatic Analysis (`inspect`)

```bash
# Vault-wide overview (section sizes, bits/residue, provenance)
pvault inspect --vault pfam_seed.pvault

# Inspect a specific cluster (conservation, Shannon entropy, Neff)
pvault inspect --vault pfam_seed.pvault --cluster-id 0

# Include top APC-corrected Mutual Information (MI_APC) epistatic couplings
# and evaluate mutational fitness (Delta E) for a candidate construct
pvault inspect \
  --vault pfam_seed.pvault \
  --cluster-id 0 \
  --epistasis \
  --construct-seq "ACDEFGHIKLMNPQRSTVWY..."
```

---

## 2. Sub-Millisecond Accession & Architecture Lookup (`lookup`)

```bash
# Exact accession or prefix lookup
pvault lookup --vault pfam_seed.pvault --accession "P00533"
pvault lookup --vault pfam_seed.pvault --prefix "EGFR_" --limit 20

# Match all domain slices for a UniProt stem and reconstruct N-to-C domain architecture
pvault lookup --vault pfam_seed.pvault --stem "P00533" --architecture

# Exact ungapped sequence lookup via 64-bit SeqHash64
pvault lookup --vault pfam_seed.pvault --seq-hash "MKTIIALSYIFCLVFA..."
```

---

## 3. Metadata & Structural Quality Filtering (`filter`)

```bash
# Filter by NCBI Taxonomy ID, species mnemonic, length window, and 3D structure quality
pvault filter \
  --vault pfam_seed.pvault \
  --p3d afdb_swissprot.p3d \
  --tax-id 9606 \
  --exclude-tax-id 10090 \
  --species HUMAN \
  --min-len 100 \
  --max-len 500 \
  --min-plddt 80
```

---

## 4. Homology, Motif, & 3D Structural Search (`search`)

```bash
# Two-stage Open Syncmer + SWAR Gotoh affine-gap DP sequence homology search
pvault search \
  --vault pfam_seed.pvault \
  --seq "MKTIIALSYIFCLVFA..." \
  --min-id 35 \
  --min-cov 70 \
  --max-evalue 1e-5

# PROSITE regular expression / NFA motif scan (with optional deep member verification)
pvault search \
  --vault pfam_seed.pvault \
  --motif "[LIVM]-x(2)-G-{P}-[ST]" \
  --deep-motif

# Foldseek-style 3Di structural homology search against a .p3d vault
pvault search \
  --vault pfam_seed.pvault \
  --p3d afdb_swissprot.p3d \
  --structure-3di "AF-P00533-F1"
```

---

## 5. MSA Materialization & Subsampling (`msa`)

```bash
# Export an .a3m alignment filtered by taxonomy, column slice, and diversity subsampling
pvault msa \
  --vault pfam_seed.pvault \
  --cluster PF00001 \
  --tax-id 9606 \
  --col-start 0 \
  --col-len 120 \
  --subsample "hhfilter:90:128" \
  --sdp "189D, 216G, !226A" \
  --output pf00001_human.a3m
```

---

## 6. Ancestral Sequence Reconstruction (`asr`) & 3D Geometry (`measure-3d`)

```bash
# Compute Neighbor-Joining / UPGMA phylogeny and reconstruct ancestral sequence at node 0
pvault asr \
  --vault pfam_seed.pvault \
  --cluster PF00001 \
  --tree-method nj \
  --node-id 0

# Measure local anchored NeRF Cα/Cβ distances, Kabsch TM-score, and Cα-lDDT
pvault measure-3d \
  --p3d afdb_swissprot.p3d \
  --chain "AF-P00533-F1" \
  --pairs "10:45,22:88"

# Export reconstructed backbone + Cβ coordinates as a standard PDB file
pvault export-pdb \
  --p3d afdb_swissprot.p3d \
  --chain "AF-P00533-F1" \
  --output P00533.pdb
```

---

## 7. ColabFold Monomer & Multimer Synthesis (`colabfold`)

```bash
# Synthesize a ColabFold-compatible .tar.gz bundle (uniref.a3m, pair.a3m, pdb70.m8)
pvault colabfold \
  --vault uniref30.pvault \
  --p3d afdb_swissprot.p3d \
  --fasta complex_query.fasta \
  --output colabfold_msa.tar.gz \
  --pair-strategy greedy
```
