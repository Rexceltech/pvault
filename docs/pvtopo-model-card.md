# `PVTOPO` Model Card & Release History (`PVTOPO01` v3 Active)

`PVTOPO01` (`v3`, 5-fold `A1`) is a compact (`8.46 MiB`), pure-CPU **Tri-Modal Transmembrane Topology & Signal Peptide Predictor** integrated natively into `pvault` (`pvault audit`).

From a single deterministic forward pass, `PVTOPO01` v3 predicts per-residue calibrated posteriors, exact class confidences, and constrained **semi-Markov (`D_min = 10 aa` minimum TM helix duration)** 13-state linear-chain CRF Viterbi topology paths spanning:

- **Secretory & Targeting Peptides**: `Sec/SPI`, prokaryotic `Sec/SPII` (lipoprotein), `Tat`, mitochondrial (`mTP`), and chloroplast (`cTP`) transit peptides with cleavage-site localization
- **Transmembrane Topologies**: $\alpha$-helical transmembrane spans (`AlphaTM` with minimum `10 aa` physical span duration and inside/outside cytoplasmic vs. luminal/extracellular `TOPO_DOM` orientation) and outer-membrane $\beta$-barrels (`BetaOMP`)
- **Soluble Globular Proteins**: Calibrated low-FPR discrimination against cytosolic/nuclear non-secretory chains (including hydrophobic Walker-A motifs and N-terminally truncated 3D structures)

All inference executes in pure safe Rust (`#![forbid(unsafe_code)]`) over zero-copy `mmap`-backed 64-byte-aligned BLIS panels (`3.5 ms` 1-fold / `~17 ms` full 5-fold ensemble at `L = 400` on 1 AVX2 CPU core — zero GPU, zero PyTorch, and WASM `simd128` compatible).

---

## 1. Official Pre-Trained Checkpoint & Checksums

| Artifact | Size | Members (`K`) | Precision | SHA-256 | License |
| :--- | ---: | :---: | :---: | :--- | :--- |
| **`pvtopo01_v3_a1_5fold.pvtopo`** | `8,870,016 B` (`8.46 MiB`) | `5` (5-fold ensemble) | Pure `f32` | `8d0505eef94d75dbca5750166de18a4b6a0a3d4b7583b0ea979db7e69ef50965` | [`CC-BY-NC-4.0`](../LICENSE-MODEL.md) |

- **Download (Hugging Face, ungated)**: <https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvtopo01_v3_a1_5fold.pvtopo>

---

## 2. Architecture & Multimodal Contract

- **Backbone (`A1`)**: 6-block dilated 1D ConvNeXt (`C = 128` channels, dilations `[1, 2, 4, 8, 16, 32]`, `59`-channel tri-modal input stem) feeding a **semi-Markov `D_min = 10 aa` 13-state linear-chain CRF** (`PVTOPO01` format v2) with per-regime Gibbs temperature calibration (`T* = [1.184, 1.209, 1.140, 1.149]`).
- **Tri-Modal Input (`59` channels, `use_biophys_1d = false`, `use_slab_channels = false`)** with strict modality-dropout training (`1D-only`, `1D+MSA`, `1D+3D`, `1D+MSA+3D`):
  - **1D Sequence & Positional / Taxonomy Cues (`30` channels)**: `21`-ch AA one-hot (`20` canonical + `1` unknown), `4`-ch coarse taxonomy superkingdom one-hot, and `5`-ch length-invariant N/C-terminal positional encodings (zero hand-engineered 1D biophysical propensity channels).
  - **MSA Profile (`23` channels)**: `20` Ekeberg-weighted column amino-acid frequencies, `1` gap occupancy (`gap_frac`), `1` normalized Shannon entropy (`norm_entropy`), and `1` binary `has_msa_col` validity indicator (no explicit $N_{\text{eff}}$ depth channel).
  - **3D Geometry (`6` channels)**: Full-length AFDB local backbone secondary structure (`dssp_h`, `dssp_e`, `dssp_c`), normalized `HSE-up` solvent exposure (`hse_up_norm`), `pLDDT` (`plddt_norm`), and binary `has_3d_col` validity mask (zero 3D membrane-slab input channels; trained with adversarial N-terminal 30-aa 3D masking and `SilverSlab3d` partial masking so truncated crystal structures never trigger false-positive signal peptides).
- **Exact Parity**: Zero-PyTorch pure-Rust inference matches PyTorch golden references `8 / 8` on exact Viterbi paths (`max |Δ emissions| = 8.64e-7`, `max |Δ log_z| = 1.91e-6`, `max |Δ posteriors| = 3.04e-6`).
- **3D Hybrid Integration**: Inside `pvault audit`, `PVTOPO01` v3 fuses seamlessly with deterministic Wimley–White 3D membrane-slab geometry and Chow-thresholded (`>= 0.85`) orientation confidence anchoring.

---

## 3. Training Corpus, Axis-5 Quarantine & Licensing

- **Commercial-Clean, Axis-5 Quarantined Corpus (`PVTSHD02` v3)**: `10,411` proteins (`5,411` `< 30%`-ID clusters) built exclusively from commercial-permissive sources (`CC-BY-4.0` non-rule Swiss-Prot + deterministic 3D membrane-slab labeling over `CC0-1.0` `PDB100` & `CC-BY-4.0` `AFDB`; zero `OPM` or `PDBTM` data).
- **Strict 5-Axis Dual-Oracle Quarantine**: Enforces zero exact-accession, `SeqHash64`, `UniRef30`, `Swiss-Prot` cluster, AND **Axis-5 local Smith–Waterman homology quarantine (`>= 30%` local SW identity over `>= 40 aa` with `>= 50%` shorter-chain coverage, or `>= 30%` over the N-terminal `70 aa` with `>= 15 aa` aligned, at `E <= 1e-3`)** against both external blind evaluation sets (`uniprot_signal_peptide` and all `16,147` `DeepTMHMM` benchmark proteins).
- **Licensing**:
  - `pvault` source code (`crates/`, `scripts/`): **`AGPL-3.0-or-later`** ([`LICENSE`](../LICENSE)).
  - Official pre-trained `PVTOPO01` weights (`*.pvtopo`): **`CC-BY-NC-4.0`** ([`LICENSE-MODEL.md`](../LICENSE-MODEL.md)). Commercial dual licensing is available via **[support@rexceltech.com](mailto:support@rexceltech.com)**.

---

## 4. Blind External Scientific Oracle Performance (`pvtopo01_v3_a1_5fold.pvtopo`)

### 4.1 Signal Peptide & Transit Peptide Benchmark (`uniprot_signal_peptide`, `n = 3,465` + `294` Human `mTP`)

| Metric | 1D-Only *(Tax=Unknown)* | `1D+MSA` | **`1D+MSA+3D`** | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`Sec/SPI` MCC / F1** | `0.9281` / `0.9440` | `0.9655` / `0.9734` | **`0.9771` / `0.9823`** | Precision `0.9836`, Recall `0.9811` |
| **All SP MCC (`SPI+SPII+Tat`)** | `0.9505` | `0.9692` | **`0.9798`** | — |
| **Cleavage Site Exact (±0 aa) / ±2 aa** | `0.6537` / `0.8111` | `0.7204` / `0.8753` | **`0.7204` / `0.8804`** | `+15.12 pp` ±2 aa cleavage over 1D HMM |
| **SP vs. TM1 Confusion FPR (`n = 228`, ↓)** | `0.0746` | `0.0439` | **`0.0395`** (`9/228`) | `0.0000` in 3D hybrid |
| **`mTP` as SP FPR / `mTP` Recall (`n = 294`)** | `0.0306` / `0.2143` | `0.0170` / `0.4320` | **`0.0170` (`5/294`) / `0.4592`** | Cytosolic `@walker_a` FPR `0.0056` (`1/177`) |
| **Adversarial Missing N-Term-30 3D Guard (`n = 2,400`)** | — | — | **`ΔFPR = +0.0029`** | Resilient to N-terminally truncated PDBs |
| **Live Calibration (`ECE₁₀` / Brier, `n = 3,453`)** | `0.0175` / `0.0195` | `0.0096` / `0.0125` | **`0.0062` (`0.0056` Wave 1) / `0.0084`** | Measured live on blind `Sec/SPI` posteriors |

### 4.2 Transmembrane & $\beta$-Barrel Benchmark (`DeepTMHMM`, `n = 16,147`: `1,862` $\alpha$-TM, `221` $\beta$-OMP, `2,604` SP, `11,460` Globular)

| Metric | 1D-Only | `1D+MSA` | **`1D+MSA+3D` (Standalone)** | **`PVTOPO01` + 3D Slab Hybrid (`n = 16,147`)** |
| :--- | :---: | :---: | :---: | :---: |
| **$\alpha$-TM MCC / F1** | `0.8830` / `0.8929` | `0.9016` / `0.9119` | **`0.9182` / `0.9265`** | `0.8454` / `0.8531` (`0.8469` on 3D subset) |
| **$\alpha$-TM Segment Overlap F1** | **`0.8127`** | **`0.8746`** | **`0.9110`** | `0.8849` (`0.8957` on 3D subset) |
| **$\beta$-Barrel OMP MCC** | `0.6248` (`0.00%` FPR) | **`0.8546`** (`0.00%` FPR) | **`0.8704`** (**`0.00%` FPR**, `0/15,926`) | `0.8548` (`0.8612` 3D, strand F1 `0.8950` / `0.9042`) |
| **`TOPO_DOM` Orientation Acc (Strict / Loop-Cond)** | `0.7433` / `0.8279` | `0.7758` / `0.8652` | **`0.7889` / `0.8815`** | `0.7889` (`0.8004` / `0.8972` on 3D subset) |
| **Soluble Globular $\alpha$-TM FPR (↓)** | `0.0040` | `0.0064` | **`0.0041`** | **`0.0019`** |
| **SP vs. TM1 Confusion FPR (↓)** | `0.0081` | `0.0165` | **`0.0050`** | **`0.0000`** (`0/2,604`) |
| **Live Calibration (`ECE₁₀` / Brier, `n = 15,926`)** | `0.0170` / `0.0219` | `0.0223` / `0.0194` | **`0.0108` / `0.0122`** | Abstained on discrete 3D hybrid overrides |

*Key `v2 → v3` upgrade*: Enforcing semi-Markov `D_min = 10 aa` TM helix duration and strict Axis-5 homology quarantine delivered massive $\alpha$-TM boundary improvements across every modality (`1D-only` segment F1 `0.5788 → 0.8127`, `1D+MSA` `0.7319 → 0.8746`, `1D+MSA+3D` `0.8442 → 0.9110`), eliminated all `β`-OMP false positives (`0 / 15,926`), and drove `3D`-hybrid `SP vs. TM1` confusion to `0.0000` (`0 / 2,604`).

### 4.3 Pooled 5-Fold OOF Summary (`N = 10,411` Axis-5 Quarantined Proteins)
Pooled 5-fold Macro MCC: `1D-only = 0.8158`, `1D+3D = 0.8620`, `1D+MSA = 0.8713`, `1D+MSA+3D = 0.8706` (within-tolerance monotone, `0` illegal CRF transitions, `0` sub-`10 aa` TM fragments).

---

## 5. Usage

```bash
# Download official PVTOPO01 v3 weights (CC-BY-NC-4.0) and verify SHA-256
mkdir -p models
curl -fL -o models/pvtopo01_v3_a1_5fold.pvtopo \
  https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvtopo01_v3_a1_5fold.pvtopo
echo "8d0505eef94d75dbca5750166de18a4b6a0a3d4b7583b0ea979db7e69ef50965  models/pvtopo01_v3_a1_5fold.pvtopo" | sha256sum -c -

# Run a construct audit with both pvault-VEP (PVVEP08) and PVTOPO01 v3
pvault audit \
  --vault sprot2503.pvault \
  --p3d structures.p3d \
  --vep-model models/pvvep08_v82_poe_c2_fold1.pvvep \
  --topo-model models/pvtopo01_v3_a1_5fold.pvtopo \
  --parent P04637 \
  --mutations R175H
```

For full shard extraction, training, and binary export instructions, see [`scripts/topo_train/README.md`](../scripts/topo_train/README.md).
