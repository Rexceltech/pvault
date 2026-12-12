# `PVTOPO` Model Card & Release History (`PVTOPO01` v2 Active)

`PVTOPO01` (`v2`, 5-fold `A1`) is a compact (`8.46 MiB`), pure-CPU **Tri-Modal Transmembrane Topology & Signal Peptide Predictor** integrated natively into `pvault` (`pvault audit`).

From a single deterministic forward pass, `PVTOPO01` v2 predicts per-residue calibrated posteriors and exact 13-state linear-chain CRF Viterbi topology paths spanning:

- **Secretory & Targeting Peptides**: `Sec/SPI`, prokaryotic `Sec/SPII` (lipoprotein), `Tat`, mitochondrial (`mTP`), and chloroplast (`cTP`) transit peptides with exact cleavage-site localization
- **Transmembrane Topologies**: $\alpha$-helical transmembrane spans (`AlphaTM` with inside/outside cytoplasmic vs. luminal/extracellular `TOPO_DOM` orientation) and outer-membrane $\beta$-barrels (`BetaOMP`)
- **Soluble Globular Proteins**: Calibrated low-FPR discrimination against cytosolic/nuclear non-secretory chains (including hydrophobic Walker-A motifs and N-terminally truncated 3D structures)

All inference executes in pure safe Rust (`#![forbid(unsafe_code)]`) over zero-copy `mmap`-backed 64-byte-aligned BLIS panels (`3.5 ms` 1-fold / `~17 ms` full 5-fold ensemble at `L = 400` on 1 AVX2 CPU core — zero GPU, zero PyTorch, and WASM `simd128` compatible).

---

## 1. Official Pre-Trained Checkpoint & Checksums

| Artifact | Size | Members (`K`) | Precision | SHA-256 | License |
| :--- | ---: | :---: | :---: | :--- | :--- |
| **`pvtopo01_v2_a1_5fold.pvtopo`** | `8,870,016 B` (`8.46 MiB`) | `5` (5-fold ensemble) | Pure `f32` | `329de161752da7378bb638b36dfb5e0046ea80b3c2e6e2527b3ef2d736393dd8` | [`CC-BY-NC-4.0`](../LICENSE-MODEL.md) |

- **Primary Download (Hugging Face)**: <https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvtopo01_v2_a1_5fold.pvtopo>
- **Mirror (GitHub Releases)**: <https://github.com/Rexceltech/pvault/releases>

---

## 2. Architecture & Multimodal Contract

- **Backbone (`A1`)**: 6-block dilated 1D ConvNeXt (`C = 128` channels, exponential dilations, `59`-channel tri-modal input stem) feeding a constrained **13-state linear-chain CRF** with per-regime Gibbs temperature calibration ($T_r^*$).
- **Tri-Modal Input (`59` channels)** with strict modality-dropout training (`1D-only`, `1D+MSA`, `1D+3D`, `1D+MSA+3D`):
  - **1D Sequence**: 20-AA one-hot, biophysical propensities, N/C-terminal positional encodings, and optional taxonomy superkingdom cues.
  - **MSA Profile**: Ekeberg-weighted column amino-acid frequencies, Shannon entropy, gap occupancy, and effective depth ($N_{\text{eff}}$).
  - **3D Geometry**: Local backbone secondary structure (`DSSP`), relative solvent exposure (`HSE`), and structural confidence masks (with adversarial N-terminal 30-aa 3D masking during training so truncated crystal structures never trigger false-positive signal peptides).
- **Exact Parity**: Zero-PyTorch pure-Rust inference matches PyTorch golden references `8 / 8` on exact Viterbi paths and topology classes (`max |Δ emissions| = 1.19e-6`, `max |Δ log_z| = 1.53e-5`, `max |Δ posteriors| = 1.67e-6`).
- **3D Hybrid Integration**: Inside `pvault audit`, `PVTOPO01` v2 combines seamlessly with deterministic 3D membrane-slab geometry when full 3D coordinates are present.

---

## 3. Training Corpus, Quarantine & Licensing

- **Commercial-Clean Corpus (`PVTSHD02`)**: `28,223` proteins (`11,251,271` residues, `11,447` `< 30%`-ID clusters) built exclusively from commercial-permissive sources (`CC-BY-4.0` non-rule Swiss-Prot + deterministic 3D membrane-slab labeling over `CC0-1.0` `PDB100` & `CC-BY-4.0` `AFDB`; zero `OPM` or `PDBTM` data).
- **Strict Dual-Oracle Quarantine**: Verified `0 / 0 / 0 / 0` exact-accession, `SeqHash64`, `UniRef30`, and `Swiss-Prot` cluster overlap against both external blind evaluation sets (`uniprot_signal_peptide` and all `16,147` `DeepTMHMM` benchmark proteins).
- **Licensing**:
  - `pvault` source code (`crates/`, `scripts/`): **`AGPL-3.0-or-later`** ([`LICENSE`](../LICENSE)).
  - Official pre-trained `PVTOPO01` weights (`*.pvtopo`): **`CC-BY-NC-4.0`** ([`LICENSE-MODEL.md`](../LICENSE-MODEL.md)). Commercial dual licensing is available via **[support@rexceltech.com](mailto:support@rexceltech.com)**.

---

## 4. Blind External Scientific Oracle Performance (`pvtopo01_v2_a1_5fold.pvtopo`)

### 4.1 Signal Peptide & Transit Peptide Benchmark (`uniprot_signal_peptide`, `n = 3,465` + `294` Human `mTP`)

| Metric | 1D-Only *(Tax=Unknown)* | `1D+MSA` | **`1D+MSA+3D`** | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`Sec/SPI` MCC / F1** | `0.9439` / `0.9558` | `0.9762` / `0.9815` | **`0.9811` / `0.9854`** | Precision `0.9923`, Recall `0.9786` |
| **All SP MCC (`SPI+SPII+Tat`)** | `0.9642` | `0.9789` | **`0.9830`** | — |
| **Cleavage Site Exact (±0 aa) / ±2 aa** | `0.6751` / `0.8224` | `0.7443` / `0.8791` | **`0.7594` / `0.8841`** | `+11.46 pp` exact cleavage over legacy 1D HMM |
| **SP vs. TM1 Confusion FPR (`n = 228`, ↓)** | `0.0351` | `0.0132` | **`0.0132`** (`3/228`) | `0.0008` in 3D hybrid |
| **`mTP` as SP FPR / `mTP` Recall (`n = 294`)** | `0.0238` / `0.3537` | `0.0136` / `0.6020` | **`0.0102` (`3/294`) / `0.6327`** | Clean separation of mitochondrial transit peptides |
| **Adversarial Missing N-Term-30 3D Guard (`n = 2,400`)** | — | — | **`ΔFPR = -0.0004`** | Zero false-positive drift on N-terminally truncated PDBs |

### 4.2 Transmembrane & $\beta$-Barrel Benchmark (`DeepTMHMM`, `n = 16,147`: `1,862` $\alpha$-TM, `221` $\beta$-OMP, `2,604` SP, `11,460` Globular)

| Metric | 1D-Only | `1D+MSA` | **`1D+MSA+3D` (Standalone)** | **`PVTOPO01` + 3D Slab Hybrid (`n = 16,147`)** |
| :--- | :---: | :---: | :---: | :---: |
| **$\alpha$-TM MCC / F1** | `0.8508` / `0.8588` | `0.9116` / `0.9193` | **`0.9225` / `0.9296`** | `0.8996` / `0.9075` (`0.9110` on 3D subset) |
| **$\alpha$-TM Segment Overlap F1** | `0.5788` | `0.7319` | `0.8442` | **`0.8987`** (`0.9203` on 3D subset) |
| **$\beta$-Barrel OMP MCC** | `0.6320` (`0.00%` FPR) | **`0.8808`** (`0.00%` FPR) | **`0.8860`** (`0.01%` FPR, `2/15,926`) | **`0.8745`** (`81.45%` recall, `0.9415` strand F1) |
| **Soluble Globular $\alpha$-TM FPR (↓)** | `0.0021` | `0.0023` | **`0.0022`** | **`0.0019`** |
| **SP vs. TM1 Confusion FPR (↓)** | `0.0058` | `0.0061` | `0.0054` | **`0.0008`** |

### 4.3 Pooled 5-Fold OOF Monotonicity (`N = 28,223` Proteins)
Strict 4-regime Macro MCC monotonicity: `1D-only (0.7563) < 1D+MSA (0.8168) < 1D+3D (0.8302) < 1D+MSA+3D (0.8529)` with `0` illegal CRF transitions and `0` chimeric $\alpha$/$\beta$ paths across `112,892` decodes.

---

## 5. Usage

```bash
# Download official PVTOPO01 v2 weights (CC-BY-NC-4.0) and verify SHA-256
mkdir -p models
curl -fL -o models/pvtopo01_v2_a1_5fold.pvtopo \
  https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvtopo01_v2_a1_5fold.pvtopo
echo "329de161752da7378bb638b36dfb5e0046ea80b3c2e6e2527b3ef2d736393dd8  models/pvtopo01_v2_a1_5fold.pvtopo" | sha256sum -c -

# Run a construct audit using both PVVEP06 and PVTOPO01 v2
pvault audit \
  --vault sprot2503.pvault \
  --p3d structures.p3d \
  --vep-model models/pvvep06_v60_fold1.pvvep \
  --topo-model models/pvtopo01_v2_a1_5fold.pvtopo \
  --parent P04637 \
  --mutations R175H
```
