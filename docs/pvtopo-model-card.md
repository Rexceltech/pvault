# `pvault-Topo` (`PVTOPO01`) Model Card

`PVTOPO01` (v3, 5-fold ensemble) is a compact (`8.46 MiB`), pure-CPU **Tri-Modal Transmembrane Topology & Signal Peptide Predictor** integrated natively into `pvault` (`pvault audit`).

From a single deterministic pass, it predicts per-residue calibrated posteriors, exact class confidences, and constrained **semi-Markov (minimum `10 aa` transmembrane helix duration)** 13-state linear-chain CRF Viterbi topology paths spanning:

- **Secretory & Targeting Peptides:** `Sec/SPI`, prokaryotic `Sec/SPII` (lipoprotein), `Tat`, mitochondrial (`mTP`), and chloroplast (`cTP`) transit peptides with cleavage-site localization.
- **Transmembrane Topologies:** $\alpha$-helical transmembrane spans (`AlphaTM` with minimum `10 aa` physical span duration and inside/outside cytoplasmic vs. luminal/extracellular orientation) and outer-membrane $\beta$-barrels (`BetaOMP`).
- **Soluble Globular Proteins:** Calibrated low-FPR discrimination against cytosolic/nuclear non-secretory chains, including hydrophobic Walker-A motifs and N-terminally truncated 3D structures.

All inference runs in memory-safe pure Rust over zero-copy `mmap`-backed 64-byte-aligned panels (`3.5 ms` 1-fold / `~17 ms` full 5-fold ensemble at `L = 400` on 1 AVX2 CPU core — no GPU or PyTorch runtime required, and WASM `simd128` compatible).

---

## 1. Official Pre-Trained Checkpoint

| Artifact | Size | Ensemble | Precision | SHA-256 | License |
| :--- | ---: | :---: | :---: | :--- | :--- |
| **`pvtopo01_v3_a1_5fold.pvtopo`** | `8,870,016 B` (`8.46 MiB`) | 5-fold | `f32` | `8d0505eef94d75dbca5750166de18a4b6a0a3d4b7583b0ea979db7e69ef50965` | [`CC-BY-NC-4.0`](../LICENSE-MODEL.md) |

- **Download (Hugging Face, ungated):** <https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvtopo01_v3_a1_5fold.pvtopo>

---

## 2. Architecture & Multimodal Inputs

- **Backbone:** 6-block dilated 1D ConvNeXt (`C = 128` channels, dilations `[1, 2, 4, 8, 16, 32]`, `59`-channel tri-modal input stem) feeding a **semi-Markov (`D_min = 10 aa`) 13-state linear-chain CRF** with per-regime Gibbs temperature calibration ($T^* = [1.184, 1.209, 1.140, 1.149]$).
- **Tri-Modal Inputs (`59` channels)** trained with modality dropout across all four regimes (`1D-only`, `1D+MSA`, `1D+3D`, `1D+MSA+3D`):
  - **1D Sequence, Position & Taxonomy (`30` channels):** `21`-ch amino-acid one-hot (`20` canonical + unknown), `4`-ch coarse taxonomy superkingdom one-hot, and `5`-ch length-invariant N/C-terminal positional encodings.
  - **MSA Profile (`23` channels):** `20` Ekeberg-weighted column amino-acid frequencies, gap occupancy, normalized Shannon entropy, and binary MSA-column validity mask.
  - **3D Geometry (`6` channels):** Local backbone secondary structure (`H/E/C`), normalized `HSE-up` solvent exposure, `pLDDT`, and binary 3D validity mask (trained with adversarial N-terminal 30-aa 3D masking and partial structure masking so truncated crystal structures do not trigger false-positive signal peptides).
- **Verified Numerical Parity:** Pure-Rust inference matches PyTorch golden references `8 / 8` on exact Viterbi paths (`max |Δ emissions| = 8.64e-7`, `max |Δ log_z| = 1.91e-6`, `max |Δ posteriors| = 3.04e-6`).
- **3D Hybrid Integration:** Inside `pvault audit`, neural predictions fuse cleanly with deterministic Wimley–White 3D membrane-slab geometry and confidence-gated (`>= 0.85`) orientation anchoring.

---

## 3. Training Corpus, Homology Quarantine & Licensing

- **Commercial-Clean Training Corpus:** `10,411` proteins (`6,155` `< 30%`-identity clusters) built exclusively from commercial-permissive sources (`CC-BY-4.0` non-rule Swiss-Prot plus deterministic 3D membrane-slab labeling over `CC0-1.0` PDB and `CC-BY-4.0` AlphaFold DB; no OPM or PDBTM data).
- **Strict Homology Quarantine:** Enforces zero exact accession, sequence-hash, UniRef30/Swiss-Prot cluster, and local Smith–Waterman homology overlap ($\ge 30\%$ identity over $\ge 40\text{ aa}$ with $\ge 50\%$ shorter-chain coverage, or $\ge 30\%$ over the N-terminal $70\text{ aa}$ with $\ge 15\text{ aa}$ aligned, at $E \le 10^{-3}$) against both external blind benchmarks (`UniProt` signal peptides and all `16,147` `DeepTMHMM` benchmark proteins).
- **AI-Assisted Development Disclosure:** Much of the architectural iteration, quarantine auditing, implementation, and evaluation work was driven by AI-assisted and agentic engineering workflows under human direction; all training and inference code is deterministic and open for inspection in this repository.
- **Licensing:**
  - `pvault` source code (`crates/`, `scripts/`): **`AGPL-3.0-or-later`** ([`LICENSE`](../LICENSE)).
  - Official pre-trained `PVTOPO01` weights (`*.pvtopo`): **`CC-BY-NC-4.0`** ([`LICENSE-MODEL.md`](../LICENSE-MODEL.md)). Commercial dual licensing is available via **[support@rexceltech.com](mailto:support@rexceltech.com)**.

---

## 4. Blind Benchmark Performance (`pvtopo01_v3_a1_5fold.pvtopo`)

### 4.1 Signal Peptide & Transit Peptide Benchmark (`UniProt`, `n = 3,465` + `294` Human `mTP`)

| Metric | 1D-Only *(Tax=Unknown)* | `1D+MSA` | **`1D+MSA+3D`** | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`Sec/SPI` MCC / F1** | `0.9281` / `0.9440` | `0.9655` / `0.9734` | **`0.9771` / `0.9823`** | Precision `0.9836`, Recall `0.9811` |
| **All Signal Peptide MCC (`SPI+SPII+Tat`)** | `0.9505` | `0.9692` | **`0.9798`** | — |
| **Cleavage Site Exact ($\pm 0$ aa) / $\pm 2$ aa** | `0.6537` / `0.8111` | `0.7204` / `0.8753` | **`0.7204` / `0.8804`** | `+15.12 pp` $\pm 2$ aa cleavage over 1D HMM |
| **SP vs. TM1 Confusion FPR (`n = 228`, ↓)** | `0.0746` | `0.0439` | **`0.0395`** (`9/228`) | `0.0000` in 3D hybrid |
| **`mTP` as SP FPR / `mTP` Recall (`n = 294`)** | `0.0306` / `0.2143` | `0.0170` / `0.4320` | **`0.0170`** (`5/294`) / `0.4592` | Cytosolic Walker-A FPR `0.0056` (`1/177`) |
| **Missing N-Term-30 3D Guard (`n = 2,400`)** | — | — | **`ΔFPR = +0.0029`** | Resilient to N-terminally truncated PDBs |
| **Calibration (`ECE₁₀` / Brier, `n = 3,453`)** | `0.0175` / `0.0195` | `0.0096` / `0.0125` | **`0.0062` / `0.0084`** | Measured live on blind `Sec/SPI` posteriors |

### 4.2 Transmembrane & $\beta$-Barrel Benchmark (`DeepTMHMM`, `n = 16,147`: `1,862` $\alpha$-TM, `221` $\beta$-OMP, `2,604` SP, `11,460` Globular)

| Metric | 1D-Only | `1D+MSA` | **`1D+MSA+3D` (Standalone)** | **Neural + 3D Slab Hybrid (`n = 16,147`)** |
| :--- | :---: | :---: | :---: | :---: |
| **$\alpha$-TM MCC / F1** | `0.8830` / `0.8929` | `0.9016` / `0.9119` | **`0.9182` / `0.9265`** | `0.8454` / `0.8531` (`0.8469` on 3D subset) |
| **$\alpha$-TM Segment Overlap F1** | **`0.8127`** | **`0.8746`** | **`0.9110`** | `0.8849` (`0.8957` on 3D subset) |
| **$\beta$-Barrel OMP MCC** | `0.6248` (`0.00%` FPR) | **`0.8546`** (`0.00%` FPR) | **`0.8704`** (**`0.00%` FPR**, `0/15,926`) | `0.8548` (`0.8612` 3D, strand F1 `0.8950` / `0.9042`) |
| **Topology Orientation Acc (Strict / Loop-Cond)** | `0.7433` / `0.8279` | `0.7758` / `0.8652` | **`0.7889` / `0.8815`** | `0.7889` (`0.8004` / `0.8972` on 3D subset) |
| **Soluble Globular $\alpha$-TM FPR (↓)** | `0.0040` | `0.0064` | **`0.0041`** | **`0.0019`** |
| **SP vs. TM1 Confusion FPR (↓)** | `0.0081` | `0.0165` | **`0.0050`** | **`0.0000`** (`0/2,604`) |
| **Calibration (`ECE₁₀` / Brier, `n = 15,926`)** | `0.0170` / `0.0219` | `0.0223` / `0.0194` | **`0.0108` / `0.0122`** | Abstained on discrete 3D hybrid overrides |

*Key v2 → v3 upgrade:* Enforcing semi-Markov `D_min = 10 aa` TM helix duration and strict Smith–Waterman homology quarantine delivered major $\alpha$-TM boundary improvements across every modality (`1D-only` segment F1 `0.5788 → 0.8127`, `1D+MSA` `0.7319 → 0.8746`, `1D+MSA+3D` `0.8442 → 0.9110`), eliminated all $\beta$-OMP false positives (`0 / 15,926`), and drove 3D-hybrid SP vs. TM1 confusion to `0.0000` (`0 / 2,604`).

### 4.3 Pooled 5-Fold Cross-Validation Summary (`N = 10,411` Homology-Quarantined Proteins)
Pooled 5-fold Macro MCC: `1D-only = 0.8158`, `1D+3D = 0.8620`, `1D+MSA = 0.8713`, `1D+MSA+3D = 0.8706` (`0` illegal CRF transitions, `0` sub-`10 aa` TM fragments).

---

## 5. Usage

```bash
# Download official PVTOPO01 v3 weights (CC-BY-NC-4.0) and verify SHA-256
mkdir -p models
curl -fL -o models/pvtopo01_v3_a1_5fold.pvtopo \
  https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvtopo01_v3_a1_5fold.pvtopo
echo "8d0505eef94d75dbca5750166de18a4b6a0a3d4b7583b0ea979db7e69ef50965  models/pvtopo01_v3_a1_5fold.pvtopo" | sha256sum -c -

# Run a construct audit with both pvault-VEP and PVTOPO01 v3
pvault audit \
  --vault sprot2503.pvault \
  --p3d structures.p3d \
  --vep-model models/pvvep08_v82_poe_c2_fold1.pvvep \
  --topo-model models/pvtopo01_v3_a1_5fold.pvtopo \
  --parent P04637 \
  --mutations R175H
```

For full shard extraction, training, and binary export instructions, see [`scripts/topo_train/README.md`](../scripts/topo_train/README.md).
