# `pvault-Topo` (`PVTOPO04`) Model Card

`PVTOPO04` (`A1V2`, 5-fold ensemble) is a compact (`~9.4 MiB`), pure-CPU **Tri-Modal Transmembrane Topology & Signal Peptide Predictor** integrated natively into `pvault` (`pvault audit`), trained exclusively on commercial-permissive experimental corpora and released under **`CC-BY-NC-4.0`** with commercial dual licensing available.

From a single deterministic pass, it predicts per-residue calibrated posteriors, exact graph-disjoint 8-class posteriors, and constrained **semi-Markov (minimum `15 aa` transmembrane helix duration)** 23-state Latent Region Sub-State CRF Viterbi topology paths collapsed to 13 canonical biological states spanning:

- **Secretory & Targeting Peptides:** `Sec/SPI` (decomposed internally into n-region, hydrophobic h-region, and polar c-region sub-states with explicit cleavage-site localization), prokaryotic `Sec/SPII` (lipoprotein), `Tat`, mitochondrial (`mTP`), and chloroplast (`cTP`) transit peptides.
- **Transmembrane Topologies:** $\alpha$-helical transmembrane spans (`AlphaTM` with minimum `15 aa` physical span duration and inside/outside cytoplasmic vs. luminal/extracellular orientation) and outer-membrane $\beta$-barrels (`BetaOMP`).
- **Soluble Globular Proteins:** Calibrated low-FPR discrimination against cytosolic/nuclear non-secretory chains, including hydrophobic Walker-A motifs, non-plant cytosolic chains (eliminating spurious `cTP` calls), and N-terminally truncated 3D structures.

All inference runs in `#![forbid(unsafe_code)]` pure Rust over zero-copy `mmap`-backed 64-byte-aligned panels — no GPU or PyTorch runtime required, and WASM `simd128` compatible.

---

## 1. Official Pre-Trained Checkpoint

| Artifact | Size | Ensemble | Precision | SHA-256 | License |
| :--- | ---: | :---: | :---: | :--- | :--- |
| **`pvtopo04_5fold.pvtopo`** | `9,871,936 B` (`9.41 MiB`) | 5-fold | `f32` | `ebf3388ca248c4ab2d75350327c0710302543dd843a25e6b6aecf56d4c7ad72c` | [`CC-BY-NC-4.0`](../LICENSE-MODEL.md) |

- **Download (Hugging Face, ungated):** <https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvtopo04_5fold.pvtopo>

---

## 2. Architecture & Multimodal Inputs (`A1V2`, `PVTOPO04`)

- **Backbone:** Parallel multi-scale stem (`k=3` + `k=9` depth-packed Conv1d, `C = 128` channels, LayerNorm + exact `erf` GELU) feeding a 6-block dilated 1D ConvNeXt (`dilations = [1, 2, 4, 8, 16, 32]`, `kernel_size = 7`, `expand_ratio = 2`) with **Global Mean+Max FiLM Context Gates** (`MaskedGlobalContextGate`, bottleneck `16`) on blocks `{1, 3, 5}` (`global_ctx_block_mask = 0x2A`).
- **23-State Latent Region Sub-State Semi-Markov CRF:** Enforces biological region grammars (`Sec/SPI` n→h→c, `Sec/SPII` n→h→c, `Tat` n→h→c, `mTP` n→h, `cTP` n→h, `BetaOMP` strand transitions) and exact semi-Markov minimum duration (`D_min = 15 aa`) on `AlphaTmInToOut` / `AlphaTmOutToIn`, with per-regime Gibbs temperature calibration ($T^* = [1.1382,\ 1.1568,\ 1.1289,\ 1.1418]$). Across `K=5` folds, per-member marginals are collapsed onto the 13 canonical biological states and averaged in gauge-invariant probability space (alongside Bayesian model-averaged 8-class partition posteriors), then decoded via canonical 13-state semi-Markov Posterior-Viterbi to eliminate destructive interference across non-identifiable latent sub-state boundaries.
- **Tri-Modal + Biophysical Inputs (`79` channels)** trained with modality dropout across all four regimes (`1D-only`, `1D+MSA`, `1D+3D`, `1D+MSA+3D`):
  - **1D Sequence (`21` ch):** `20` canonical amino acids + unknown token.
  - **MSA Profile (`23` ch):** `20` Ekeberg-weighted column amino-acid frequencies, gap occupancy, normalized Shannon entropy, and continuous alignment depth $\operatorname{clamp}(\log_2(1 + N_{\text{eff}}) / 6.0, 0, 1)$.
  - **3D Geometry (`6` ch):** Local backbone secondary structure (`H/E/C`), normalized `HSE-up` solvent exposure, `pLDDT`, and binary 3D validity mask (trained with adversarial N-terminal 30-aa 3D masking and partial structure masking so truncated crystal structures do not trigger false-positive signal peptides).
  - **Lineage Taxonomy (`6` ch):** 6-bucket `LineageTax6` one-hot (`Unknown`, `Euk_NonPlastid`, `Euk_Plastid`, `Bac_GramNeg`, `Bac_GramPos`, `Arc`) resolved deterministically from `tax.pvtax` (giving plastid-awareness to prevent non-plant `cTP` false positives and Gram-negative vs. Gram-positive envelope context).
  - **Positional Encodings (`5` ch):** Length-invariant N-terminal, C-terminal, and fractional coordinate features.
  - **1D Biophysics (`18` ch):** Deterministic $O(L)$ Kyte–Doolittle hydrophobicity windows, Wimley–White/Hessa biological membrane insertion energies, von Heijne `(-3, -1)` SPase-I motif scores, amphipathic $\alpha$/$\beta$ hydrophobic moments, positive-inside charge asymmetry, proline/glycine helix-breaker densities, and signal-peptide n/h/c compositional profiles.
- **Verified Numerical Parity:** Pure-Rust inference matches PyTorch/NumPy golden references across all 4 regimes (`8 / 8` exact 13-state and 23-state Viterbi paths, `max |Δ| < 1e-4` across emissions, `log_z`, 13-state marginals, and 8-class posteriors).
- **3D Hybrid Integration:** Inside `pvault audit`, neural predictions fuse cleanly with deterministic Wimley–White 3D membrane-slab geometry and confidence-gated (`>= 0.85`) orientation anchoring.

---

## 3. Commercial-Clean Training Corpus, Homology Quarantine & Licensing

- **100% Commercial-Permissive Experimental Training Corpus:** Constructed exclusively from commercial-permissive experimental sources (`CC-BY-4.0` curated Swiss-Prot `ECO:0000269`, `CC-BY-4.0` MemProtMD, `CC0-1.0` PDB, and `CC-BY-4.0` AlphaFold DB non-slab local geometry features). Contains **zero** OPM, **zero** PDBTM, **zero** TopDB, **zero** DeepTMHMM2 training labels, and **zero** synthetic AlphaFold DB membrane-slab pseudo-labels.
- **Option A Strict Homology Quarantine (`blind20` + 7 Pinned Canaries):**
  - Enforces deterministic 20% blind holdout (`blind20`) plus 7 pinned biological canaries (`Q9P2K2`, `Q8IWF2`, `Q8NG41`, `WP_280968789.1`, `P04179`, `P07203`, `P0A910`) excluded from training via exact accession, sequence-hash, UniRef30/Swiss-Prot cluster, and local Smith–Waterman homology quarantine ($\ge 30\%$ identity over $\ge 40\text{ aa}$ with $\ge 50\%$ shorter-chain coverage, or $\ge 30\%$ over the N-terminal $70\text{ aa}$ with $\ge 15\text{ aa}$ aligned, at $E \le 10^{-3}$).
- **AI-Assisted Development Disclosure:** Much of the architectural iteration, quarantine auditing, implementation, and evaluation work was driven by AI-assisted and agentic engineering workflows under human direction; all training and inference code is deterministic and open for inspection in this repository.
- **Licensing:**
  - `pvault` source code (`crates/`, `scripts/`): **`AGPL-3.0-or-later`** ([`LICENSE`](../LICENSE)).
  - Official pre-trained **`PVTOPO04`** weights (`pvtopo04_*.pvtopo`): **`CC-BY-NC-4.0`** (non-commercial academic research and public benchmarking; commercial dual licensing available from RexCelTech via `support@rexceltech.com` — see [`LICENSE-MODEL.md`](../LICENSE-MODEL.md)).

---

## 4. Strict `blind20` External Benchmark Performance (`pvtopo04_5fold.pvtopo`)

Evaluated strictly on the `<30%`-ID quarantined deterministic 20% external holdout (`blind20`: `n = 695` deduplicated `UniProtKB/Swiss-Prot ECO:0000269` signal/TM/soluble chains + `708` `mTP`/`cTP` chains, and `n = 3,233` `DeepTMHMM` chains including `46` $\beta$-barrel OMPs).

### 4.1 Signal Peptide & Transit Peptide Benchmark (`UniProt` `blind20` Quarantined Holdout)

| Metric | 1D-Only *(Tax=Unknown)* | `1D+MSA` | **`1D+MSA+3D`** | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`Sec/SPI` MCC / F1** | `0.9836` / `0.9873` | `0.9713` / `0.9778` | **`0.9754` / `0.9809`** | `pvtopo04_blind20_5fold_*` (`n=695`, `0/42` Walker-A FP) |
| **Cleavage Site Exact ($\pm 0$ aa) / $\pm 2$ aa** | `69.8%` / `86.2%` | **`76.1%` / `86.2%`** | `73.6%` / `84.9%` | `±1 aa`: `73.6%` / `79.9%` / `79.9%` |
| **WT SPase-I `(-3,-1)` False-Block Rate (↓)** | `6.41%` | `9.80%` | `11.84%` | `7.51%` on full `n=3,465` cohort |
| **`mTP` MCC / F1 (`ECO:0000269`, clean neg)** | `0.8345` / `0.8440` | **`0.8641` / `0.8704`** | `0.8463` / `0.8571` | `mTP` recall `78.0%` / `79.7%` / `81.4%` (`n=708`) |
| **Non-Plant `cTP` FPR (↓)** | `0.93%` (`7/754`) | **`0.00%` (`0/754`)** | **`0.00%` (`0/754`)** | `0/3,759` (`0.00%`) across full corpus |
| **Calibration (`ECE₁₀` / Brier)** | `0.0172` / `0.0090` | `0.0101` / `0.0081` | **`0.0110` / `0.0075`** | Adversarial N-term-30 3D guard `ΔFPR = 0.0000` |

### 4.2 Transmembrane & $\beta$-Barrel Benchmark (`DeepTMHMM` `blind20` Quarantined Holdout)

| Metric | 1D-Only | `1D+MSA` | **`1D+MSA+3D` (Standalone)** | **Neural + 3D Slab Hybrid** |
| :--- | :---: | :---: | :---: | :---: |
| **$\alpha$-TM MCC / F1** | `0.9019` / `0.9134` | `0.9071` / `0.9180` | `0.9028` / `0.9141` | **`0.9138` / `0.9239`** (`0.9188` 3D-matched) |
| **$\alpha$-TM Segment Overlap F1** | `0.9133` | `0.9275` | `0.9254` | **`0.9399`** (`0.9517` 3D-matched) |
| **$\beta$-Barrel OMP MCC / FPR** | `0.8719` / `0.06%` | `0.8956` / `0.00%` | **`0.9078` / `0.00%`** | `0.8844` / `0.06%` (`82.6%` recall) |
| **Topology Orientation Acc (Strict / Loop-Cond)** | `82.1%` / `88.7%` | `82.7%` / `89.3%` | `84.7%` / `91.5%` | **`85.9%` / `92.8%`** (3D-matched) |
| **Soluble Globular $\alpha$-TM FPR (↓)** | `1.24%` | `1.28%` | `1.56%` | `1.31%` (`0.58%` SP-vs-TM1 FPR) |

---

## 5. Usage

```bash
# Download official PVTOPO04 weights (CC-BY-NC-4.0) and verify SHA-256
mkdir -p models
curl -fL -o models/pvtopo04_5fold.pvtopo \
  https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvtopo04_5fold.pvtopo
echo "ebf3388ca248c4ab2d75350327c0710302543dd843a25e6b6aecf56d4c7ad72c  models/pvtopo04_5fold.pvtopo" | sha256sum -c -

# Run a construct audit with both pvault-VEP and PVTOPO04
pvault audit \
  --vault sprot2503.pvault \
  --p3d structures.p3d \
  --vep-model models/pvvep08_v82_poe_c2_fold1.pvvep \
  --topo-model models/pvtopo04_5fold.pvtopo \
  --parent P04637 \
  --mutations R175H
```

For full shard extraction, training, and binary export instructions, see [`scripts/topo_train/README.md`](../scripts/topo_train/README.md).
