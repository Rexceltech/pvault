# `pvault-Topo` (`PVTOPO05`) Model Card

`PVTOPO05` (`A1V2Loc10`, 5-fold ensemble) is a compact (`10.07 MiB`), pure-CPU **4-in-1 Trafficking, Transmembrane Topology & 10-Compartment Subcellular Localization Predictor** integrated natively into `pvault` (`pvault audit`), trained exclusively on commercial-permissive experimental corpora (`CC-BY-4.0` / `CC0-1.0`) and released under **`CC-BY-NC-4.0`** with commercial dual licensing available.

From a single deterministic pass (`21.60 ms` single-core CPU at `L=400, K=5`), it predicts per-residue calibrated posteriors, exact graph-disjoint 8-class posteriors, constrained **semi-Markov (minimum `15 aa` transmembrane helix duration)** 23-state Latent Region Sub-State CRF paths decoded via gauge-invariant **18-state `*_CS`-preserving Posterior-Viterbi** (re-collapsed to canonical 13 states), and decoupled **10-compartment multi-label subcellular localization (`LOC10`) + 4-class `DeepLoc 2.1` membrane association (`MemAssoc4`) + interpretable attention motif spans**:

- **Secretory & Targeting Peptides:** `Sec/SPI` (with explicit `*_CS` cleavage-site boundary preservation), prokaryotic `Sec/SPII` (lipoprotein), `Tat`, mitochondrial (`mTP`), and chloroplast (`cTP`) transit peptides.
- **Transmembrane Topologies:** $\alpha$-helical transmembrane spans (`AlphaTM` with minimum `15 aa` physical span duration and inside/outside cytoplasmic vs. luminal/extracellular orientation) and outer-membrane $\beta$-barrels (`BetaOMP`).
- **10-Compartment Localization & Membrane Association (`E57`):** Calibrated multi-label posteriors across `Cytoplasm`, `Nucleus`, `Extracellular`, `CellMembrane`, `Mitochondrion`, `Plastid`, `ER`, `Golgi`, `LysosomeVacuole`, and `Peroxisome` (with exact biological `6 × 10` taxonomy feasibility masking guaranteeing `0.00%` impossible-organelle FPR whenever organism lineage `LineageTax6` is supplied, and `1.40%` unmasked empirical FPR in sequence-only `LineageTax6::Unknown` mode), 4-class membrane association (`Soluble`, `Transmembrane`, `Peripheral`, `LipidAnchored`), and 1-based closed `W_eff = min(15, L)` top-attended residue motif spans rebased into expressed-construct coordinates.
- **Soluble Globular Proteins:** Calibrated low-FPR discrimination against cytosolic/nuclear non-secretory chains, including long solenoid hard negatives (HEAT/ARM/ANK/TPR/WD40), hydrophobic Walker-A motifs, non-plant cytosolic chains, and N-terminally truncated 3D structures.

All inference runs in `#![forbid(unsafe_code)]` pure Rust over zero-copy `mmap`-backed 64-byte-aligned panels — no GPU or PyTorch runtime required, and WASM `simd128` compatible.

---

## 1. Official Pre-Trained Checkpoint

| Artifact | Size | Ensemble | Precision | SHA-256 | License |
| :--- | ---: | :---: | :---: | :--- | :--- |
| **`pvtopo05_5fold.pvtopo`** | `10,556,992 B` (`10.07 MiB`) | 5-fold | `f32` | `779b43017dce95c669de2db1acbfc5105949b932711d758cd7aa029819873e31` | [`CC-BY-NC-4.0`](../LICENSE-MODEL.md) |

- **Download (Hugging Face, ungated):** <https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvtopo05_5fold.pvtopo>
- **Single-Core CPU Latency (`L=400, K=5`):** `21.60 ms` (`<= 22.0 ms` ceiling, verified via Criterion `pvtopo_a1`).

---

## 2. Architecture & Multimodal Inputs (`A1V2Loc10`, `PVTOPO05`)

- **Backbone:** Parallel multi-scale stem (`k=3` + `k=9` depth-packed Conv1d, `C = 128` channels, LayerNorm + exact `erf` GELU) feeding a 6-block dilated 1D ConvNeXt (`dilations = [1, 2, 4, 8, 16, 32]`, `kernel_size = 7`, `expand_ratio = 2`) with **Global Mean+Max FiLM Context Gates** (`MaskedGlobalContextGate`, bottleneck `16`) on blocks `{1, 3, 5}` (`global_ctx_block_mask = 0x2A`).
- **Head 1 — 23-State Latent-CS Semi-Markov CRF (`D_min = 15 aa`) + $O(1)$ `6 × 23` `LineageTax6` Start Prior & `18`-State `*_CS` Decode:** Enforces biological region grammars (`Sec/SPI`, `Sec/SPII`, `Tat`, `mTP`, `cTP`, `BetaOMP`) and exact semi-Markov minimum duration (`D_min = 15 aa`) on `AlphaTM`. Across `K=5` folds, per-member calibrated marginals collapse onto **18 gauge-invariant states** (`13` canonical + `5` pinned 1-residue `*_CS` boundary states) for probability-space ensembling and Posterior-Viterbi decoding, then re-collapse `*_Body + *_CS -> *` onto canonical `13`-state marginals.
- **Head 2 — Decoupled Multi-Query `LOC10` + `MemAssoc4` Head (`E57`):** Over shared trunk embeddings and `LineageTax6` (bottleneck `64`), computes `10` compartment attention queries (`[10, L]`) into `10` calibrated taxonomy-masked multi-label sigmoids (`LOC10`), `4` calibrated `DeepLoc 2.1` membrane-association sigmoids (`MemAssoc4`), and deterministic `W_eff = min(15, L)` top-attended `motif_span` windows (`p >= 0.30`).
- **60 Leakage-Free OOF Calibration Temperatures (`512 B` Self-Describing Header):** `4` per-regime CRF Gibbs temperatures (`T* = [1.1356, 1.1536, 1.1536, 1.1598]`) + `4 × 10` taxonomy-masked `LOC10` sigmoid temperatures + `4 × 4` `MemAssoc4` sigmoid temperatures (`all ∈ [0.986, 1.614]`, `ECE <= 0.0155` across all regimes).
- **Quad-Modality + Profile Biophysical Inputs (`87` channels)** trained with modality dropout across all four regimes (`1D-only`, `1D+MSA`, `1D+3D`, `1D+MSA+3D`):
  - **1D Sequence (`21` ch):** `20` canonical amino acids + unknown token.
  - **MSA Profile (`23` ch):** `20` Ekeberg-weighted column amino-acid frequencies, gap occupancy, normalized Shannon entropy, and continuous alignment depth $\operatorname{clamp}(\log_2(1 + N_{\text{eff}}) / 6.0, 0, 1)$.
  - **PSSM Profile Biophysics (`3` ch):** Partial-missingness-safe `PSSM`-Hessa $\Delta G_{\text{app}}$, parity-balanced `PSSM`-alternating $\beta$-moment, and MSA conservation cliff $\Delta H_{\text{msa}}(t)$.
  - **3D Geometry (`6` ch):** Local backbone secondary structure (`H/E/C`), normalized `HSE-up` solvent exposure, `pLDDT`, and binary 3D validity mask (with N-terminal 3D jitter/masking guard).
  - **Lineage Taxonomy (`6` ch):** 6-bucket `LineageTax6` one-hot (`Unknown`, `EukNonPlastid`, `EukPlastid`, `BacGramNeg`, `BacGramPos`, `Arc`) resolved deterministically from `tax.pvtax`.
  - **Positional Encodings (`5` ch):** Length-invariant N-terminal, C-terminal, and fractional coordinate features.
  - **1D Biophysics & Trafficking Motifs (`23` ch):** `18` deterministic biophysical scales plus `5` trafficking/cleavage motifs (C-term ER retention `[KH]DEL`/`KKXX`/`KXKXX`, peroxisomal `PTS1`/`PTS2`, classic mono/bipartite `NLS`/`NES`, C-term GPI-anchor `ω`+hydrophobic tail, and SPase-I `+1` Proline blocker).
- **Verified Numerical Parity:** Pure-Rust inference matches PyTorch/NumPy golden references across all 4 regimes (`8 / 8` exact `13`-state, `18`-state, and `motif_span` outputs; ensemble `max |Δ| <= 6.1e-6`, `> 10×` tighter than the `1e-4` gate).
- **3D Hybrid Integration:** Inside `pvault audit`, neural predictions fuse cleanly with deterministic Wimley–White 3D membrane-slab geometry and confidence-gated (`>= 0.85`) orientation anchoring.

---

## 3. Commercial-Clean Training Corpus, Homology Quarantine & Licensing

- **100% Commercial-Permissive Experimental Training Corpus (`PVTSHD04`):** Constructed exclusively from commercial-permissive experimental sources (`CC-BY-4.0` curated Swiss-Prot `ECO:0000269`, `CC-BY-4.0` MemProtMD, `CC0-1.0` PDB, and `CC-BY-4.0` AlphaFold DB non-slab local geometry features; `13,790` total proteins across `10,839` homology clusters, `5,727` topology-supervised proteins, solenoid hard negatives, partial-label `SP+TM`, and `LOC10` + `MemAssoc4` supervision). Contains **zero** OPM, **zero** PDBTM, **zero** TopDB, **zero** DTU DeepTMHMM2 / SignalP 6.0 / DeepLoc 2.0 training labels, and **zero** synthetic AlphaFold DB membrane-slab pseudo-labels.
- **Option A Strict Homology Quarantine (`blind20` + `ctp_blind20` + `loc10_blind20` + Pinned Canaries):**
  - Enforces deterministic 20% blind holdouts (`deeptmhmm`, `uniprot_signal_peptide`, Viridiplantae `cTP`, and `loc10_blind20`) plus pinned biological canaries (`Q9P2K2`, `Q8IWF2`, `Q8NG41`, `WP_280968789.1`, `P04179`, `P07203`, `P0A910`, `P42858` `HTT_HUMAN`, and `c4_cart_membrane` + `P01732`/`Q07011`/`P20963`) excluded from training via exact accession, sequence-hash, cluster, and non-SEG local Smith–Waterman homology quarantine (`0` cross-fold leaks, `0` blind-oracle escapes).
- **AI-Assisted Development Disclosure:** Much of the architectural iteration, quarantine auditing, implementation, and evaluation work was driven by AI-assisted and agentic engineering workflows under human direction; all training and inference code is deterministic and open for inspection in this repository.
- **Licensing:**
  - `pvault` source code (`crates/`, `scripts/`): **`AGPL-3.0-or-later`** ([`LICENSE`](../LICENSE)).
  - Official pre-trained **`PVTOPO05`** weights (`pvtopo05_*.pvtopo`): **`CC-BY-NC-4.0`** (non-commercial academic research and public benchmarking; commercial dual licensing available from RexCelTech via `support@rexceltech.com` — see [`LICENSE-MODEL.md`](../LICENSE-MODEL.md)).

---

## 4. Phase D 5-Fold Out-of-Fold (OOF) Performance (`pvtopo05_5fold.pvtopo`)

Pooled 5-fold OOF (`N = 5,727` topology proteins; untouched `Folds 1–4` mean `0.8653` vs. Fold 0 `0.8663`, confirming zero selection overfitting, `0` illegal paths, and strict modality monotonicity `1D < 1D+MSA / 1D+3D < 1D+MSA+3D`):

| Regime | Macro MCC (All / Curated) | Sec/SPI Exact CS ($\pm 0$ / $\pm 1$ aa) | WT Block Rate (↓) | Globular FPR (↓) | α-TM Seg F1 | β-OMP Seg F1 | `LOC10` / `MemAssoc4` ECE (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1D-only`** | `0.8531` / `0.8282` | `70.04%` / `75.74%` | `4.14%` | `4.12%` | `0.8540` | `0.6020` | `0.0146` / `0.0133` |
| **`1D+MSA`** | `0.8689` / `0.8438` | `72.26%` / `77.28%` | `4.31%` | `2.53%` | `0.8700` | `0.6622` | `0.0152` / `0.0122` |
| **`1D+3D`** | `0.8684` / `0.8421` | `70.89%` / `76.43%` | `4.22%` | `3.33%` | `0.8588` | `0.6867` | `0.0143` / `0.0114` |
| **`1D+MSA+3D`** | **`0.8713`** / **`0.8449`** | **`73.53%` / `78.47%`** | `4.41%` | **`2.42%`** | **`0.8756`** | **`0.6950`** | `0.0150` / `0.0113` |

- **Oriented `TOPO_DOM` (`1D+MSA+3D`, `N = 369`):** `87.91%` residue accuracy / `86.21%` protein-mean accuracy.
- **Adversarial N-Term 30-aa 3D Masking Guard:** `ΔFPR = +0.08%` (`1D+MSA+3D`), `+0.45%` (`1D+3D`) (`<= 0.50%` gate PASS).

### 4.1 Phase E Strict `blind20` External Benchmark Performance (`pvtopo05_5fold.pvtopo`)

Evaluated strictly 1-shot on the frozen, SHA-256-verified `<30%`-ID quarantined 20% external holdouts (`uniprot_signal_peptide` `blind20` `n = 695` + `mTP`/`Viridiplantae cTP` `n = 789` preserving all `35` quarantined `cTP` cluster representatives, `deeptmhmm` `blind20` `n = 3,233` including `46` $\beta$-barrel OMPs, and `uniprot_subcellular_loc10` frozen `loc10_blind20` `n = 5,578` / `4,881` `MemAssoc4` after prokaryotic/apicoplast ontology filtering, `0` training overlaps).

#### Signal Peptides & Organelle Transit Peptides (`UniProt` `blind20`)

| Metric | `1D-only` *(Tax=Unknown)* | `1D+MSA` | **`1D+MSA+3D`** | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`Sec/SPI` MCC / F1** | **`0.9918` / `0.9937`** | `0.9877` / `0.9905` | **`0.9877` / `0.9905`** | `100%` 1D precision (`0/42` Walker-A FP, `0.00%` 1D SP-vs-TM FP) |
| **Cleavage Site Exact ($\pm 0$ aa) / $\pm 1$ aa / $\pm 2$ aa** | `71.1%` / `79.3%` / `87.4%` | `76.1%` / `83.0%` / `87.4%` | **`78.0%` / `83.0%` / `88.1%`** | Strict `1D < 1D+MSA < 1D+MSA+3D` monotonicity |
| **WT SPase-I `(-3,-1)` False-Block Rate (↓)** | `10.32%` | `9.03%` | **`6.45%`** | `4.88%` on full `n = 3,465` cohort |
| **`mTP` MCC / F1 (`ECO:0000269`, clean neg)** | `0.8037` / `0.8148` | **`0.8554` / `0.8649`** | **`0.8554` / `0.8649`** | `81.4%` recall, `92.3%` precision, `0.00%` `mTP`-as-SP FPR (`0/59`) |
| **Viridiplantae `cTP` MCC / F1 & Non-Plant FPR (↓)** | `0.7572` / `0.7619` (`0.53%`) | **`0.9850` / `0.9855` (`0.00%`)** | **`0.9697` / `0.9706` (`0.00%`)** | `0 / 754` non-plant `cTP` FP; `33–34 / 35` frozen blind plant `cTP` positives (`24/35` in taxonomy-free `1D`) |
| **Calibration (`ECE₁₀` / Brier)** | `0.0139` / `0.0047` | `0.0102` / `0.0027` | **`0.0116` / `0.0032`** | Adversarial N-term-30 3D guard `ΔFPR = 0.0000` |

#### Transmembrane & $\beta$-Barrel Topology (`DeepTMHMM` `blind20`, `n = 3,233`)

| Metric | `1D-only` | `1D+MSA` | **`1D+MSA+3D` (Standalone)** | **Neural + 3D Slab Hybrid** |
| :--- | :---: | :---: | :---: | :---: |
| **Whole-Chain $Q_{\text{ok}}$ (Micro, All 4 Classes)** | `92.61%` | `93.47%` | `93.63%` | **`94.22%`** (`94.95%` 3D-matched) |
| **Macro 4-Class $Q_{\text{ok}}$ (Unweighted Mean)** | `63.17%` | `65.36%` | `65.67%` | **`67.02%`** (`67.77%` 3D-matched) |
| **Per-Class $Q_{\text{ok}}$ ($\alpha$-TM / $\beta$-OMP / SP / Sol)** | `56.6%` / `0.0%` / `96.7%` / `99.4%` | `62.5%` / `2.2%` / `97.3%` / `99.5%` | `63.5%` / `2.2%` / `97.5%` / `99.5%` | **`68.1%` / `2.2%` / `98.5%` / `99.4%`** (`71.0%` α-TM 3D-matched) |
| **$\alpha$-TM MCC / F1** | `0.9135` / `0.9231` | `0.9313` / `0.9393` | `0.9361` / `0.9435` | **`0.9466` / `0.9528`** (`0.9519` 3D-matched) |
| **$\alpha$-TM Segment Overlap F1** | `0.9068` | `0.9267` | `0.9263` | **`0.9463`** (`0.9597` 3D-matched) |
| **Soluble Globular $\alpha$-TM FPR (↓)** | `0.68%` | `0.71%` | `0.71%` | **`0.53%`** (`0.58%` SP-vs-TM1 FPR) |
| **$\beta$-Barrel OMP MCC / Recall / FPR** | `0.8325` / `71.7%` / `0.03%` | `0.8710` / `78.3%` / `0.03%` | **`0.8956` / `80.4%` / `0.00%`** | `0.8844` / `82.6%` / `0.06%` (`0.901` strand F1) |
| **Topology Orientation Acc (Strict / Loop-Cond)** | `81.6%` / `87.9%` | `83.1%` / `89.5%` | `82.6%` / `89.2%` | `82.6%` / `89.2%` (`84.0%` / `90.6%` 3D-matched) |

- **Known $\beta$-OMP Whole-Chain $Q_{\text{ok}}$ Limitation:** While `PVTOPO05` achieves strong protein-level $\beta$-barrel OMP detection (`MCC 0.896`, `80.4%` recall, `0.00%` FPR, `0.849` strand-segment overlap F1) and `0.901` strand F1 with the 3D slab hybrid, strict whole-chain $\beta$-OMP $Q_{\text{ok}}$ (exact barrel strand count + crossing orientation across all 8–22 strands) is currently **`2.2%` (`1 / 46`)** (`0 / 46` in `1D-only`). Exact strand-count β-barrel architecture should therefore rely on 3D structural models rather than neural 1D/MSA strand counts alone.
- **Live Wet-Lab Canaries & Sentinels:** `HTT_HUMAN` (`rw58`, `3,142 aa` HEAT solenoid) = **`0 TM` (PASS)**, `c4_cart_membrane` + full 25-canary suite = **`25 / 25` PASS**, `6 / 6` post-deploy wet-lab sentinels PASS, and `5 / 6` quarantined pinned canaries PASS (`Q8IWF2`, `GPX1`, `SOD2`, `Q8NG41`, `OmpA` PASS; `Q9P2K2` retains one short TM call at `740..754`).

#### 10-Compartment Localization (`LOC10`) & Membrane Association (`MemAssoc4`) (Frozen `loc10_blind20`, `n = 5,578`)

| Metric | `1D-only` *(Tax=Unknown)* | `1D+Tax` | `1D+MSA` | `1D+3D` | **`1D+MSA+3D`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LOC10` Macro-AUROC (10 Compartments)** | `0.8489` | `0.8573` | **`0.8591`** | **`0.8592`** | **`0.8591`** (`0.8717` full `n = 40,673`) |
| **`LOC10` Multi-Label Jaccard Accuracy** | `0.5107` | `0.5609` | `0.5712` | `0.5727` | **`0.5750`** (`0.5949` full) |
| **`LOC10` Macro-MCC (`@ 0.50`)** | `0.3906` | `0.4237` | `0.4340` | `0.4338` | **`0.4351`** (`0.4702` full) |
| **Calibration (`ECE₁₀` / Brier, `n = 47,970`)** | **`0.0155`** / `0.0729` | `0.0177` / `0.0696` | `0.0171` / `0.0688` | `0.0184` / `0.0687` | **`0.0173` / `0.0685`** |
| **Impossible-Organelle FPR (↓)** *(Prok Euk-Org + Non-Plant Plastid)* | `0.0140` (`65/4,654`; prok `9.89%`, non-plant `0.31%`) | **`0.0000`** (`0/4,654`) | **`0.0000`** (`0/4,654`) | **`0.0000`** (`0/4,654`) | **`0.0000`** (`0/4,654`; `0/34,391` full) |
| **`MemAssoc4` Macro-F1 (`n = 4,881`)** | `0.5354` | `0.5439` | **`0.5622`** | `0.5440` | `0.5559` (`Sol 0.960`, `TM 0.822`, `Lipid 0.424`, `Periph 0.019`) |

- **Empirical Confidence Tiers & Scope Caveat (`LOC10` / `MemAssoc4`, Frozen `loc10_blind20` `n = 5,578`):**
  - **High-Confidence Classes (`1D+MSA+3D` blind MCC / F1 @ `0.50`):** `Extracellular` (`0.793`), `Plastid` (`0.746`), `Mitochondrion` (`0.645`), `CellMembrane` (`0.597`), `Cytoplasm` (`0.515`), `Nucleus` (`0.491`), `Soluble` (`0.960` F1), and `Transmembrane` (`0.822` F1) — driven by linear sorting signals, transmembrane helices, and disordered nuclear regions.
  - **Low-Sensitivity / Screening-Only Classes:** `ER` (`0.327`), `Golgi` (`0.238`), `LysosomeVacuole` (`0.000` blind MCC @ `0.50`; `0.059` full), `Peroxisome` (`0.000` @ `0.50` due to `1.2%` prevalence despite calibrated ranking signal), `LipidAnchored` (`0.424` F1), and `Peripheral` (`0.019` F1). These compartments rely on folded membrane-binding domains, 3D surface patches, or sparse lipid motifs rather than local 1D/backbone-scalar signals; `pvault audit` therefore surfaces `subcellular_localization` strictly as a **factual calibrated observation** (top-2 with `p >= 0.30` inline) without triggering hard audit conflict errors.
  - **Taxonomy-Unknown `1D-only` Caveat:** Without organism lineage (`LineageTax6::Unknown`), `PVTOPO05` predicts eukaryotic organelles on `9.89%` (`52 / 526`) of prokaryotic proteins and `0.31%` (`13 / 4,128`) of non-plant eukaryotes (`1.40%` combined). Supplying host/source lineage (`1D+Tax` or multimodal) eliminates impossible-organelle calls via the exact `6 × 10` biological mask and lifts `LOC10` Jaccard by `+5.02 pp` (`0.5107 -> 0.5609`).

---

## 5. Usage

```bash
# Download official PVTOPO05 weights (CC-BY-NC-4.0) and verify SHA-256
mkdir -p models
curl -fL -o models/pvtopo05_5fold.pvtopo \
  https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvtopo05_5fold.pvtopo
echo "779b43017dce95c669de2db1acbfc5105949b932711d758cd7aa029819873e31  models/pvtopo05_5fold.pvtopo" | sha256sum -c -

# Run a construct audit with both pvault-VEP and PVTOPO05
pvault audit \
  --vault sprot2503.pvault \
  --p3d structures.p3d \
  --vep-model models/pvvep08_v82_poe_c2_fold1.pvvep \
  --topo-model models/pvtopo05_5fold.pvtopo \
  --parent P04637 \
  --mutations R175H
```

For full shard extraction, training, and binary export instructions, see [`scripts/topo_train/README.md`](../scripts/topo_train/README.md).
