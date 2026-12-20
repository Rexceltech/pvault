# `pvault-VEP` Model Card

`pvault-VEP` is a compact (`21.28 MiB`), pure-CPU, self-supervised **Factorized Dual-Tower Potts + Global Hopfield Variant Effect Predictor** with unified substitution and indel scoring, integrated natively into `pvault` (`pvault audit` and `pvault score-dms --vep-model <path.pvvep>`).

From a single deterministic pass on a wild-type protein, `pvault-VEP` emits:

- **Zero-sum site fields** $h_i \in \mathbb{R}^{20}$ decomposed across orthogonal 3D structure and MSA evolutionary towers, calibrated on unsupervised held-out homolog likelihoods and fused via a zero-parameter Additive Bayesian Product-of-Experts rule.
- **Reciprocal symmetric pairwise couplings** $J_{ij} \in \mathbb{R}^{20 \times 20}$ **and low-rank global Hopfield modes** $W_i \in \mathbb{R}^{20 \times r}$ for exact analytic multi-mutant epistasis ($\Delta E$) at arbitrary mutation depths.
- **Unified substitution and indel scoring:** Jointly combines Potts wild-type margins, an affine Durbin Profile-HMM, bounded uniform-reference insertion emissions ($\le +\ln 20$), and exact Profile-HMM Forward `log_sum_exp` register-shift marginalization paired with a physics-based 3D structural indel potential (Zamyatnin residue volumes, Pace–Scholtz helix propensity, literature H-bond/buried-charge/sheet-Pro penalties, Eriksson cavity slope, and anisotropic network model closure spring at $1/RT$), placing substitutions, multi-mutants, deletions, insertions, and truncations on a single calibrated physical scale (`nats`, normalized per protein in `score-dms` or reported in bits in `pvault audit`).

All inference runs in memory-safe pure Rust over zero-copy `mmap`-backed 64-byte-aligned panels (`< 1 ms` model load, AVX2/NEON/WASM — no GPU, PyTorch, or ONNX runtime required).

---

## 1. Official Pre-Trained Checkpoints

| Artifact | Status | Size | Precision | SHA-256 | License |
| :--- | :--- | ---: | :---: | :--- | :--- |
| **`pvvep08_v82_poe_c2_fold1.pvvep`** | Active (`v0.1.0`) | `22,309,248 B` (`21.28 MiB`) | `f32` | `4bc595822dd02e2f2ff6b096299f806257601e40c3ee50da25c2eff61269299b` | [`CC-BY-NC-4.0`](../LICENSE-MODEL.md) |
| `pvvep07_v72_fold1.pvvep` | Archived (prior) | `17,623,232 B` (`16.81 MiB`) | `f32` | `85f45e0cd55b118d30c182135b98ead3ca66634df7569a6af2c702966bc0218d` | [`CC-BY-NC-4.0`](../LICENSE-MODEL.md) |

- **Download (Hugging Face, ungated):** <https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvvep08_v82_poe_c2_fold1.pvvep>

---

## 2. Architecture & Modality Isolation

`pvault-VEP` factorizes structural and evolutionary evidence into **two strictly orthogonal towers** fused via an **Additive Bayesian Product-of-Experts** Hamiltonian, preventing modal cancellation between 3D stability and sequence conservation and preserving pure 3D accuracy on orphan or *de novo* proteins:

| Component | 3D Structure Tower | Evolutionary (MSA) Tower |
| :--- | :--- | :--- |
| **Backbone** | 4-layer edge-gated MPNN (`d = 160`, `msg_dim = 256`, `k = 32` spatial neighbors + global Hopfield modes) | 4-layer edge-gated MPNN (`d = 160`, `msg_dim = 256`, `k = 24` local + APC-MI edges, `r = 16` rank couplings + global Hopfield modes) |
| **Weight Footprint (`f32`)** | `~10.6 MiB` | `~10.6 MiB` (`21.28 MiB` combined) |
| **Node Inputs** | `80`-dim: `N, Cα, C, O` + virtual `Cβ` kinematics, DSSP, local structural alphabet (`State3Di-v2`), half-sphere exposure (`HSE_up/down`), cofactor pocket indicators, 3D closure geometry, and sequence-free Gaussian Network Model spectral mechanics (`MSF`, high-frequency stiffness) | `238`-dim: 5-shell Hellinger MSA profiles, phylogenetic clade/depth features, discrete-$\Gamma_4$ reversible CTMC substitution prior, Boltzmann temperature tracks, empirical flank-persistence indel statistics, and closed-form regularized `GaussDCA` coupling summaries |
| **Edge Inputs** | 25 atom-pair × 16 Gaussian RBFs (`[2.0, 22.0] Å`), local $SE(3)$ frames, relative sequence separation | Local sequence offsets, damped `MI_APC` coevolutionary edges, and 4D closed-form regularized `GaussDCA` reciprocal blocks |
| **Analytical Physics / External Tools** | Physics-based 3D structural indel potential (Zamyatnin volumes, Pace–Scholtz helix propensity, Eriksson cavity slope, ANM closure spring at $1/RT$) | None (no external evolutionary scoring tools or pretrained language model embeddings) |
| **Calibration & Fusion** | Unsupervised held-out homolog likelihood Potts temperatures ($T^*_{\text{3D}} = 1.4974$, $T^*_{\text{evo}} = 2.9120$), analytical Bayesian Product-of-Experts weights with $\sqrt{w_i w_j}$ coupling scaling, and unified Profile-HMM Forward substitution/indel marginalization | |
| **Supported Regimes** | `3D+MSA` (dual-tower), `3D-only` (orphan / *de novo* proteins), `MSA-only` (unmodeled / disordered chains), long chains (`L > 2048` coherent windowing) | |

### Key Design Properties
- **Strict modality isolation:** Zero wild-type amino-acid inputs in the 3D structure tower and zero 3D coordinate inputs in the MSA tower.
- **Strictly self-supervised with zero experimental fitting:** Neural weights, unsupervised Potts temperatures, and the Bayesian fusion law use zero experimental DMS fitness, $\Delta\Delta G$, or clinical pathogenicity labels, zero auxiliary active-site/ligand/interface supervision, zero crystallographic B-factors in inference inputs, and zero external pLM embeddings.
- **Verified numerical parity:** Pure-Rust inference matches reference PyTorch/NumPy outputs to `< 1e-6` across site fields, pairwise couplings, Hopfield modes, indel HMM parameters, and $\Delta E$.

---

## 3. Training Corpus, Transparency & Licensing

- **Pretraining Corpus:** `109,107` natural protein clusters (`87,107` 3D clusters from commercial-permissive PDB `CC0-1.0` and AlphaFold DB / Swiss-Prot `CC-BY-4.0`, plus `22,000` MSA-only clusters), partitioned into balanced component-capped 5-fold splits (`val_fold = 1`, `train_folds = {0, 2, 3, 4}`).
- **Evaluation Transparency:** Although zero experimental DMS, $\Delta\Delta G$, or ClinVar labels were used in training, temperature calibration, or fusion, ProteinGym v1.3 was used as a standardized evaluation benchmark during architecture iteration. Accordingly, the v1.3 results below should be interpreted transparently as developmental benchmarks alongside the frozen post-2024 and post-2025 blind holdout evaluations.
- **AI-Assisted Development Disclosure:** Much of the architectural iteration, ablation analysis, implementation, code review, and evaluation scripting for `pvault` and `pvault-VEP` was carried out using AI-assisted and agentic engineering workflows under human direction. All training code, inference code, weights, and evaluation recipes are deterministic and open for inspection in this repository.
- **Licensing:**
  - `pvault` source code (`crates/`, `scripts/`): **`AGPL-3.0-or-later`** ([`LICENSE`](../LICENSE)).
  - Official pre-trained `pvault-VEP` weights (`*.pvvep`): **`CC-BY-NC-4.0`** ([`LICENSE-MODEL.md`](../LICENSE-MODEL.md)) — non-commercial academic research and public benchmarking (including ProteinGym) are explicitly permitted. Commercial dual licensing is available via **[support@rexceltech.com](mailto:support@rexceltech.com)**.

---

## 4. Benchmark Summary (`pvvep08_v82_poe_c2_fold1.pvvep`, Pure CPU)

### ProteinGym v1.3 4-Track Reference Evaluations
Evaluated on the official ProteinGym v1.3 bundled MSAs and AlphaFold2 PDBs (single-model unified scorer, pure CPU, `0` NaN, `0` errors):

| ProteinGym v1.3 Track | Modality | Primary Metric | Notes |
| :--- | :--- | :---: | :--- |
| **DMS Substitutions** (`217` assays, `2.47M` variants) | `3D+MSA` | **Spearman `0.498`** (AUC `0.771`, NDCG `0.785`) | `40.9 s` total CPU (8 cores, `21.28 MiB`, 1-fold) |
| **DMS Substitutions** (`217` assays, `2.47M` variants) | `3D-only` (`0` MSA) | **Spearman `0.462`** | Stability **`0.691`** (`15.5 s` total CPU) |
| **DMS Indels** (`66` assays, `287k` variants) | `3D+MSA` | **Spearman `0.447`** · **NDCG `0.775`** | `10.5 s` total CPU (`3D-only` Stability `0.523`, NDCG `0.777`) |
| **Clinical Substitutions** (`2,525` genes, `62.7k` variants) | `MSA-only` | **Mean Gene AUC `0.905`** | Pure neural MSA tower |
| **Clinical Indels** (`1,555` genes, `2.88k` variants) | `MSA-only` / Vault `3D+MSA` | **Pooled AUC `0.872` / `0.888`** | Standalone MSA / live vault dual-tower |

### Frozen Post-2024 & Post-2025 Blind Holdouts (`0` Overlaps $\ge 30\%$ Identity to ProteinGym v1.3)
- **Post-2025 MaveDB Substitutions:** Mean Spearman **`0.5509`** (Post-2024 MaveDB: **`0.6029`**).
- **Post-2025 ClinVar Substitutions:** All AUROC **`0.8593`**, strictly unseen `< 30%` identity **`0.8879`**, unseen superfamily/fold **`0.8464`**; Post-2024 ClinVar 34-gene Macro AUROC **`0.8919`**.
- **Post-2025 ClinVar Indels:** Pooled AUROC **`0.9241`**.

---

## 5. Architectural Evolution

| Milestone | Key Architectural Change | Summary |
| :--- | :--- | :--- |
| **Early-fusion baseline** (`8.5 MiB`) | Single 4-layer MPNN (`d = 128`) combining 3D + MSA inputs | Validated Rust↔PyTorch numerical parity (`< 2e-5`); diagnosed early-fusion modal cancellation between 3D stability and deep MSAs. |
| **Orthogonal dual-tower split** (`14.7–14.9 MiB`) | Separated sequence-free 3D tower + structure-free MSA tower (`GaussDCA`, reversible CTMC prior, GNM spectral mechanics) | Eliminated 3D/MSA cancellation and lifted both `3D-only` and `3D+MSA` performance. |
| **Zero-aux balanced retrain** (`pvvep07_v72_fold1.pvvep`, `16.81 MiB`) | Strictly self-supervised retrain on balanced component-capped 5-fold splits with unmasked Profile-HMM indel calibration and unsupervised Potts temperature scaling | Removed all auxiliary functional supervision while calibrating substitution and indel likelihoods on a single physical scale. |
| **Current `v0.1.0` release** (`pvvep08_v82_poe_c2_fold1.pvvep`, `21.28 MiB`) | Expanded towers (`d = 160`) with low-rank global Hopfield modes, zero-parameter Bayesian Product-of-Experts fusion (zero experimental fusion fitting, zero external tools), and 3D physics-based indel potential | Reached `0.498` DMS Subs, `0.462` `3D-only`, `0.447` DMS Indels (`0.775` NDCG), `0.905` Clinical Subs, `0.872`/`0.888` Clinical Indels, and `0.9241` Post-2025 ClinVar Indels. |

---

## 6. Usage

```bash
# Download official pvault-VEP weights (CC-BY-NC-4.0) and verify SHA-256
mkdir -p models
curl -fL -o models/pvvep08_v82_poe_c2_fold1.pvvep \
  https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvvep08_v82_poe_c2_fold1.pvvep
echo "4bc595822dd02e2f2ff6b096299f806257601e40c3ee50da25c2eff61269299b  models/pvvep08_v82_poe_c2_fold1.pvvep" | sha256sum -c -

# Score a ProteinGym-format DMS assay directory (pure CPU, standalone MSAs + PDBs)
pvault score-dms \
  --mode standalone \
  --track dms-subs \
  --vep-model models/pvvep08_v82_poe_c2_fold1.pvvep \
  --msa-dir /path/to/msa_files \
  --pdb-dir /path/to/structures \
  --reference /path/to/reference.csv \
  --assays-dir /path/to/assays \
  --out-dir /path/to/scores

# Pure 3D-only mode (orphans / de novo designs) — omit --msa-dir
# Pure MSA-only mode (no 3D structures) — pass --msa-only
```

For full training and binary export instructions, see [`scripts/vep_train/README.md`](../scripts/vep_train/README.md).

## 7. Citation

If you use `pvault` or `pvault-VEP` in academic research or benchmarks, please cite the archived Zenodo software record (Concept DOI [`10.5281/zenodo.25201269`](https://doi.org/10.5281/zenodo.25201269); `v0.1.0` Version DOI [`10.5281/zenodo.25425692`](https://doi.org/10.5281/zenodo.25425692); see [`CITATION.cff`](../CITATION.cff)).
