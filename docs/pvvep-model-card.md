# `pvault-VEP` (`PVVEP`) Model Card & Release History (`PVVEP08` `v8.2` Active)

`pvault-VEP` (`PVVEP08` `v8.2 PoE-F1` Fold-1) is a compact (`21.28 MiB`), pure-CPU, **100% zero-OOF, 0%-external-GEMME, zero-aux** **Factorized Dual-Tower Potts + Global Hopfield Variant Effect Predictor** with unified substitution + indel scoring (`C2` `UnifiedMdi`) integrated natively into `pvault` (`pvault audit`, `pvault evaluate`, and `pvault score-dms --vep-model <path.pvvep>`).

From a single deterministic forward pass on a wild-type protein, `pvault-VEP` emits:

- **Zero-sum site fields** `h_i ∈ ℝ^20` (decomposed into orthogonal 3D structural stability and evolutionary MSA towers, temperature-calibrated on unsupervised held-out homolog likelihoods and combined via 0-parameter Additive Bayesian Product-of-Experts `PoE-F1`)
- **Reciprocal, double-centered symmetric pairwise couplings** `J_ij ∈ ℝ^(20×20)` **+ symmetric global rank-$r$ Hopfield modes** `W_i ∈ ℝ^(20×r)` (exact analytic `sqrt(w_i w_j)` single- and multi-mutant epistasis `ΔE` for arbitrary mutation depths `D1 … D5+`)
- **Unified neural substitution + indel scoring (`C2` `UnifiedMdi`)**: Jointly calibrated Potts WT margin + affine Durbin Profile-HMM (`M/D/I` vs. WT-Match transitions) + bounded uniform-reference 20-AA insertion profile (`log p_ins(a) + ln 20 <= +ln 20`) + exact Durbin (1998) Profile-HMM Forward `log_sum_exp` register-shift marginalization (`beta = 1.0 nat^-1`, zero `/ K` division) incorporating the physics-inspired `C2` 3D structural indel potential (Zamyatnin residue volumes, Pace–Scholtz helix propensity, literature H-bond/buried-charge/sheet-Pro penalties, Eriksson cavity slope, and ANM closure spring at `1 / RT`), placing substitutions, multi-mutants, deletions, insertions, and truncations on a **single calibrated physical `nats` scale** (`UnifiedMdi` is the sole indel scoring engine; `score-dms` normalizes by cached `sigma_fused_nats(p)` while Construct Audit emits calibrated wire bits `nats × LOG2_E`)

All inference executes in pure safe Rust (`#![forbid(unsafe_code)]`) over zero-copy `mmap`-backed 64-byte-aligned BLIS panels (`< 1 ms` model load, pure CPU AVX2/NEON/WASM — zero GPU, zero PyTorch, and zero ONNX runtime required).

---

## 1. Official Pre-Trained Checkpoint & Checksums

| Artifact | Size | Precision | SHA-256 | License |
| :--- | ---: | :---: | :--- | :--- |
| **`pvvep08_v82_poe_c2_fold1.pvvep`** *(Active `v8.2`)* | `22,309,248 B` (`21.28 MiB`) | Pure `f32` | `4bc595822dd02e2f2ff6b096299f806257601e40c3ee50da25c2eff61269299b` | [`CC-BY-NC-4.0`](../LICENSE-MODEL.md) |
| `pvvep07_v72_fold1.pvvep` *(Prior `v7.2.1`)* | `17,623,232 B` (`16.81 MiB`) | Pure `f32` | `85f45e0cd55b118d30c182135b98ead3ca66634df7569a6af2c702966bc0218d` | [`CC-BY-NC-4.0`](../LICENSE-MODEL.md) |

- **Download (Hugging Face, ungated)**: <https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvvep08_v82_poe_c2_fold1.pvvep> *(legacy `v7.2.1` remains archived in the same repository)*

---

## 2. Architecture & Zero-Leakage Feature Contract

`pvault-VEP` (`PVVEP08` `v8.2 PoE-F1`) factorizes structural and evolutionary evidence into **two strictly orthogonal towers** combined via a **0-parameter Additive Bayesian Product-of-Experts (`PoE-F1`)** Hamiltonian (`cond_fused = alpha_i * cond_3d / T*_3d + beta_i * cond_evo / T*_evo` with exact `sqrt(w_i w_j)` `J_ij` + global Hopfield couplings and `0%` external GEMME skip), eliminating early-fusion modal cancellation and preserving pure 3D accuracy on orphan/de novo proteins:

| Component | `Struct3dTowerV4` (3D Structure Tower) | `EvoTowerV6` (Evolutionary MSA Tower) |
| :--- | :--- | :--- |
| **Backbone** | 4 Edge-Gated MPNN layers, `d = 160`, `msg_dim = 256`, `k = 32` spatial kNN + global Hopfield modes | 4 Edge-Gated MPNN layers, `d = 160`, `msg_dim = 256`, `k = 24` (`12` local + `12` APC-MI, `r = 16` rank couplings) + global Hopfield modes |
| **Weight Footprint (`fp32`)** | `~10.6 MiB` (`Struct3dTowerV4`) | `~10.6 MiB` (`EvoTowerV6`; `21.28 MiB` combined) |
| **Node Inputs** | `80`-dim: `N, Cα, C, O` + Dauparas virtual `Cβ` kinematics, `DSSP`, first-party `pvault State3Di-v2` (Foldseek-inspired 18D VQ-VAE, non-interoperable with Foldseek 3Di), `HSE_up/down`, cofactor pocket bits, 3D closure geometry, and `+4D` sequence-free Gaussian Network Model (`GNM`) spectral mechanics (`MSF`, `fast_stiffness`) | `238`-dim: 5-shell Hellinger MSA profiles, clade jump/depth features, discrete-`Γ4` reversible CTMC skip, Boltzmann temperature tracks, Boltzmann-weighted MSA flank-persistence indel statistics (empirical flank gap persistence — NOT a TKF91 birth-death model), and closed-form shrunk `GaussDCA` / `mfDCA` coupling summary (NOT `plmDCA`) |
| **Edge Inputs** | 25 atom-pair × 16 Gaussian RBFs (`[2.0, 22.0] Å`), local `SE(3)` frames, relative sequence separation | Local sequence offsets, damped `MI_APC` coevolutionary edges, and 4D closed-form shrunk `GaussDCA` reciprocal blocks |
| **Analytical Physics / Evo Skips** | `C2` physics-inspired 3D structural indel potential (`α_indel_phys3d = 1.0`, Zamyatnin volumes, Pace–Scholtz helix propensity, Eriksson cavity slope, ANM closure spring at `1 / RT`) | **0% external GEMME skip** (100% pure neural `EvoTowerV6` evolutionary energy) |
| **Calibration & Indel Scoring (`fusion_mode = 3`, `default_indel_mode = 2`, sole `UnifiedMdi` engine)** | Unsupervised held-out `val_fold_1` homolog NLL Potts temperatures (`T*_s3d = 1.4974`, `T*_evo = 2.9120`) + `PoE-F1` sitewise-max-sum weights (`r_evo = 1.0`, Bayesian-shrunk conservation modulation, continuous orphan IDR floor) + exact `sqrt(w_i w_j)` `J_ij`/Hopfield + `C2` `UnifiedMdi` (bounded uniform `ins_aa` log-odds `<= +ln 20`, exact Durbin 1998 Forward `log_sum_exp` register-shift marginalization at `beta = 1.0 nat^-1`) | |
| **Supported Regimes** | `3D+MSA` (dual-tower), `3D-only` (orphans / de novo), `MSA-only` (unmodeled / disordered chains), giant chains (`L > 2048` coherent windowing) | |

### Feature Isolation, Zero-Aux Self-Supervision & 100% Zero-OOF Fusion (`v8.0 → v8.2`)
- **Strict modality isolation**: Zero wild-type amino-acid inputs in `Struct3dTowerV4` and zero 3D coordinate inputs in `EvoTowerV6` (`0.0` cross-tower feature leakage).
- **100% Zero-OOF & zero experimental labels**: Neural weights (`Struct3dTowerV4`, `EvoTowerV6`), unsupervised Potts temperatures (`T*_s3d = 1.4974`, `T*_evo = 2.9120`, fitted strictly on held-out `val_fold_1` homolog NLL), and the 0-parameter `PoE-F1` Bayesian fusion law (`r_evo = 1.0`, `K_neff = 8.0`, `pLDDT` ramp `40→70`) used **zero** experimental DMS fitness, `ΔΔG`, or ClinVar pathogenicity mutation labels, zero OOF-fitted fusion weights, zero external GEMME skips, zero crystallographic B-factors in inference inputs, and zero external neural pLM embeddings.
- **Zero auxiliary supervision (`--disable-all-aux`)**: Trained strictly with self-supervised natural-sequence objectives (`0%` Swiss-Prot `ACT_SITE`, `0%` BioLiP2 ligand/metal, `0%` PDB interface supervision; `s3d_aux_exported = 0`, `evo_aux_exported = 0`).
- **Exact `sqrt(w_i w_j)` `UnifiedMdi` first-principles indel calibration**: Bounded uniform insertion emission log-odds (`log p_ins(a) + ln 20 <= +ln 20`), exact Durbin (1998) semi-global Forward `log_sum_exp` register-shift marginalization at thermodynamic `beta = 1.0 nat^-1` with unified single-gap `delins` and exact `M×M` / `M×D` Potts $J_{ij}$ + Hopfield shift Hamiltonians, plus `C2` pure-3D indel physics (`1/RT`).
- **Exact Rust ↔ NumPy parity**: Verified `< 1e-6` parity across `h_i`, `J_ij`, Hopfield modes, `indel_hmm`, `ins_aa`, and `ΔE`.

---

## 3. Training Corpus, Balanced Splits, Evaluation Methodology & Licensing

- **Pretraining Corpus (`PVVSHD04`)**: `109,107` natural protein clusters (`87,107` 3D clusters from commercial-permissive `PDB100` `CC0-1.0` + `AFDB/SwissProt` `CC-BY-4.0`, plus `22,000` unimodal `MSA-only` clusters).
- **Balanced Component-Capped 5-Fold Split (`fold_override_v2`)**: Eliminates the Fold-0 multi-domain bridging collapse present in `v6.0` by capping connected components and balancing all 5 folds (`val_fold = 1`, `train_folds = {0, 2, 3, 4}`).
- **Unsupervised Calibration & 100% Zero-OOF Fusion**: Neural weights (`Struct3dTowerV4`, `EvoTowerV6`) and Potts temperatures (`T*_s3d = 1.4974`, `T*_evo = 2.9120`) used strictly unsupervised natural-sequence objectives (`val_fold_1` homolog NLL for temperatures; zero experimental DMS, `ΔΔG`, or ClinVar labels). `v8.2` `PoE-F1` eliminates all 11 legacy OOF-tuned `PVVEP07` fusion scalars and external GEMME skips in favor of a 0-parameter analytical Bayesian fusion law. Because ProteinGym v1.3 was evaluated across model generations `v1.0 → v8.2`, v1.3 numbers should be interpreted transparently as standardized developmental benchmarks, complemented by the frozen post-2024 and post-2025 blind holdout results below.
- **Licensing**:
  - `pvault` source code (`crates/`, `scripts/`): **`AGPL-3.0-or-later`** ([`LICENSE`](../LICENSE)).
  - Official pre-trained `pvault-VEP` weights (`*.pvvep`): **`CC-BY-NC-4.0`** ([`LICENSE-MODEL.md`](../LICENSE-MODEL.md)). Commercial dual licensing is available via **[support@rexceltech.com](mailto:support@rexceltech.com)**.

---

## 4. ProteinGym v1.3 4-Track Benchmark & Blind Holdouts (`pvvep08_v82_poe_c2_fold1.pvvep`)

Evaluated across all 4 official ProteinGym v1.3 tracks using ProteinGym's official bundled MSAs and AF2 PDBs (`Standalone` Mode A, canonical single-model **`C2` `UnifiedMdi`**, `0%` external GEMME, `0` NaN, `0` errors, pure CPU):

| ProteinGym v1.3 Track | Mode | Primary Metric | Leaderboard Ref | Key Highlights |
| :--- | :--- | :---: | :---: | :--- |
| **DMS Substitutions** (`217` assays, `2.47M` variants) | Standalone (`3D+MSA`) | **Spearman `0.498`** | `#4 / 98` (`#1 / 23` unified) | `40.9s` total CPU (`0%` GEMME, 1-fold, `21.28 MiB`) |
| **DMS Substitutions** (`217` assays, `2.47M` variants) | Pure `3D-only` (`0` MSA) | **Spearman `0.462`** | `#1 / 4` Structure | Stability **`0.691`** (`15.5s` total CPU) |
| **DMS Indels** (`66` assays, `287k` variants) | Standalone (`C2` `UnifiedMdi`) | **Spearman `0.447`** *(NDCG **`0.775`**)* | `#8 / 25` (**`#1 / 25` NDCG**) | `10.47s` total CPU (`3D-only` Stability `0.523`, NDCG **`0.777`**); `#2 / 23` unified DMS Avg (`0.473`) |
| **Clinical Substitutions** (`2,525` genes, `62.7k` variants) | Standalone (`MSA-only`) | **Mean Gene AUC `0.905`** | `#5 / 14` | Pure neural `EvoTowerV6` (`0%` GEMME) |
| **Clinical Indels** (`1,555` genes, `2.88k` variants) | Standalone (`MSA-only`) / Vault Dual | **Pooled AUC `0.872` / `0.888`** | `#6 / 19` | `+0.023` MSA vs `v7.2.3`; Vault Dual **`0.888`** (`+0.012` vs `v7.2.1`) |

### Frozen Post-2024 & Post-2025 Blind Holdouts (`0` Overlaps `>= 30%` ID to ProteinGym v1.3)
- **Post-2025 MaveDB Substitutions**: Mean Spearman **`0.5509`** (Post-2024 MaveDB: **`0.6029`**).
- **Post-2025 ClinVar Substitutions**: All AUROC **`0.8593`**, strictly unseen `< 30%` ID **`0.8879`**, zero-Clan/CATH **`0.8464`**; Post-2024 ClinVar Gene-34 Macro AUROC **`0.8919`** (`+0.0194` vs `v7.2.1`).
- **Post-2025 ClinVar Indels**: Pooled AUROC **`0.9241`** (`+0.0520` vs `v7.2.1`).

---

## 5. Release & Ablation History (`v1.0` → `v8.2`)

We maintain a transparent record of model generations — including both breakthroughs and diagnosed failure modes — to support full scientific reproducibility.

| Version | Format / Size | Architecture & Training Highlights | ProteinGym v1.3 Summary |
| :--- | :---: | :--- | :--- |
| **`v1.0`** *(Fold 1)* | `PVVEP01` (`8.51 MiB`) | Single early-fusion MPNN (`d=128`, 4L), uniform `w_potts_wt = 1.0` | Validated end-to-end Rust↔PyTorch parity (`< 1.6e-5`); exposed WT over-sharpening on high-depth MSAs. |
| **`v1.1`** *(Fold 1)* | `PVVEP01` (`8.51 MiB`) | `w_potts_wt_with_msa = 0.25`, `25%` MSA col mask, `50%` shell-0 drop | Pure `3D-only` hit `#1 / 4` Structure (`0.448`, Stability `0.604`); diagnosed unmasked `deep_msa_kl` shortcut. |
| **`v1.2`** *(Fold 1)* | `PVVEP01` (`8.51 MiB`) | Masked-only `deep_msa_kl`/`indel_bce`, `0.15 Å` jitter, giant-chain `L > 2048` 3D projection | Fixed high-MSA inversion (`3D+MSA 0.441`, DMS Indels `0.418`, Clinical Subs `0.895`); diagnosed early-fusion Stability suppression. |
| **`v2.0`** *(Fold 1)* | `PVVEP02` (`14.88 MiB`) | First factorized dual-tower split (`Struct3dTowerV2` + orthogonal `EvoTowerV2`) | Eliminated `-E_3d` cancellation (`3D-only 0.450`, `3D+MSA 0.462`, Clinical Indels `0.890`). |
| **`v3.1`** *(Fold 1)* | `PVVEP03` (`14.91 MiB`) | `EvoTowerV3.1` (reversible CTMC skip + 7 priv-3D aux heads) + `C3dGatedAdditiveCons` + GEMME fusion | Jumped `dms-subs` SA to `0.486` (`#7/98`), Clinical Subs Vault `0.916` (`#4/14`), Clinical Indels Vault `0.907` (`#5/19`). |
| **`v4.0`** *(Fold 1)* | `PVVEP04` (`14.70 MiB`) | `EvoTowerV4` (`+GaussDCA`, `0%` GEMME clean-room) + `S2` thermodynamic Potts/HMM indels | `dms-indels` `S2+hybrid 0.474` (`#2/25`), `clinical-indels` SA `0.879`; clean-room `0%`-GEMME subs `0.477`. |
| **`v5.0`** *(Fold 1)* | `PVVEP05` (`14.70 MiB`) | `Struct3dTowerV3` (`+4D` GNM, `σ ≤ 0.20 Å` jitter, `87,107` 3D clusters, `Phys ΔΔG` skip) + `EvoTowerV4` + 3-pillar GEMME skip | `dms-subs` `0.497` (`#5/98`), pure `3D-only` `0.467` (Stability `0.676`), `dms-indels` `0.472` (`#2/25`), `clinical-subs` `0.914` (`#4/14`), `clinical-indels` Vault `0.925` (`#3/19`). |
| **`v6.0`** *(Fold 1)* | `PVVEP06` (`14.70 MiB`) | First `UnifiedMdi` single-scale sub+indel head + per-event multi-edit audit decomposition (aux-supervised, Fold-0 imbalanced) | `dms-subs` `0.497`, `3D-only` `0.469`, `dms-indels` Vault `0.469` (`#2/25`), `clinical-subs` `0.914`, `clinical-indels` SA `0.900`. |
| **`v7.0`** *(Fold 1)* | `PVVEP07` (`16.81 MiB`) | Strictly zero-aux (`--disable-all-aux`) from-scratch retrain on balanced `fold_override_v2` + `EvoTowerV5-1A` (`4L, +4D GaussDCA`) + pure-3D indel prior | `dms-subs` `0.496`, `3D-only` Stability `0.691` & Depth-2 `0.461`, `clinical-subs` Vault `0.918` / SA `0.914`; diagnosed masked-only `indel_hmm` calibration drift. |
| **`v7.1`** *(Fold 1)* | `PVVEP07` (`16.81 MiB`) | Clean unmasked-column `indel_hmm` / `ins_aa` supervision + exact 1:1 physical `nats` scale (`4.29e-6` parity) | Fixed `indel_hmm` calibration (`1.00–1.04×` on unseen fold-1), `dms-subs` `0.498` (`#4/98`), `dms-indels` `0.444`, `clinical-indels` SA `0.839`. |
| **`v7.2.1 + Wave 1A`** *(Fold 1)* | `PVVEP07` (`16.81 MiB`) | Zero-retrain unsupervised `val_fold_1` homolog NLL Potts temperatures (`T*_evo=2.255, T*_s3d=1.314`) + calibrated `scale_bits()` + Rose-free MJ Table 3 / virtual-$C_\beta$ `struct_physics` + Boltzmann-weighted flank-persistence & 3D `UnifiedMdi` + `<30%` SW-ID oracle stratification | `dms-subs` `0.498` (`#4/98`), pure `3D-only` `0.467` (`#1/4` Structure, Stability `0.691`), `dms-indels` SA `0.453` / Vault `0.455` (`#5/25`), `clinical-subs` SA `0.914` / Vault `0.915` (`#4/14`), `clinical-indels` SA `0.863` / Vault `0.876` (`#6/19`). |
| **`v8.2 PoE-F1`** *(Active Fold 1)* | **`PVVEP08` (`21.28 MiB`)** | 100% zero-OOF, `0%` external GEMME dual-tower (`Struct3dTowerV4` + `EvoTowerV6`, `d=160` + global Hopfield modes), 0-parameter Additive Bayesian `PoE-F1` (`T*_s3d=1.4974, T*_evo=2.9120`), exact `sqrt(w_i w_j)` `J_ij`/Hopfield, and `C2` 3D indel physics (`UnifiedMdi`) | **`dms-subs` `0.498` (`#4/98`, `#1/23` unified)**, pure **`3D-only` `0.462` (`#1/4` Structure, Stability `0.691`)**, **`dms-indels` `0.447` (`#1/25` NDCG `0.775`, `10.47s` CPU)**, **`clinical-subs` MSA `0.905` (`#5/14`)**, **`clinical-indels` MSA `0.872` / Vault `0.888` (`#6/19`)**, Post-2025 ClinVar Indels **`0.9241`**. |

---

## 6. Usage

```bash
# Download official pvault-VEP (PVVEP08 v8.2 PoE-F1) weights (CC-BY-NC-4.0) and verify SHA-256
mkdir -p models
curl -fL -o models/pvvep08_v82_poe_c2_fold1.pvvep \
  https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvvep08_v82_poe_c2_fold1.pvvep
echo "4bc595822dd02e2f2ff6b096299f806257601e40c3ee50da25c2eff61269299b  models/pvvep08_v82_poe_c2_fold1.pvvep" | sha256sum -c -

# Score a ProteinGym-format DMS assay directory (zero GPU, standalone MSAs + AF2 PDBs)
pvault score-dms \
  --mode standalone \
  --track dms-subs \
  --vep-model models/pvvep08_v82_poe_c2_fold1.pvvep \
  --msa-dir /path/to/msa_files \
  --pdb-dir /path/to/structures \
  --reference /path/to/reference.csv \
  --assays-dir /path/to/assays \
  --out-dir /path/to/scores

# Pure 3D-only mode (orphans / de novo designs, zero MSA) — omit --msa-dir
# Pure MSA-only mode (no 3D structures) — pass --msa-only
```

For full training, distillation, and binary export instructions, see [`scripts/vep_train/README.md`](../scripts/vep_train/README.md).

## 7. Citation

If you use `pvault` or `pvault-VEP` (`PVVEP08`) in academic research or benchmarks, please cite the archived Zenodo software record (Concept DOI [`10.5281/zenodo.25201269`](https://doi.org/10.5281/zenodo.25201269); `v0.1.0` Version DOI [`10.5281/zenodo.25425692`](https://doi.org/10.5281/zenodo.25425692); see [`CITATION.cff`](../CITATION.cff)).
