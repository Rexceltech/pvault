# `pvault-VEP` (`PVVEP`) Model Card & Release History (`PVVEP07` `v7.2.1` Active)

`pvault-VEP` (`PVVEP07` `v7.2.1` Fold-1) is a compact (`16.81 MiB`), pure-CPU, zero-shot **Factorized Dual-Tower Potts Variant Effect Predictor** with unified substitution + indel scoring (`UnifiedMdi`) integrated natively into `pvault` (`pvault audit` and `pvault score-dms --vep-model <path.pvvep>`).

From a single deterministic forward pass on a wild-type protein, `pvault-VEP` emits:

- **Zero-sum site fields** `h_i ∈ ℝ^20` (decomposed into orthogonal 3D structural stability and evolutionary MSA towers, temperature-calibrated on unsupervised held-out homolog likelihoods)
- **Reciprocal, double-centered symmetric pairwise couplings** `J_ij ∈ ℝ^(20×20)` (exact analytic single- and multi-mutant epistasis `ΔE` for arbitrary mutation depths `D1 … D5+`)
- **Unified neural substitution + indel scoring (`UnifiedMdi`)**: Jointly calibrated Potts WT margin + affine Durbin Profile-HMM (`M/D/I` vs. WT-Match transitions) + bounded uniform-reference 20-AA insertion profile (`log p_ins(a) + ln 20 <= +ln 20`) + exact Durbin (1998) Profile-HMM Forward `log_sum_exp` register-shift marginalization (`beta = 1.0 nat^-1`, zero `/ K` division) incorporating a parameterized 3D biophysical structural indel prior, placing substitutions, multi-mutants, deletions, insertions, and truncations on a **single calibrated physical `nats` scale** before cross-gene unit-RMS normalization by `sigma_cal_ref_nats` (`UnifiedMdi` is the sole `PVVEP07` indel scoring engine)

All inference executes in pure safe Rust (`#![forbid(unsafe_code)]`) over zero-copy `mmap`-backed 64-byte-aligned BLIS panels (`< 1 ms` model load, pure CPU AVX2/NEON/WASM — zero GPU, zero PyTorch, and zero ONNX runtime required).

---

## 1. Official Pre-Trained Checkpoint & Checksums

| Artifact | Size | Precision | SHA-256 | License |
| :--- | ---: | :---: | :--- | :--- |
| **`pvvep07_v72_fold1.pvvep`** | `17,623,232 B` (`16.81 MiB`) | Pure `f32` | `85f45e0cd55b118d30c182135b98ead3ca66634df7569a6af2c702966bc0218d` | [`CC-BY-NC-4.0`](../LICENSE-MODEL.md) |

- **Download (Hugging Face, ungated)**: <https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvvep07_v72_fold1.pvvep>

---

## 2. Architecture & Zero-Leakage Feature Contract

`pvault-VEP` (`PVVEP07`) factorizes structural and evolutionary evidence into **two strictly orthogonal towers** fused at the energy level (`C3dGatedAdditiveCons` + hierarchical 3-pillar evolutionary skip), eliminating early-fusion modal cancellation and preserving pure 3D accuracy on orphan/de novo proteins:

| Component | `Struct3dTowerV3` (3D Structure Tower) | `EvoTowerV5-1A` (Evolutionary MSA Tower) |
| :--- | :--- | :--- |
| **Backbone** | 4 Edge-Gated MPNN layers, `d = 128`, `msg_dim = 256`, `k = 32` spatial kNN | 4 Edge-Gated MPNN layers, `d = 128`, `msg_dim = 256`, `k = 24` (`12` local + `12` APC-MI, `r = 16` rank couplings) |
| **Weight Footprint (`fp32`)** | `8.49 MiB` (`2.23M` params) | `8.31 MiB` (`2.18M` params; `16.81 MiB` combined) |
| **Node Inputs** | `80`-dim: `N, Cα, C, O` + Dauparas virtual `Cβ` kinematics, `DSSP`, first-party `pvault State3Di-v2` (Foldseek-inspired 18D VQ-VAE, non-interoperable with Foldseek 3Di), `HSE_up/down`, cofactor pocket bits, 3D closure geometry, and `+4D` sequence-free Gaussian Network Model (`GNM`) spectral mechanics (`MSF`, `fast_stiffness`) | `238`-dim: 5-shell Hellinger MSA profiles, clade jump/depth features, discrete-`Γ4` reversible CTMC skip, Boltzmann temperature tracks, Boltzmann-weighted MSA flank-persistence indel statistics (empirical flank gap persistence — NOT a TKF91 birth-death model), and closed-form shrunk `GaussDCA` / `mfDCA` coupling summary (NOT `plmDCA`) |
| **Edge Inputs** | 25 atom-pair × 16 Gaussian RBFs (`[2.0, 22.0] Å`), local `SE(3)` frames, relative sequence separation | Local sequence offsets, damped `MI_APC` coevolutionary edges, and 4D closed-form shrunk `GaussDCA` reciprocal blocks |
| **Analytical Physics / Evo Skips** | Deterministic Rose-free Miyazawa–Jernigan (1996) Table 3 + Dauparas virtual-$C_\beta$ `struct_physics` side-chain `ΔΔG` skip (`α_phys = 0.35`, `0 B` weights) + parameterized 3D biophysical structural indel prior (`α_indel_phys3d = 1.0`) | Hierarchical 3-pillar pure-Rust `GEMME` skip (`α_max = 0.50`, `N_eff,mid = 16.0`, gap power `1.0`) |
| **Calibration & Indel Scoring (`default_indel_mode = 2`, sole `UnifiedMdi` engine)** | Unsupervised held-out homolog NLL Potts temperatures (`T*_evo = 2.255`, `T*_s3d = 1.314`) + cross-gene unit-RMS normalization + calibrated `scale_bits()` (`1 / ln 2`) conversion + Boltzmann-weighted MSA flank-persistence & 3D `UnifiedMdi` (bounded uniform `ins_aa` log-odds `<= +ln 20`, homogeneous calibrated physical-nat Durbin 1998 Forward `log_sum_exp` register-shift marginalization at exact `beta = 1.0 nat^-1` before `/ sigma_cal_ref_nats`; NOT TKF91) | |
| **Supported Regimes** | `3D+MSA` (dual-tower), `3D-only` (orphans / de novo), `MSA-only` (unmodeled / disordered chains), giant chains (`L > 2048` coherent windowing) | |

### Feature Isolation & Strictly Zero-Aux Self-Supervision (`v7.0 → v7.2.1`)
- **Strict modality isolation**: Zero wild-type amino-acid inputs in `Struct3dTowerV3` and zero 3D coordinate inputs in `EvoTowerV5-1A` (`0.0` cross-tower feature leakage).
- **Zero experimental labels in weights & temperature calibration**: Neural weights (`Struct3dTowerV3`, `EvoTowerV5-1A`) and unsupervised Potts temperatures (`T*_evo = 2.255`, `T*_s3d = 1.314`, fitted on held-out `val_fold_1` homolog NLL) used **zero** experimental DMS fitness, `ΔΔG`, or ClinVar pathogenicity mutation labels, zero crystallographic B-factors in inference inputs, and zero external neural pLM embeddings.
- **Disjoint OOF inference-hyperparameter & checkpoint selection disclosure**: Eleven inference-time scalar fusion/gating hyperparameters stored in the `PVVEP07` header (`fusion_weight`, `neff_ramp_k`, `fusion_cons_lambda`, `boltz_wt_gamma0`, `fusion_gemme_alpha_max`, `fusion_gemme_neff_mid`, `fusion_gemme_gap_power`, `fusion_phys_ddg_alpha`, `fusion_msa_ic_floor`, `fusion_afdb_pack_k`, `fusion_indel_phys3d_alpha`) and final checkpoint selection (`spol2` vs. `spol5`) were selected on strictly `< 30%`-ID ProteinGym-disjoint out-of-fold development panels (`dev_v4_oof` / `dev_v5_oof`) rather than on ProteinGym v1.3 or post-2024 blind holdouts.
- **`UnifiedMdi` first-principles indel calibration (Waves 25–27)**:
  - **Bounded insertion emission log-odds**: Insertion AA emission log-odds use the exact uniform 20-AA reference `log p_ins(a) + ln(20) <= +ln(20) ≈ +2.996 nats` (fixing an earlier `log p_ins(a) - mean_b log p_ins(b)` cancellation that could yield unbounded positive bonuses when rare amino-acid probabilities approached `0`).
  - **Exact Durbin (1998) Profile-HMM Forward `log_sum_exp` register-shift marginalization (`beta = 1.0 nat^-1`), unified single-gap `delins`, and exact Potts $J_{ij}$ / Hopfield shift Hamiltonian**: Both indel free energies (`HMM + Potts/T_t + alpha_indel_phys3d * phys3d_prior`) and exact compensating substitution Hamiltonians (single-site conditional logits plus exact `M x M` pairwise $J_{ij}$/Hopfield epistasis minus exact `M x D` deletion-vs-substitution coupling removal, all `/ T_t`) are evaluated in identical calibrated physical `T = 1.0` nats, marginalized via exact Durbin (1998) semi-global Forward `log_sum_exp` ($\ln \sum_{k=1}^{K} \exp(\Delta E_{k,\text{nats}})$ at exact thermodynamic inverse temperature $\beta = 1.0\ \text{nat}^{-1}$, admitting modeled N/C terminal overhang extrusion while blocking escape into unmodeled N/C gaps, and unifying mixed `delins` into single-gap net deletions or internal net insertions with $O(\text{del\_len})$ prefix-suffix min-mismatch placement), and divided once by `sigma_cal_ref_nats` after marginalization to emit cross-gene unit-RMS z-units. `UnifiedMdi` is the sole `PVVEP07` indel scoring engine (legacy `S2` / `HybridS2` / `PurePotts` retired), while existing `.pvvep` binaries (`default_indel_mode = 2`, legacy `indel_reg_beta = 0.5`) remain cleanly loadable with zero re-export.
- **Zero auxiliary supervision (`--disable-all-aux`)**: Unlike `v6.0` (which used training-only Swiss-Prot/BioLiP2/interface auxiliary losses), `PVVEP07` (`v7.0 → v7.2.1`) was trained from scratch with **`--disable-all-aux`** (`0%` Swiss-Prot `ACT_SITE`, `0%` BioLiP2 ligand/metal, `0%` PDB interface supervision; `s3d_aux_exported = 0`, `evo_aux_exported = 0`).
- **Exact Rust ↔ PyTorch parity**: Verified `< 5.0e-5` max absolute difference (`4.29e-6`) across `h_i`, `J_ij`, `indel_hmm`, `ins_aa`, and `ΔE`.

---

## 3. Training Corpus, Balanced Splits, Evaluation Methodology & Licensing

- **Pretraining Corpus (`PVVSHD04`)**: `109,107` natural protein clusters (`87,107` 3D clusters from commercial-permissive `PDB100` `CC0-1.0` + `AFDB/SwissProt` `CC-BY-4.0`, plus `22,000` unimodal `MSA-only` clusters).
- **Balanced Component-Capped 5-Fold Split (`fold_override_v2`)**: Eliminates the Fold-0 multi-domain bridging collapse present in `v6.0` by capping connected components and balancing all 5 folds (`val_fold = 1`, `train_folds = {0, 2, 3, 4}`).
- **Unsupervised Calibration & Disjoint OOF Gating**: Neural weights (`Struct3dTowerV3`, `EvoTowerV5-1A`) and Potts temperatures (`T*_evo = 2.255`, `T*_s3d = 1.314`) used strictly unsupervised natural-sequence objectives (`val_fold_1` homolog NLL for temperatures; zero experimental DMS, `ΔΔG`, or ClinVar labels). The 11 inference-time scalar fusion/gating hyperparameters and checkpoint selection (`spol2` vs. `spol5`) were chosen on strictly `< 30%`-ID ProteinGym-disjoint out-of-fold dev panels (`dev_v4_oof` / `dev_v5_oof`) before ProteinGym v1.3 evaluation. Because ProteinGym v1.3 was evaluated across model generations `v1.0 → v7.2.1`, v1.3 numbers should be interpreted transparently as standardized developmental benchmarks, complemented by the stratified `< 30%`-ID unseen breakdown and frozen post-2024 holdout results below.
- **Licensing**:
  - `pvault` source code (`crates/`, `scripts/`): **`AGPL-3.0-or-later`** ([`LICENSE`](../LICENSE)).
  - Official pre-trained `pvault-VEP` weights (`*.pvvep`): **`CC-BY-NC-4.0`** ([`LICENSE-MODEL.md`](../LICENSE-MODEL.md)). Commercial dual licensing is available via **[support@rexceltech.com](mailto:support@rexceltech.com)**.

---

## 4. ProteinGym v1.3 4-Track Benchmark & Homology Stratification (`pvvep07_v72_fold1.pvvep`)

Evaluated across all 4 official ProteinGym v1.3 tracks using ProteinGym's official bundled MSAs and AF2 PDBs (`Standalone` mode, canonical single-model **`UnifiedMdi`**, `0` NaN, `0` errors, pure CPU):

| ProteinGym v1.3 Track | Mode | Primary Metric | Leaderboard Ref | Key Highlights |
| :--- | :--- | :---: | :---: | :--- |
| **DMS Substitutions** (`217` assays, `2.47M` variants) | Standalone (`3D+MSA`) | **Spearman `0.498`** | `#4 / 98` | Strictly zero-aux; `< 30%`-ID unseen `0.470` macro / `0.540` raw |
| **DMS Substitutions** (`217` assays, `2.47M` variants) | Pure `3D-only` (`0` MSA) | **Spearman `0.467`** | `#1 / 4` Structure | Stability `0.691`, Depth-2 multi-mutant `0.461` (`8.49 MiB` CPU) |
| **DMS Indels** (`66` assays, `287k` variants) | Standalone (`UnifiedMdi`) | **Spearman `0.453`** *(AUC `0.770`)* | `#5 / 25` | Single shared sub+indel `nats` scale; Vault `UnifiedMdi` `0.455` (`0.770` AUC) |
| **Clinical Substitutions** (`2,525` genes, `62.7k` variants) | Standalone (`MSA-only`) | **Mean Gene AUC `0.914`** | `#4 / 14` | Pooled AUC `0.895` (`+0.009` vs `v7.1`); Vault `3D+MSA` `0.915` (Pooled `0.908`, Median `0.989`) |
| **Clinical Indels** (`1,555` genes, `2.88k` variants) | Standalone (`MSA-only`, `UnifiedMdi`) | **Pooled AUC `0.863`** | `#6 / 19` | `+0.024` vs `v7.1`; Vault `3D+MSA` `UnifiedMdi` `0.876` (`+0.052` vs `v7.1`) |

### Balanced `fold_override_v2` `< 30%` SW-ID Homology Stratification (`seen >=30% SW-ID` vs. `strictly unseen <30% SW-ID`, Train Folds `{0, 2, 3, 4}`)

| Track / Mode | All (`Macro / Raw` or `Pooled / Med`) | **Strictly Unseen `< 30% ID`** |
| :--- | :---: | :---: |
| **DMS Subs — Standalone `3D+MSA`** | `0.498 / 0.518` (`217` assays) | **`0.470 / 0.540`** (`42` assays / `39` UniProts) |
| **DMS Subs — Pure `3D-only`** | `0.467 / 0.492` (`217` assays) | **`0.445 / 0.573`** (`42` assays / `39` UniProts) |
| **DMS Indels — Standalone / Vault `UnifiedMdi`** | `0.453` / `0.455` (`66` assays) | `0.292 / 0.424` (SA), **`0.351 / 0.386`** (Vault, `20` assays) |
| **Clinical Subs — Standalone `MSA` / Vault `3D+MSA`** | `0.894 / 0.984` (SA), `0.908 / 0.989` (Vault) | **`0.858 / 1.000`** (SA), **`0.889 / 1.000`** (Vault, `368` genes) |
| **Clinical Indels — Standalone `MSA` / Vault `UnifiedMdi`** | `0.863` (SA), `0.876` (Vault) | **`0.835 / 1.000`** (SA), **`0.846 / 1.000`** (Vault, `324` genes) |

### Frozen Post-2024 Blind Holdout (`v7.0` 1-Shot Verification, `0` Overlaps `>= 30%` ID to ProteinGym v1.3)
- **Post-2024 MaveDB Substitutions** (`39` assays, `70,272` variants): Mean / Median Spearman **`0.6014 / 0.6260`** (`strictly unseen < 30% ID`, `13` assays / `21,963` variants: **`0.5911 / 0.6398`**).
- **Post-2024 ClinVar Substitutions** (`34` genes, `222` variants): Mean-Gene AUROC **`0.8657`** / Pooled AUROC **`0.8020`** (`strictly unseen < 30% ID`: **`0.8673`** Pooled).

---

## 5. Release & Ablation History (`v1.0` → `v7.2.1`)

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
| **`v7.2.1 + Wave 1A`** *(Active Fold 1)* | **`PVVEP07` (`16.81 MiB`)** | Zero-retrain unsupervised `val_fold_1` homolog NLL Potts temperatures (`T*_evo=2.255, T*_s3d=1.314`) + calibrated `scale_bits()` + Rose-free MJ Table 3 / virtual-$C_\beta$ `struct_physics` + Boltzmann-weighted flank-persistence & 3D `UnifiedMdi` + `<30%` SW-ID oracle stratification | **`dms-subs` `0.498` (`#4/98`)**, pure **`3D-only` `0.467` (`#1/4` Structure, Stability `0.691`)**, **`dms-indels` SA `0.453` / Vault `0.455` (`#5/25`)**, **`clinical-subs` SA `0.914` / Vault `0.915` (`#4/14`)**, **`clinical-indels` SA `0.863` / Vault `0.876` (`#6/19`)**. |

---

## 6. Usage

```bash
# Download official pvault-VEP (PVVEP07 v7.2.1) weights (CC-BY-NC-4.0) and verify SHA-256
mkdir -p models
curl -fL -o models/pvvep07_v72_fold1.pvvep \
  https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvvep07_v72_fold1.pvvep
echo "85f45e0cd55b118d30c182135b98ead3ca66634df7569a6af2c702966bc0218d  models/pvvep07_v72_fold1.pvvep" | sha256sum -c -

# Score a ProteinGym-format DMS assay directory (zero GPU, standalone MSAs + AF2 PDBs)
pvault score-dms \
  --mode standalone \
  --track dms-subs \
  --vep-model models/pvvep07_v72_fold1.pvvep \
  --msa-dir /path/to/msa_files \
  --pdb-dir /path/to/structures \
  --reference /path/to/reference.csv \
  --assays-dir /path/to/assays \
  --out-dir /path/to/scores

# Pure 3D-only mode (orphans / de novo designs, zero MSA) — omit --msa-dir
# Pure MSA-only mode (no 3D structures) — pass --msa-only
```

For full training, distillation, and binary export instructions, see [`scripts/vep_train/README.md`](../scripts/vep_train/README.md).
