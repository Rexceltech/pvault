# `PVVEP` Model Card & Release History (`PVVEP06` Active)

`PVVEP06` (`v6.0`) is a compact (`14.70 MiB`), pure-CPU, zero-shot **Factorized Dual-Tower Potts Variant Effect Predictor** with unified substitution + indel scoring (`UnifiedMdi`) integrated natively into `pvault` (`pvault audit` and `pvault score-dms --vep-model <path.pvvep>`).

From a single deterministic forward pass on a wild-type protein, `PVVEP06` emits:

- **Zero-sum site fields** `h_i ∈ ℝ^20` (decomposed into 3D structural stability and evolutionary MSA towers)
- **Reciprocal, double-centered symmetric pairwise couplings** `J_ij ∈ ℝ^(20×20)` (exact analytic single- and multi-mutant epistasis `ΔE` for arbitrary mutation depths `D1 … D5+`)
- **Unified neural substitution + indel scoring (`UnifiedMdi`)**: Jointly calibrated Potts WT margin + affine Durbin Profile-HMM (`M/D/I` vs. WT-Match transitions) + 20-AA insertion profile + zero-allocation Boltzmann register-shift marginalization, placing substitutions, multi-mutants, deletions, insertions, and truncations on a **single comparable `nats` scale**

All inference executes in pure safe Rust (`#![forbid(unsafe_code)]`) over zero-copy `mmap`-backed 64-byte-aligned BLIS panels (`< 1 ms` model load, `~270 ms` for `L = 256` / `~430–450 ms` for `L = 393` on 1 AVX2 CPU core — zero GPU, zero PyTorch, and zero ONNX runtime required).

---

## 1. Official Pre-Trained Checkpoint & Checksums

| Artifact | Size | Precision | SHA-256 | License |
| :--- | ---: | :---: | :--- | :--- |
| **`pvvep06_v60_fold1.pvvep`** | `15,412,160 B` (`14.70 MiB`) | Pure `f32` | `ed47b5533c12dae67db2d00a7c73a27032e0ee488a4eb052059c816f7852c79c` | [`CC-BY-NC-4.0`](../LICENSE-MODEL.md) |

- **Primary Download (Hugging Face)**: <https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvvep06_v60_fold1.pvvep>
- **Mirror (GitHub Releases)**: <https://github.com/Rexceltech/pvault/releases>

---

## 2. Architecture & Zero-Leakage Feature Contract

`PVVEP06` factorizes structural and evolutionary evidence into **two strictly orthogonal towers** fused at the energy level (`C3dGatedAdditiveCons` + hierarchical 3-pillar evolutionary skip), eliminating early-fusion modal cancellation and preserving pure 3D accuracy on orphan/de novo proteins:

| Component | `Struct3dTowerV3` (3D Structure Tower) | `EvoTowerV4` (Evolutionary MSA Tower) |
| :--- | :--- | :--- |
| **Backbone** | 4 Edge-Gated MPNN layers, `d = 128`, `msg_dim = 256`, `k = 32` spatial kNN | 3 Edge-Gated MPNN layers, `d = 128`, `msg_dim = 256`, `k = 24` (`12` local + `12` APC-MI) |
| **Weight Footprint (`fp32`)** | `8.49 MiB` (`2.23M` params; fits `16 MiB` L3 cache) | `6.21 MiB` (`1.57M` params; `14.70 MiB` combined) |
| **Node Inputs** | `80`-dim: `N, Cα, C, O` + Dauparas virtual `Cβ` kinematics, `DSSP`, `State3Di-v2`, `HSE_up/down`, cofactor pocket bits, 3D closure geometry, and `+4D` sequence-free Gaussian Network Model (`GNM`) spectral mechanics (`MSF`, `fast_stiffness`) | `238`-dim: 5-shell Hellinger MSA profiles, clade jump/depth features, discrete-`Γ4` reversible CTMC skip, Boltzmann temperature tracks, gap-persistence indel statistics, and shrunk `GaussDCA` coupling summary |
| **Edge Inputs** | 25 atom-pair × 16 Gaussian RBFs (`[2.0, 22.0] Å`), local `SE(3)` frames, relative sequence separation | Local sequence offsets, damped `MI_APC` coevolutionary edges, and optional shrunk `GaussDCA` reciprocal blocks |
| **Analytical Physics / Evo Skips** | Deterministic pure-physics side-chain `ΔΔG` skip (`α_phys = 0.25`, `0 B` weights) | Hierarchical 3-pillar pure-Rust `GEMME` skip (`α_max = 0.55`, `N_eff,mid = 32.0`, gap power `0.5`) |
| **Indel Scoring (`default_indel_mode = 2`)** | Unified neural `UnifiedMdi` (unsaturated zero-sum Potts WT margin + exact `M/D/I` vs. WT-Match transition log-odds + Boltzmann register-shift LME; zero off-scale analytical bolt-ons) | |
| **Supported Regimes** | `3D+MSA` (dual-tower), `3D-only` (orphans / de novo), `MSA-only` (unmodeled / disordered chains), giant chains (`L > 2048` coherent windowing) | |

### Feature Isolation & Auxiliary Supervision Disclosure
- **Strict modality isolation**: Zero wild-type amino-acid inputs in `Struct3dTowerV3` and zero 3D coordinate inputs in `EvoTowerV4` (`0.0` cross-tower feature leakage).
- **Zero experimental fitness / clinical labels**: Zero crystallographic B-factors in inference inputs, zero external neural pLM embeddings, and **zero supervised experimental DMS fitness, `ΔΔG`, or ClinVar pathogenicity labels** during pretraining.
- **Training-only auxiliary supervision (`v6.0` disclosure)**: While exported `.pvvep` files strip all auxiliary heads (`aux_heads_exported = 0`), `pvvep06_v60_fold1` pretraining included auxiliary losses for curated functional sites (`w_aux_func_sites = 0.15` from Swiss-Prot `ACT_SITE`/`BINDING` and BioLiP2 ligand/metal masks), bioassembly interfaces (`w_aux_interface = 0.10`), and privileged 3D/dynamics/physics targets whose gradients updated the shared MPNN trunks. A strictly self-supervised `--disable-all-aux` retrain (`PVVEP07`) is planned prior to official ProteinGym leaderboard submission.

---

## 3. Training Corpus, Evaluation Methodology & Licensing

- **Pretraining Corpus (`PVVSHD04`)**: `109,107` natural protein clusters (`87,107` 3D clusters from commercial-permissive `PDB100` `CC0-1.0` + `AFDB/SwissProt` `CC-BY-4.0`, plus `22,000` unimodal `MSA-only` clusters).
- **Fold-Split Imbalance Disclosure (`v6.0`)**: In `PVVSHD04`, transitive multi-domain bridging across non-hub Pfam/CATH families collapsed `37,466` clusters into a single connected component assigned to Fold `0` (`41,866` clusters = `38.4%` of corpus vs. `16,810–16,811` in Folds `1–4`). Because `pvvep06_v60_fold1` trained on Folds `{0, 2, 3, 4}` (`92,296` clusters = `84.6%`), a large fraction of ProteinGym / ClinVar proteins and `dev_v3` S669/ClinVar-50 tuning proteins fell inside the pretraining folds (see stratified `seen` vs. `<30%`-ID `unseen` audit below).
- **Benchmark Interpretation**: Checkpoint selection and header fusion parameters were calibrated on the `< 30%`-ID-from-ProteinGym `dev_v3` suite (`436` entries, `193,877` variants, max pairwise identity `0.2997 < 0.30` to all `3,577` ProteinGym v1.3 sequences). However, because ProteinGym v1.3 was evaluated iteratively across model generations `v1.0 → v6.0`, the v1.3 numbers below should be interpreted as **developmental benchmark evaluations**, not a single untouched blind test.
- **Licensing**:
  - `pvault` source code (`crates/`, `scripts/`): **`AGPL-3.0-or-later`** ([`LICENSE`](../LICENSE)).
  - Official pre-trained `PVVEP` weights (`*.pvvep`): **`CC-BY-NC-4.0`** ([`LICENSE-MODEL.md`](../LICENSE-MODEL.md)). Commercial dual licensing is available via **[support@rexceltech.com](mailto:support@rexceltech.com)**.

---

## 4. ProteinGym v1.3 4-Track Benchmark & Homology Stratification (`pvvep06_v60_fold1.pvvep`)

Evaluated across all 4 official ProteinGym v1.3 tracks (`0` NaN, `0` fallbacks, pure CPU):

| ProteinGym v1.3 Track | Mode | Primary Metric | Leaderboard Ref | Key Highlights |
| :--- | :--- | :---: | :---: | :--- |
| **DMS Substitutions** (`217` assays, `2.47M` variants) | Standalone (`3D+MSA`) | **Spearman `0.497`** | `#5 / 98` | Top-10% Recall `0.250`, NDCG `0.791`, AUC `0.771` (`37.0 s` CPU) |
| **DMS Substitutions** (`217` assays, `2.47M` variants) | Pure `3D-only` (`0` MSA) | **Spearman `0.469`** | `#1 / 4` Structure | Stability `0.674`, Depth-2 multi-mutant `0.438`, AUC `0.755` (`13.6 s` CPU, `8.49 MiB`) |
| **DMS Indels** (`66` assays, `287k` variants) | Vault (`UnifiedMdi`) | **Spearman `0.469`** | `#2 / 25` | Single shared sub+indel scale; beats `HybridS2` on Activity (`0.499`), Expression (`0.446`), Organismal Fitness (`0.465`), and Low-MSA (`0.406`) |
| **DMS Indels** (`66` assays, `287k` variants) | Standalone (`UnifiedMdi` / `Hybrid`) | **Spearman `0.457`** / `0.472` | `#5 / 25` (`#2/25` Hybrid) | Activity `0.501`, Expression `0.448`, Organismal Fitness `0.470` |
| **Clinical Substitutions** (`2,525` genes, `62.7k` variants) | Live Vault / Standalone | **AUC `0.914` / `0.912`** | `#4 / 14` / `#5 / 14` | Per-gene median AUC `0.989` (Vault) / `0.985` (Standalone) |
| **Clinical Indels** (`1,555` genes, `2.88k` variants) | Standalone MSA-only / Vault (`UnifiedMdi`) | **AUC `0.900` / `0.892`** | `#5 / 19` | `+0.008` jump on 100%-MSA-covered Standalone (`0.892 → 0.900`) and `+0.0459` on `dev_v3` Clinical Indels (`0.9299`) |

*(Vault `3D+MSA` DMS Substitutions = `0.491` `#6/98`; Standalone `MSA-only` = `0.439`; CFTR `F508del` `-18.82` lands within `0.27` bits of pathogenic missense `G551D` `-19.10` on the unified scale.)*

### Homology & Auxiliary-Site Stratification (`seen >=30% ID` vs. `strictly unseen <30% ID` to Train Folds `{0, 2, 3, 4}`)

Exact 4-mer + Smith-Waterman sequence-identity stratification of all `3,577` unique ProteinGym v1.3 / ClinVar sequences against the `92,296` `PVVSHD04` training-fold clusters:

| Track / Mode | All | Seen `>=30% ID` (All) | Seen `+ Pos Func Aux` | Seen `+ No Func Aux` | **Strictly Unseen `<30% ID`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DMS Subs — Standalone `3D+MSA`** *(Nested Macro)* | `0.497` (`217`) | `0.500` (`185`) | `0.538` (`103`) | `0.382` (`82`) | **`0.498`** (`32`; raw `0.540`) |
| **DMS Subs — Stability `3D-only`** *(UniProt mean)* | `0.674` (`66`) | `0.670` (`47`) | `0.682` (`5`) | `0.668` (`42`) | **`0.687`** (`19`) |
| **DMS Indels — Vault `UnifiedMdi`** *(Nested Macro)* | `0.469` (`66`) | `0.471` (`48`) | `0.476` (`11`) | `0.393` (`37`) | **`0.461`** (`18`) |
| **Clinical Subs — Vault `3D+MSA`** *(Pooled AUC)* | `0.913` (`2,525`) | `0.913` (`2,232`) | `0.915` (`1,311`) | `0.916` (`921`) | **`0.914`** (`293` genes, `6,299` vars) |
| **Clinical Indels — Vault `3D+MSA`** *(Pooled AUC)* | `0.892` (`1,555`) | `0.896` (`1,267`) | `0.898` (`663`) | `0.899` (`604`) | **`0.870`** (`288` genes, `415` vars) |

*Key takeaway*: Generalization to `<30%`-ID novel families is essentially flat on DMS Substitutions (`0.498` vs. `0.500`), pure 3D-only Stability (`0.687` vs. `0.670`), DMS Indels (`0.461` vs. `0.471`), and Clinical Substitutions (`0.914` vs. `0.913`, with zero lift from `pos_func` aux: `0.915` vs. `0.916`). On DMS Activity (`seen+pos_func 0.527` vs. `seen+no_func 0.362` / `unseen 0.422`), both natural active-site assay sharpness and potential `w_aux_func_sites` influence co-occur, motivating a clean `--disable-all-aux` `PVVEP07` retrain.

---

## 5. Release & Ablation History (`v1.0` → `v6.0`)

We maintain a transparent record of model generations — including both breakthroughs and diagnosed training-objective failure modes — to support full scientific reproducibility.

| Version | Format / Size | Architecture & Training Highlights | ProteinGym v1.3 Developmental Summary |
| :--- | :---: | :--- | :--- |
| **`v1.0`** *(Fold 1)* | `PVVEP01` (`8.51 MiB`) | Single early-fusion MPNN (`d=128`, 4L), uniform `w_potts_wt = 1.0` | Validated end-to-end Rust↔PyTorch parity (`< 1.6e-5`); exposed WT over-sharpening on high-depth MSAs. |
| **`v1.1`** *(Fold 1)* | `PVVEP01` (`8.51 MiB`) | `w_potts_wt_with_msa = 0.25`, `25%` MSA col mask, `50%` shell-0 drop | Pure `3D-only` hit `#1 / 4` Structure (`0.448`, Stability `0.604`); diagnosed unmasked `deep_msa_kl` identity-copy shortcut. |
| **`v1.2`** *(Fold 1)* | `PVVEP01` (`8.51 MiB`) | Masked-only `deep_msa_kl`/`indel_bce`, `0.15 Å` jitter, giant-chain `L > 2048` 3D projection | Fixed high-MSA inversion (`3D+MSA 0.441`, DMS Indels `0.418`, Clinical Subs `0.895`); diagnosed `-0.090` early-fusion Stability suppression. |
| **`v2.0`** *(Fold 1)* | `PVVEP02` (`14.7 MiB`) | First factorized dual-tower split (`Struct3dTowerV2` + orthogonal `EvoTowerV2`) | Eliminated `-E_3d` cancellation (`3D-only 0.450`, `3D+MSA 0.462`, Clinical Indels `0.890`). |
| **`v3.1`** *(Fold 1)* | `PVVEP03` (`14.91 MiB`) | `EvoTowerV3.1` (reversible CTMC skip + 7 training-only priv-3D aux heads) + `C3dGatedAdditiveCons` + GEMME fusion | Jumped `dms-subs` SA to `0.486` (`#7/98`), Clinical Subs Vault `0.916` (`#4/14`), Clinical Indels Vault `0.907` (`#5/19`). |
| **`v4.0`** *(Fold 1)* | `PVVEP04` (`14.70 MiB`) | `EvoTowerV4` (`+GaussDCA`, `0%` GEMME clean-room) + `S2` thermodynamic Potts/HMM indels | Massive indel leap: `dms-indels` `S2+hybrid 0.474` (`#2/25`), `clinical-indels` SA `0.879` (`+0.067` vs `v3.1`); clean-room `0%`-GEMME subs `0.477`. |
| **`v5.0`** *(Fold 1)* | `PVVEP05` (`14.70 MiB`) | `Struct3dTowerV3` (`+4D` GNM, `σ ∈ [0.05, 0.20] Å` jitter, `87,107` 3D clusters, `0 B` `Phys ΔΔG` skip) + `EvoTowerV4` + hierarchical 3-pillar GEMME skip + `HybridS2` indels | Top-5 across all 4 tracks: `dms-subs` `0.497` (`#5/98`), pure `3D-only` `0.467` (`#1/4` Structure, Stability `0.676`), `dms-indels` `0.472` (`#2/25`), `clinical-subs` `0.914` (`#4/14`), `clinical-indels` `0.925` (`#3/19`). |
| **`v6.0`** *(Active Fold 1)* | **`PVVEP06` (`14.70 MiB`)** | **`UnifiedMdi`** shared sub+indel `nats` scale (unsaturated zero-sum Potts WT margin, exact `M/D/I` vs. WT-Match HMM log-odds, Boltzmann register-shift LME, Bayesian Laplace `indel_hmm` warm-start on `Struct3dTowerV3`) + per-event multi-edit audit decomposition | **`dms-subs` `0.497` (`#5/98`, `#1` Top-10% `0.250`)**, pure **`3D-only` `0.469` (`+0.002`, `#1/4` Structure, Depth-2 `0.438`)**, **`dms-indels` Vault `0.469` (`#2/25`)** on a single shared sub+indel scale, **`clinical-subs` `0.914` (`#4/14`)**, **`clinical-indels` SA `0.900` (`+0.008`, `#5/19`)**. |

---

## 6. Usage

```bash
# Download official PVVEP06 weights (CC-BY-NC-4.0) and verify SHA-256
mkdir -p models
curl -fL -o models/pvvep06_v60_fold1.pvvep \
  https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvvep06_v60_fold1.pvvep
echo "ed47b5533c12dae67db2d00a7c73a27032e0ee488a4eb052059c816f7852c79c  models/pvvep06_v60_fold1.pvvep" | sha256sum -c -

# Score a ProteinGym-format DMS assay directory (zero GPU, standalone MSAs + AF2 PDBs)
pvault score-dms \
  --mode standalone \
  --track dms-subs \
  --vep-model models/pvvep06_v60_fold1.pvvep \
  --msa-dir /path/to/msa_files \
  --pdb-dir /path/to/structures \
  --reference /path/to/reference.csv \
  --assays-dir /path/to/assays \
  --out-dir /path/to/scores

# Pure 3D-only mode (orphans / de novo designs, zero MSA) — omit --msa-dir
# Pure MSA-only mode (no 3D structures) — pass --msa-only
```

For full training, distillation, and binary export instructions, see [`scripts/vep_train/README.md`](../scripts/vep_train/README.md).
