# `PVVEP05` Model Card & Release History

`PVVEP05` (`v5.0`) is a compact (`14.70 MiB`), pure-CPU, zero-shot **Factorized Dual-Tower Potts Variant Effect Predictor** integrated natively into `pvault` (`pvault audit` and `pvault score-dms --vep-model <path.pvvep>`).

From a single deterministic forward pass on a wild-type protein, `PVVEP05` emits:

- **Zero-sum site fields** $h_i \in \mathbb{R}^{20}$ (decomposed into 3D structural stability and evolutionary MSA towers)
- **Reciprocal, double-centered symmetric pairwise couplings** $J_{ij} \in \mathbb{R}^{20 \times 20}$ (exact analytic single- and multi-mutant epistasis $\Delta E$ for arbitrary mutation depths $D_1 \dots D_{5+}$)
- **Thermodynamic `HybridS2` indel parameters** (affine Durbin Profile-HMM + 20-AA insertion profile fused with single-pass empirical MSA gap-HMM for deletions, insertions, truncations, and loop edits)

All inference executes in pure safe Rust (`#![forbid(unsafe_code)]`) over zero-copy `mmap`-backed 64-byte-aligned BLIS panels (`< 1 ms` model load, `~270 ms` for `L = 256` / `~430–450 ms` for `L = 393` on 1 AVX2 CPU core — zero GPU, zero PyTorch, and zero ONNX runtime required).

---

## 1. Official Pre-Trained Checkpoint & Checksums

| Artifact | Size | Precision | SHA-256 | License |
| :--- | ---: | :---: | :--- | :--- |
| **`pvvep05_v50_fold1.pvvep`** | `15,412,160 B` (`14.70 MiB`) | Pure `f32` | `024b6fc5fa8b0e238c3d395703270ba77575536f4c20264c368a28ca3da1e0c9` | [`CC-BY-NC-4.0`](../LICENSE-MODEL.md) |

- **Primary Download (Hugging Face)**: <https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvvep05_v50_fold1.pvvep>
- **Mirror (GitHub Releases)**: <https://github.com/Rexceltech/pvault/releases>

---

## 2. Architecture & Zero-Leakage Feature Contract

`PVVEP05` factorizes structural and evolutionary evidence into **two strictly orthogonal towers** fused at the energy level (`C3dGatedAdditiveCons` + hierarchical 3-pillar evolutionary skip), eliminating early-fusion modal cancellation and preserving pure 3D accuracy on orphan/de novo proteins:

| Component | `Struct3dTowerV3` (3D Structure Tower) | `EvoTowerV4` (Evolutionary MSA Tower) |
| :--- | :--- | :--- |
| **Backbone** | 4 Edge-Gated MPNN layers, `d = 128`, `msg_dim = 256`, `k = 32` spatial kNN | 3 Edge-Gated MPNN layers, `d = 128`, `msg_dim = 256`, `k = 24` (`12` local + `12` APC-MI) |
| **Weight Footprint (`fp32`)** | `8.49 MiB` (`2.23M` params; fits `16 MiB` L3 cache) | `6.21 MiB` (`1.57M` params; `14.70 MiB` combined) |
| **Node Inputs** | `80`-dim: `N, Cα, C, O` + Dauparas virtual $C_\beta$ kinematics, `DSSP`, `State3Di-v2`, `HSE_up/down`, cofactor pocket bits, 3D closure geometry, and `+4D` sequence-free Gaussian Network Model (`GNM`) spectral mechanics (`MSF`, `fast_stiffness`) | `238`-dim: 5-shell Hellinger MSA profiles, clade jump/depth features, discrete-$\Gamma_4$ reversible CTMC skip, Boltzmann temperature tracks, TKF91 indel statistics, and shrunk `GaussDCA` coupling summary |
| **Edge Inputs** | 25 atom-pair × 16 Gaussian RBFs (`[2.0, 22.0] Å`), local `SE(3)` frames, relative sequence separation | Local sequence offsets, damped $\text{MI}_{\text{APC}}$ coevolutionary edges, and optional shrunk `GaussDCA` reciprocal blocks |
| **Analytical Physics / Evo Skips** | Deterministic pure-physics side-chain $\Delta\Delta G$ skip ($\alpha_{\text{phys}} = 0.25$, `0 B` weights) | Hierarchical 3-pillar pure-Rust `GEMME` skip ($\alpha_{\max} = 0.55$, $N_{\text{eff},\text{mid}} = 32.0$, gap power $0.5$) |
| **Supported Regimes** | `3D+MSA` (dual-tower), `3D-only` (orphans / de novo), `MSA-only` (unmodeled / disordered chains), giant chains (`L > 2048` coherent windowing) | |

### Strict Zero-Leakage Guarantee
- **Zero wild-type amino-acid leakage** in `Struct3dTowerV3` node inputs and **zero 3D inputs** in `EvoTowerV4` (`0.0` cross-tower gradient contamination).
- **Zero crystallographic B-factors**, **zero external neural pLM embeddings**, and **zero supervised experimental fitness, $\Delta\Delta G$, or clinical pathogenicity labels** during pretraining.
- **Training-only auxiliary heads (`aux_heads_exported = 0`)**: Auxiliary physics $\Delta\Delta G$ and privileged 3D heads are stripped prior to `.pvvep` export.

---

## 3. Training Corpus, Zero-Shot Methodology & Licensing

- **Self-Supervised Corpus (`PVVSHD04`)**: `109,107` natural protein clusters (`87,107` 3D clusters from commercial-permissive `PDB100` `CC0-1.0` + `AFDB/SwissProt` `CC-BY-4.0`, plus unimodal `MSA-only` and `orphan-3D` strata) partitioned into 5 cross-validation folds by 30%-sequence-identity connected components.
- **Zero-Shot Scientific Firewall**: Strictly **100% zero-shot**. All checkpoint selection and fusion calibration are gated exclusively on an independent `< 30%`-ID disjoint development suite (`436` entries, `193,877` variants, maximum pairwise identity `0.2997 < 0.30` to all 3,577 ProteinGym v1.3 sequences).
- **Licensing**:
  - `pvault` source code (`crates/`, `scripts/`): **`AGPL-3.0-or-later`** ([`LICENSE`](../LICENSE)).
  - Official pre-trained `PVVEP05` weights (`*.pvvep`): **`CC-BY-NC-4.0`** ([`LICENSE-MODEL.md`](../LICENSE-MODEL.md)). Commercial dual licensing is available via **[support@rexceltech.com](mailto:support@rexceltech.com)**.

---

## 4. Blind 4-Track ProteinGym v1.3 Benchmark Summary (`pvvep05_v50_fold1.pvvep`)

Evaluated once blind across all 4 official ProteinGym v1.3 zero-shot tracks (`0` NaN, `0` fallbacks, pure CPU):

| ProteinGym v1.3 Track | Mode | Primary Metric | Official Rank | Key Highlights |
| :--- | :--- | :---: | :---: | :--- |
| **DMS Substitutions** (`217` assays, `2.47M` variants) | Standalone (`3D+MSA`) | **Spearman `0.497`** | **#5 / 98** | **#1 / 98** Top-10% Recall (`0.249`), **#2 / 98** NDCG (`0.791`), AUC `0.771` (`37.0 s` CPU) |
| **DMS Substitutions** (`217` assays, `2.47M` variants) | Pure `3D-only` (`0` MSA) | **Spearman `0.467`** | **#1 / 4 Structure** | **#1 / 98 all-time Stability (`0.676`)**, Depth-2 multi-mutant `0.434` (`13.6 s` CPU, `8.49 MiB`) |
| **DMS Indels** (`66` assays, `287k` variants) | Standalone (`HybridS2`) | **Spearman `0.472`** | **#2 / 25** | **#1 / 25** Top-10% Recall (`0.315`), AUC `0.784` (#2), MCC `0.383` (#2) |
| **Clinical Substitutions** (`2,525` genes, `62.7k` variants) | Live Vault / Standalone | **AUC `0.914` / `0.912`** | **#4 / 14** / **#5 / 14** | Per-gene median AUC `0.989` (Vault) / `0.985` (Standalone) |
| **Clinical Indels** (`1,555` genes, `2.88k` variants) | Live Vault / Standalone | **AUC `0.925` / `0.892`** | **#3 / 19** / **#5 / 19** | Beats `RITA L` (`0.922`) & `RITA XL` (`0.916`) on Vault; ties `RITA M` (`0.892`) Standalone |

*(Vault `3D+MSA` DMS Substitutions = `0.491` `#6/98`; Standalone `MSA-only` = `0.439`; Vault `HybridS2` DMS Indels = `0.472` `#2/25`.)*

---

## 5. Release & Ablation History (`v1.0` → `v5.0`)

We maintain a transparent record of model generations — including both breakthroughs and diagnosed training-objective failure modes — to support full scientific reproducibility.

| Version | Format / Size | Architecture & Training Highlights | Verified Blind ProteinGym v1.3 Summary |
| :--- | :---: | :--- | :--- |
| **`v1.0`** *(Fold 1)* | `PVVEP01` (`8.51 MiB`) | Single early-fusion MPNN (`d=128`, 4L), uniform `w_potts_wt = 1.0` | Validated end-to-end Rust↔PyTorch parity (`< 1.6e-5`); exposed WT over-sharpening on high-depth MSAs. |
| **`v1.1`** *(Fold 1)* | `PVVEP01` (`8.51 MiB`) | `w_potts_wt_with_msa = 0.25`, `25%` MSA col mask, `50%` shell-0 drop | Pure `3D-only` hit `#1 / 4` Structure (`0.448`, Stability `0.604`); diagnosed unmasked `deep_msa_kl` identity-copy shortcut. |
| **`v1.2`** *(Fold 1)* | `PVVEP01` (`8.51 MiB`) | Masked-only `deep_msa_kl`/`indel_bce`, `0.15 Å` jitter, giant-chain `L > 2048` 3D projection | Fixed high-MSA inversion (`3D+MSA 0.441`, DMS Indels `0.418`, Clinical Subs `0.895`); diagnosed `-0.090` early-fusion Stability suppression. |
| **`v2.0`** *(Fold 1)* | `PVVEP02` (`14.7 MiB`) | First factorized dual-tower split (`Struct3dTowerV2` + orthogonal `EvoTowerV2`) | Eliminated `-E_3d` cancellation (`3D-only 0.450`, `3D+MSA 0.462`, Clinical Indels `0.890`). |
| **`v3.1`** *(Fold 1)* | `PVVEP03` (`14.91 MiB`) | `EvoTowerV3.1` (reversible CTMC skip + 7 training-only priv-3D aux heads) + `C3dGatedAdditiveCons` + GEMME fusion | Jumped `dms-subs` SA to `0.486` (`#7/98`), Clinical Subs Vault `0.916` (`#4/14`), Clinical Indels Vault `0.907` (`#5/19`). |
| **`v4.0`** *(Fold 1)* | `PVVEP04` (`14.70 MiB`) | `EvoTowerV4` (`+GaussDCA`, `0%` GEMME clean-room) + `S2` thermodynamic Potts/HMM indels | Massive indel leap: `dms-indels` `S2+hybrid 0.474` (`#2/25`), `clinical-indels` SA `0.879` (`+0.067` vs `v3.1`); clean-room `0%`-GEMME subs `0.477`. |
| **`v5.0`** *(Promoted Fold 1)* | **`PVVEP05` (`14.70 MiB`)** | **`Struct3dTowerV3`** (`+4D` GNM, `σ ∈ [0.05, 0.20] Å` jitter, `87,107` 3D clusters, `0 B` `Phys ΔΔG` skip) + **`EvoTowerV4`** + hierarchical 3-pillar GEMME skip + **`HybridS2`** default indels | **Top-5 across all 4 tracks**: `dms-subs` **`0.497` (`#5/98`, `#1` Top-10%)**, pure `3D-only` **`0.467` (`#1/4` Structure, `#1/98` Stability `0.676`!)**, `dms-indels` **`0.472` (`#2/25`)**, `clinical-subs` **`0.914` (`#4/14`)**, `clinical-indels` **`0.925` (`#3/19`)**. |

---

## 6. Usage

```bash
# Download official PVVEP05 weights (CC-BY-NC-4.0) and verify SHA-256
mkdir -p models
curl -fL -o models/pvvep05_v50_fold1.pvvep \
  https://huggingface.co/Rexceltech/pvault-models/resolve/main/pvvep05_v50_fold1.pvvep
echo "024b6fc5fa8b0e238c3d395703270ba77575536f4c20264c368a28ca3da1e0c9  models/pvvep05_v50_fold1.pvvep" | sha256sum -c -

# Score a ProteinGym-format DMS assay directory (zero GPU, standalone MSAs + AF2 PDBs)
pvault score-dms \
  --mode standalone \
  --track dms-subs \
  --vep-model models/pvvep05_v50_fold1.pvvep \
  --msa-dir /path/to/msa_files \
  --pdb-dir /path/to/structures \
  --reference /path/to/reference.csv \
  --assays-dir /path/to/assays \
  --out-dir /path/to/scores

# Pure 3D-only mode (orphans / de novo designs, zero MSA) — omit --msa-dir
# Pure MSA-only mode (no 3D structures) — pass --msa-only
```

For full training, distillation, and binary export instructions, see [`scripts/vep_train/README.md`](../scripts/vep_train/README.md).
