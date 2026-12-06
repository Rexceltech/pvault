# `PVVEP01` Model Card & Release History

`PVVEP01` is a compact, pure-CPU, zero-shot **Multimodal Potts Variant Effect Predictor** integrated natively into `pvault` (`pvault score-dms --vep-model <path.pvvep>`). From a single deterministic forward pass on a wild-type protein, `PVVEP01` emits:

- Zero-sum site fields $h_i \in \mathbb{R}^{20}$
- Reciprocal, double-centered symmetric pairwise couplings $J_{ij} \in \mathbb{R}^{20 \times 20}$ (exact analytic single- and multi-mutant epistasis $\Delta E$ for arbitrary mutation depths $D_1 \dots D_{5+}$)
- Native per-residue deletion/insertion logits $z_i^{\text{indel}} \in \mathbb{R}^2$

All inference runs in pure safe Rust (`#![forbid(unsafe_code)]`) over zero-copy `mmap`-backed 64-byte-aligned BLIS panels (`< 5 µs` model load, zero GPU or Python runtime required).

---

## 1. Architecture & Input Modalities

| Property | `d=128` Single Fold (`K=1`) | Distilled Flagship (`d=160`, `K=1`) | 5-Fold Ensemble (`d=128`, `K=5`) |
|---|---:|---:|---:|
| **Parameters (`fp32`)** | `2.23M` | `~3.41M` | `11.15M` |
| **Binary Size (`.pvvep`)** | `8.51 MiB` | `13.01 MiB` | `42.53 MiB` |
| **Layers / Graph** | 4 Edge-Gated MPNN layers, $k=32$ dual graph | 4 Edge-Gated MPNN layers, $k=32$ dual graph | 5× linear Potts parameter average |
| **L3 Cache Fit** | Fits `16 MiB` desktop L3 | Fits `16 MiB` desktop L3 & `36 MiB` server SLC | DRAM-backed |
| **Supported Regimes** | `3D+MSA`, `3D-only` (orphans), `MSA-only` | `3D+MSA`, `3D-only` (orphans), `MSA-only` | `3D+MSA`, `3D-only`, `MSA-only` |

### Zero-Leakage Feature Contract
- **3D Geometry**: Exact `fp32` backbone kinematics (`N, Cα, C, O`, Dauparas virtual $C_\beta$, 25 atom-pair × 16 Gaussian RBFs `[2.0, 22.0] Å`, local `SE(3)` frames, `DSSP`, `State3Di-v2` structural tokens, `HSE_up/down`).
- **Phylogenetic MSA**: Ekeberg-weighted 3-shell amino-acid profiles (`>70%`, `40–70%`, `<40%` sequence identity), evolutionary trace scalars (`t_jet`, `branch_rate`), gap/insertion statistics, and top-32 $\text{MI}_{\text{APC}}$ coevolutionary edges.
- **Strictly Excluded**: Zero wild-type amino-acid identity in node inputs, zero crystallographic B-factors, zero external VEP model outputs (`GEMME` / `ProteinMPNN` are never run as inputs), and zero mutation/DMS/$\Delta\Delta G$/ClinVar labels during training.

---

## 2. Training Corpus, Zero-Shot Methodology & Licensing

- **Self-Supervised Corpus**: `109,107` natural protein clusters (`PDB100`, `AFDB/SwissProt`, and unimodal `MSA-only` / `orphan-3D` strata) partitioned into 5 cross-validation folds by 30%-sequence-identity connected components.
- **Zero-Shot Classification**: Strictly **100% zero-shot**. No experimental fitness assays (DMS), stability measurements ($\Delta\Delta G$), or clinical pathogenicity annotations (ClinVar) are used in pretraining.
- **Disjoint Development Validation**: Architecture and objective ablations are gated on an independent non-ProteinGym mutation development panel (`0.0%` sequence overlap with ProteinGym v1.3, `< 30%` maximum pairwise sequence identity to all 3,577 ProteinGym sequences).
- **Licensing**:
  - `pvault` source code (`crates/`, `scripts/`): **`AGPL-3.0-or-later`** ([`LICENSE`](../LICENSE)).
  - Official pre-trained `PVVEP01` weights (`*.pvvep`): **`CC-BY-NC-4.0`** ([`LICENSE-MODEL.md`](../LICENSE-MODEL.md)). Commercial dual licensing is available via **[support@rexceltech.com](mailto:support@rexceltech.com)**.

---

## 3. Release & Ablation History

We maintain a transparent record of model generations — including both breakthroughs and diagnosed training-objective failure modes — to support full scientific reproducibility.

| Version | Configuration | Status | Key Findings & Verified Benchmark Highlights |
|---|---|---|---|
| **`v1.0`** *(Fold 1 ablation)* | `d=128`, 4L (`2.23M`, `8.51 MiB`), uniform `w_potts_wt = 1.0`, selected on `dual_wt_nll` | Superseded | Validated end-to-end training, 3-regime monotonicity (`46/46` full evals), and `< 1.6e-5` PyTorch-vs-NumPy/Rust parity. Exposed WT over-sharpening (`wt_ppl = 1.32`) on MSA-active regimes. |
| **`v1.1`** *(Fold 1 ablation)* | `d=128`, 4L (`2.23M`, `8.51 MiB`), `w_potts_wt_with_msa = 0.25`, `25%` MSA col mask, `50%` shell-0 drop, selected on `homolog_plus_kl` | Experimental (`3D-only` SOTA; `3D+MSA`/Indels superseded by `v1.2`) | **Breakthrough in pure `3D-only` (zero MSA)**: On blind ProteinGym v1.3 DMS Substitutions (217 assays, `2.47M` variants, **`10.0 s` CPU**), single-fold `v1.1` `3D-only` ranked **`#1 / 4` official Structure models across all 5 metrics** (`Spearman = 0.448`, beating `142M ESM-IF1` `0.422` & `ProteinMPNN` `0.257`; `Stability = 0.604`; `Depth-2 = 0.353`; `Top-10% Recall = 0.229`, `#14 / 98` overall). **Diagnosed Failure Mode**: Unmasked same-tier `deep_msa_kl` and `indel_bce` losses created an input-to-target identity-copy shortcut on high-depth MSAs, causing `3D+MSA` (`0.395`) and `DMS Indels` (`0.255`) to underperform the `3D-only` backbone. |
| **`v1.2`** *(Fold 1 ablation)* | `d=128`, 4L (`2.23M`, `8.51 MiB`), masked-only `deep_msa_kl`/`indel_bce`, `w_potts_wt_with_msa = 0.0`, `ExcludeAnchor` shell-0, `0.15 Å` jitter, `0.08` WT label smoothing, $\lambda_J = 20 \lambda_h$, giant-chain coherent 3D projection (`L > 2048`), `--vep-indel-mode hybrid` | Complete (`K=1` audited; superseded for multi-fold scaling by `v2.0` Dual-Tower) | Eliminated the High-MSA depth inversion (`High MSA` `0.392 -> 0.485`), Mode-B Vault MSA collapse (`+0.090` DMS Subs, `+0.133` Clinical Subs, `+0.198..+0.311` Indels), and `BRCA2` giant-chain 3D fallbacks (`217/217` with 3D, `0` fallbacks; `BRCA2` `3D-only` `0.205 -> 0.514`). Blind 4-track ProteinGym v1.3 (`K=1`): `dms-subs` `3D-only = 0.445` (`#1/4` Structure, `#11/98` Top-10% Recall `0.230`, `11.2 s`), `3D+MSA = 0.441` (`+0.046`, Activity `0.457`, Fitness `0.430`, Depth 3/4 `0.365/0.350`); `dms-indels` `3D+MSA = 0.418` (`#13/25`, `#6/25` Top-10% Recall `0.280`, `+0.163` vs `v1.1`, `+0.096` from `hybrid` over `pure-potts`), `MSA-only = 0.379`; `clinical-subs` `0.895` (`#5/14`, `261 s`) / `0.891` Vault; `clinical-indels` `0.823` Vault (`+0.204`). Remaining bottleneck: early-fusion in a single shared encoder suppressed `-0.090` of `3D-only` Stability (`0.604 -> 0.514`), motivating the `v2.0` Factorized Residual Dual-Tower architecture. |
| **`v2.0`** *(In Development)* | Factorized Residual Dual-Tower (`Struct3dTower` + gated `EvoTower`, `h_dual = h_3d + g_p(N_eff) * Δh_evo`) | Phase 1 Fold-1 A/B In Progress | Preserves the pure `3D-only` inverse-folding energy exactly as an additive base tower while adding a smooth, gauge-invariant evolutionary residual (`g(0) == 0.0`). |

---

## 4. Usage

```bash
# Score a ProteinGym-format DMS assay directory with a PVVEP01 binary (zero GPU)
pvault score-dms \
  --mode standalone \
  --track dms-subs \
  --vep-model /path/to/pvvep01.pvvep \
  --msa-dir /path/to/msa_files \
  --pdb-dir /path/to/structures \
  --reference /path/to/reference.csv \
  --assays-dir /path/to/assays \
  --out-dir /path/to/scores

# Pure 3D-only mode (orphans / zero MSA) — omit --msa-dir
# Pure MSA-only mode (no 3D structures) — pass --msa-only
```

For full training, distillation, and binary export instructions, see [`scripts/vep_train/README.md`](../scripts/vep_train/README.md).
