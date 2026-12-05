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
| **`v1.2`** *(Planned)* | `d=128` 5-fold -> distilled `1× d=160` (`3.41M`, `13.01 MiB`) | In Development | Eliminates the unmasked `deep_msa_kl` / `indel_bce` copy shortcuts (masked-column & shallow-to-deep supervision only), removes `shell 0` anchor leakage, and adds backbone coordinate jitter (`0.15–0.20 Å`), WT label smoothing, asymmetric Potts $L_2$ regularization ($\lambda_J \gg \lambda_h$), and deep-phylogeny supervision — zero wire-format or inference-speed changes. |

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
