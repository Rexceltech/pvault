# `pvault` Multimodal Potts VEP Trainer & `PVVEP01` Exporter (`scripts/vep_train`)

Clean-room OSS (`AGPL-3.0-or-later`, see [`../../LICENSE`](../../LICENSE)) PyTorch training suite, unseen-fold 3-regime evaluator, strictly disjoint non-ProteinGym mutation dev evaluator, and zero-copy 64B-aligned `PVVEP01`–`PVVEP05` BLIS weight exporter. Official pre-trained model weights distributed by RexCelTech (`*.pvvep`, `*.pt`) are licensed separately under `CC-BY-NC-4.0` + Commercial Dual Licensing — see [`../../LICENSE-MODEL.md`](../../LICENSE-MODEL.md) and the [`PVVEP05` Model Card & Release History](../../docs/pvvep05-model-card.md).

The model (`VepPottsGnn` / `PVVEP01`) is a **1-pass encoder-only Edge-Gated Factored Potts Graph Neural Network** trained strictly self-supervised on local `PVVSHD01` multimodal protein shards (`0` DMS / clinical variant labels in training). It emits exact zero-sum site fields $h_i \in \mathbb{R}^{20}$, reciprocal-edge double-centered symmetric couplings $J_{ij} \in \mathbb{R}^{20 \times 20}$, and native 2-channel indel logits in a single forward pass for CPU-only Rust inference.

---

## Table of Contents

1. [Module Map](#1-module-map)
2. [Inputs & `PVVSHD01` 22-Section Shard Contract](#2-inputs--pvvshd01-22-section-shard-contract)
3. [Feature Representation (`126`-dim Nodes, `484`-dim Edges, `k = 32` Dual-Graph)](#3-feature-representation-126-dim-nodes-484-dim-edges-k--32-dual-graph)
4. [Model Architecture (`VepPottsGnn`) & Potts Gauge Math](#4-model-architecture-veppottsgnn--potts-gauge-math)
5. [Training Approach, Multi-Task Losses & Recipes (`v1.0` / `v1.1`)](#5-training-approach-multi-task-losses--recipes-v10--v11)
6. [Evaluation Protocols](#6-evaluation-protocols)
7. [`PVVEP01` Zero-Copy BLIS Binary Format](#7-pvvep01-zero-copy-blis-binary-format)
8. [CLI Usage](#8-cli-usage)

---

## 1. Module Map

All zero-PyTorch modules strictly avoid top-level `import torch` so shard verification, pure-NumPy inference, and binary export run without PyTorch installed.

| Module | Zero-PyTorch? | Responsibility |
| :--- | :---: | :--- |
| `constants.py` | Yes | Bit-exact `PVVSHD01` / `PVVEP01` binary header structs, NumPy dtypes, enums, channel widths, Castagnoli CRC-32C |
| `dataset.py` | Yes | Zero-copy read-only `mmap` reader (`PvvshdShard`, `PvvshdCorpus`) verifying headers, alignments, and checksums |
| `verify_shards.py` | Yes | Full corpus integrity, `owndata=False` zero-copy check, and 6-axis cross-fold leakage verifier |
| `features.py` | Yes* | Zero-leakage feature assembly (`117` CPU base + `9` torsions + `484` edges), `k = 32` dual-graph, modality/shell dropout, `TokenBudgetBatchSampler`, `EpochSampleIndex`, and lazy PyTorch Dataset/geometry mirror |
| `model.py` | No | `VepPottsGnn`, `EdgeGatedMpnnLayer` (self-indexed `F.embedding` neighbor gather), `MaskedGlobalContextGate`, reciprocal Potts gauge-fixing, single/multi-mutant $\Delta E$, and 5 training-only aux heads |
| `losses.py` | No | Branchless exact `fp32` 10-term loss (regime-aware WT Potts PLL, multi-homolog PLL, deep-MSA KL, indel BCE, $J_{ij}$ $L_2$, and 5 masked privileged aux losses) |
| `train.py` | No | Training loop (`bf16`/`fp32`, `torch.compile`, CUDA fused `AdamW`, vectorized `fp32` `ModelEma`, persistent workers, `--eval-every`, `--select-metric`, `--profile-steps`, crash-atomic `--resume`, optional async HF sync) |
| `distill.py` | No | Online ensemble-to-student distillation (`1..=5` frozen EMA teachers → `K = 1` flagship `d = 160` student; exact `fp32` linear-mean Potts targets, conditional KL + Bernoulli indel KL + `v1.1` anchor, `--train-all-folds` & `--val-fold`, plug-and-play `PVVEP01` export) |
| `evaluate.py` | No | Unseen-fold 3-regime evaluator (`3D+MSA`, `3D-only`, `MSA-only` on identical bimodal cohort + unimodal strata), monotonicity gate, bounded AUROC, latency benchmark |
| `export_pvvep.py` | Yes* | Packs `1..=5` EMA checkpoints into 64B-aligned `PVVEP01` BLIS (`MR=6, NR=16`) binaries, pure-NumPy `MmapPvvepModel` scorer, `< 1e-4` parity gate, and golden parity JSON fixture |
| `eval_disjoint_dev.py` | Yes* | Scores `.pvvep` (zero-PyTorch) or `.pt` checkpoints on strictly non-ProteinGym dual-axis dev panels (`S669` $\Delta\Delta G$ + disjoint `ClinVar`) across all 3 regimes and fold-disjointness slices |

*\*Lazy-imports `torch` only inside PyTorch-specific functions; pure-NumPy paths require only `numpy`.*

---

## 2. Inputs & `PVVSHD01` 22-Section Shard Contract

### Corpus Strata & 6-Axis Zero-Leakage 5-Fold Split
Training shards are materialized from local sequence and structure vaults (`pvault extract-vep-train`) across three complementary strata:
1. **`pdb100`**: Experimental PDB chains (with up to `4` superposed conformers, BioAssembly interface annotations, and BioLiP2 ligand/metal sites).
2. **`afdb_swissprot`**: AlphaFoldDB Swiss-Prot monomers with pLDDT confidence, Swiss-Prot functional/PTM annotations, and phylogenetic MSAs.
3. **`msa_only`**: Sequence-only clusters without 3D coordinates, preserving pure evolutionary competence.

Every cluster (`32 <= L <= 2048`) is assigned to one of **`5` cross-validation folds (`fold_id` in `0..4`)** via connected components spanning **6 leakage axes** simultaneously:
`UniRef30 cluster ID`, `Swiss-Prot cluster ID`, `exact sequence hash`, `CATH H-superfamily`, `Pfam clan`, and `Pfam family` (`0` cross-fold leakage verified across all 6 axes by `verify_shards.py`). Fold `1` is the default held-out validation fold (`--val-fold 1`).

### 22-Section Zero-Copy Binary Layout (`PVVSHD01`)
Each `.pvvshd` shard starts with a 1024-byte header (`magic = "PVVSHD01"`, 22 section descriptors, Castagnoli CRC-32C checksums) followed by 64B-aligned memory-mapped sections:

| # | Section | Dtype / Role | Encoder Input or Training Target? |
|---:|---|---|---|
| 0–2 | `records`, `accession_offsets`, `accession_bytes` | 192B fixed records + UTF-8 IDs | Metadata & offsets |
| 3 | `aa_u8` | `uint8` (`0..19` AA, `20` X/gap) | **Target only** (`INV-VEP-NO-WT-LEAK-1`) |
| 4 | `aux_site_flags_u16` | `uint16` bitmask (interface, BioLiP2, Swiss-Prot sites, `HAS_MSA_COL`) | Targets (only `HAS_MSA_COL` masks MSA input) |
| 5 | `aux_cont_f16` | `float16[L, 4]` (`del_rate`, `ins_rate`, `rmsf`, `norm_bfactor_z`) | **Target only** (experimental B-factor never enters encoder) |
| 6–8 | `coord_n_ca_c_o_f32`, `coord_mask_u8`, `coord_qual_f16` | Primary `N, Cα, C, O` coords, mask, `pLDDT` / B-factor | **3D Input** (`coord_qual` gated strictly to AlphaFold `pLDDT`) |
| 9–10 | `sec_conf_n_ca_c_o_f32`, `sec_conf_mask_u8` | Up to 3 secondary conformers (`MAX_CONFORMERS = 4`) | **3D Input** (random conformer draw during training) |
| 11 | `phylo_shells_u8` | Quantized `0..255` AA profiles across 3 depth tiers × 3 identity shells | **MSA Input** |
| 12 | `phylo_tier_scalars_f16` | `float16[L, 4]` (`t_jet`, `branch_rate`, `gap_frac`, `ins_rate`) per tier | **MSA Input** |
| 13 | `deep_aa_target_f16` | `float16[L, 20]` full-MSA evolutionary AA simplex | **Target only** (`deep_msa_kl`) |
| 14 | `phylo_kingdom_rate_f16` | `float16[L, 2]` evolutionary rate targets | **Target only** (Aux #5) |
| 15 | `homolog_aa_u8` | `uint8[<=8, L]` diverse held-out homolog sequences | **Target only** (`potts_homolog_nll`) |
| 16–18 | `apc_mi_row_offsets_u32`, `apc_mi_edge_dst_u16`, `apc_mi_edge_val_f16` | Sparse CSR top-32 APC-MI coevolution edges per depth tier | **MSA Dual-Graph & Edge Input** |
| 19 | `pvtopo_posteriors_f16` | `float16[L, 13]` topology posteriors | **Target only** (Aux #4 — never fed to encoder) |
| 20–21 | `dssp_3di_u8`, `hse_up_down_f16` | Packed DSSP (4-state) + `State3Di-v2` (22-state) + `HSE_up/down` | **3D Input** |

### Strict Leakage Invariants
- **Zero WT-Identity & Target-to-Input Leakage (`INV-VEP-NO-WT-LEAK-1`)**: The encoder **never** reads `aa_u8`, `homolog_aa_u8`, `pvtopo_posteriors_f16` (which depends on sequence upstream), or experimental `norm_bfactor_z`.
- **AlphaFold-Only Confidence Gating**: `coord_qual_f16 / 100.0` (`pLDDT`) is populated strictly when `modality == StructureModality.ALPHAFOLD` and zeroed on experimental structures.

---

## 3. Feature Representation (`126`-dim Nodes, `484`-dim Edges, `k = 32` Dual-Graph)

To keep CPU-to-GPU IPC compact, CPU workers emit `base_node_feat [L, 117]` + raw backbone coordinates `[L, 4, 3]` + sparse graph indices `[L, 32]`; all `fp32` 25-pair Gaussian RBFs, `SE(3)` frames, and backbone torsions are computed on-device (mirrored bit-for-bit in pure NumPy for export parity).

### 3.1 Node Input Vector (`126` channels = `117` CPU Base + `9` On-Device Torsions)

| Block | Slice | Width | Feature | Scaling / Masking & Notes |
|---|---:|---:|---|---|
| **1. 3D Local Geometry** (`35`) | `0:4` | 4 | DSSP secondary structure one-hot | Masked by `coord_mask`; zeroed in `MSA_ONLY` |
| | `4:26` | 22 | `State3Di-v2` structural alphabet one-hot | `21` states + unmodeled code `21`; masked by `coord_mask` |
| | `26:28` | 2 | Half-sphere exposure (`HSE_up`, `HSE_down`) | Clipped to `[0, 1]`, masked by `coord_mask` |
| | `28:30` | 2 | AlphaFold `pLDDT / 100.0` + `has_plddt` flag | Populated **strictly** for `StructureModality.ALPHAFOLD` |
| | `30:33` | 3 | `StructureModality` one-hot (`Exp`, `AFDB`, `Other`) | Masked by `coord_mask` |
| | `33:34` | 1 | Experimental resolution `min(res_Å / 4.0, 1.0)` | Experimental structures with `res > 0` only |
| | `34:35` | 1 | `coord_mask` | `1.0` if residue has finite `N, Cα, C, O` |
| **2. Phylogenetic MSA** (`73`) | `35:55` | 20 | **`shell 0` AA frequencies (`id > 0.70` + anchor row `0`)** | `u8 / 255.0`; masked by `col_active`; zeroed under `--shallow-shell-drop-prob` |
| | `55:75` | 20 | **`shell 1` AA frequencies (`0.40 <= id <= 0.70`, homologs only)** | `u8 / 255.0`; masked by `col_active` |
| | `75:95` | 20 | **`shell 2` AA frequencies (`id < 0.40`, homologs only)** | `u8 / 255.0`; masked by `col_active` |
| | `95:98` | 3 | `shell_present[0..3]` binary flags | `1.0` if shell has non-zero profile and `col_active` (`[95]` zeroed if `shell 0` dropped) |
| | `98:101` | 3 | `shell_log1p_neff[0..3] / 6.0` | Clipped to `[0, 2]`, indexed via `tier_dedup_map` (`[98]` zeroed if `shell 0` dropped) |
| | `101:102` | 1 | `min(log1p(tier_neff) / 6.0, 2.0)` | Active depth-tier $N_{\text{eff}}$ scalar |
| | `102:106` | 4 | Tier scalars (`t_jet`, `branch_rate`, `gap_frac`, `ins_rate`) | Clipped to `[-5, 5]`, masked by `col_active` |
| | `106:107` | 1 | `has_msa_col` | `1.0` for active unmasked MSA columns |
| | `107:108` | 1 | `has_msa_protein` | `1.0` when MSA modality is active |
| **3. 1D Pos & Regime** (`9`) | `108:112` | 4 | N/C-terminal decays `exp(-p/10)`, `exp(-p/40)`, `exp(-d_C/10)`, `exp(-d_C/40)` | Computed in **full-sequence** `[crop_start..crop_end)` coords even on `<=512` crops |
| | `112:113` | 1 | Normalized sequence coordinate `pos / max(L_orig - 1, 1)` | Full-sequence relative position |
| | `113:114` | 1 | `log1p(L_orig) / 8.0` | Full-sequence length encoding |
| | `114:117` | 3 | Active `ModalityRegime` one-hot (`DUAL=0`, `3D_ONLY=1`, `MSA_ONLY=2`) | Always exact active regime |
| **4. On-Device Torsions** (`9`) | `117:123` | 6 | `sin(φ), cos(φ), sin(ψ), cos(ψ), sin(ω), cos(ω)` | Computed on-device in exact `fp32` from `N, Cα, C` |
| | `123:126` | 3 | `mask_φ`, `mask_ψ`, `mask_ω` | Adjacent `coord_mask` validity flags |

### 3.2 Edge Input Vector (`484` channels, computed on-device in exact `fp32`)

Default `num_rbf = 16`, `max_rel_pos = 32` → $25 \times 16 + 15 + (2 \cdot 32 + 1) + 4 = 484$:

| Slice | Width | Feature | Definition / Masking |
|---:|---:|---|---|
| `0:400` | 400 | 25-pair Gaussian RBF distances | All $5 \times 5$ pairs over `{N, Cα, C, O, virtual Cβ}` (`dauparas_virtual_cb`), `16` centers linearly spaced in `[2.0 Å, 22.0 Å]`, $\sigma = 1.25\text{ Å}$; masked by `has_3d_edge` |
| `400:415` | 15 | `SE(3)` local-frame relative geometry | Local residue frame $R_i = [e_1, e_2, e_3]$: unit vectors $R_i^\top \hat{d}_{C\alpha_i \to C\alpha_j}$ (`3`), $R_i^\top \hat{d}_{C\alpha_i \to C\beta_j}$ (`3`), and relative rotation $R_i^\top R_j$ (`9`); masked by `has_3d_edge` |
| `415:480` | 65 | Clipped relative sequence separation one-hot | `clip(j - i, -32, +32) + 32`; masked by `edge_mask` |
| `480:484` | 4 | Edge scalars | `[apc_mi_val, has_apc_mi, has_3d_edge, is_reciprocal]` |

### 3.3 Unified `k = 32` Dual-Graph (`INV-VEP-DUAL-GRAPH-1`)
Every residue $i$ selects up to `k = 32` unique neighbors $j \ne i$ (with exact reciprocal-edge slot index `rev_edge_slot[i, k]`, such that if $j$ is neighbor $k$ of $i$ and $i$ is neighbor $r$ of $j$, then `rev_edge_slot[i, k] == r`):

| Active Regime | Neighbor Allocation (`k = 32`) |
|---|---|
| **`DUAL_3D_MSA` (`3D + MSA`)** | Up to **`24`** nearest 3D $C_\alpha$ neighbors + top **`8`** non-local APC-MI coevolution edges (unmodeled residues fall back cleanly to local sequence + APC-MI) |
| **`STRUCT_3D_ONLY` (`3D-only`)** | Up to **`32`** nearest 3D $C_\alpha$ neighbors (graceful local sequence fallback on unmodeled loops; `apc_mi_val = 0`) |
| **`MSA_ONLY` (`MSA-only`)** | Up to **`12`** local sequence neighbors (`|i - j| <= 6`) + top **`20`** highest APC-MI edges (`has_3d_edge = False`) |

---

## 4. Model Architecture (`VepPottsGnn`) & Potts Gauge Math

```mermaid
flowchart TD
    IN["Compact Inputs: base_node [B,L,117] + coords [B,L,4,3] + k=32 Dual-Graph"] --> GEOM["On-Device fp32 Geometry: Torsions [9] + 25-Pair RBF [400] + SE(3) [15] + RelPos [65] + Scalars [4]"]
    GEOM --> PROJ["Input Projections: Linear(126 -> d) + LN + ModalityEmb  |  Linear(484 -> d) + LN"]
    PROJ --> L1["4x EdgeGatedMpnnLayer (Node Message + Sigmoid Gate + MaskedGlobalContextGate + FFN + Edge Update)"]
    L1 --> HEAD_H["Potts Site Field Head: Linear(d -> 20) -> Zero-Sum Gauge h_i"]
    L1 --> HEAD_J["Potts Coupling Head: MLP(d -> d -> 400) -> Reciprocal Double-Centered Symmetric J_ij"]
    L1 --> HEAD_IND["Native Indel Head: Linear(d -> 2) -> (del_logit, ins_logit)"]
    L1 -.->|"Training Only (0 B exported)"| AUX["5 Privileged Aux Heads: Interface(1), FuncSites(7), Dynamics(2), PVTOPO(13), PhyloRate(2)"]
```

### 4.1 Layer Structure & Exact Footprints
Each of the `4` `EdgeGatedMpnnLayer` blocks (`d = 128` default, `msg_dim = 2d`, `ffn_dim = 4d`; `d % 16 == 0` for BLIS SIMD alignment) performs:
1. **Edge-Gated Node Message Passing**: Pre-LN `h_n`, self-indexed `F.embedding` neighbor gather (zero padded-index contention and native `fp32` atomic backward under `torch.compile`), `GELU(W_self h_i + W_nbr h_j + W_edge e_ij)` → `W2` → `GELU` → sigmoid-gated `W3(m) * sigmoid(W_gate(m))` summed over valid edges normalized by `sqrt(deg_i + 1)`.
2. **Padding-Isolated `MaskedGlobalContextGate`**: Masked mean + masked max pool over valid residues `[B, 2d]` → bottleneck `d/2` → FiLM scale/shift `(1 + tanh(γ)) * h + β` (invariant to batch padding).
3. **Node FFN**: Pre-LN residual MLP `d → 4d (GELU) → d`.
4. **Edge Update**: Pre-LN `h_en`, `e_en` → `GELU(E_self h_i + E_nbr h_j + E_edge e_ij)` → `E2` residual masked by `edge_mask`.

| Width (`d`) | `msg_dim` | `ffn_dim` | Total Params | Exported Inference Params | Training-Only Aux Params (`0 B` exported) | `PVVEP01` `K = 1` Member Size (`f32`, 64B-aligned) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`128`** *(default)* | `256` | `512` | `2,232,959` | `2,229,734` | `3,225` | `8,919,040 B` (`8.51 MiB`; file `8,919,296 B`) |
| **`160`** | `320` | `640` | `3,415,679` | `3,411,654` | `4,025` | `13,646,720 B` (`13.01 MiB`) |

### 4.2 Exact Zero-Sum & Reciprocal-Symmetric Potts Gauge (`INV-VEP-POTTS-GAUGE-1`)
Computed strictly in `fp32` (never under `bf16` autocast):
1. **Zero-sum site fields**:
   $$h_i(a) \leftarrow \tilde{h}_i(a) - \frac{1}{20}\sum_{b=1}^{20} \tilde{h}_i(b)$$
2. **Reciprocal-edge symmetry & double-centering** (zeroed on non-reciprocal edges where `rev_edge_slot < 0`):
   $$J^{\text{sym}}_{ij}(a, b) = \frac{1}{2}\left(\tilde{J}_{ij}(a, b) + \tilde{J}_{ji}(b, a)\right)$$
   $$J_{ij}(a, b) \leftarrow J^{\text{sym}}_{ij}(a, b) - \bar{J}_{ij}(a, \cdot) - \bar{J}_{ij}(\cdot, b) + \bar{J}_{ij}(\cdot, \cdot)$$
   guaranteeing $J_{ij}(a, b) = J_{ji}(b, a)$ and $\sum_a J_{ij}(a, b) = \sum_b J_{ij}(a, b) = 0$.
3. **Variant Effect Scoring (1-pass $O(L \cdot k)$)**:
   - Conditional logits given sequence $x$: $\ell_i(a \mid x) = h_i(a) + \sum_{j \in \mathcal{N}(i)} J_{ij}(a, x_j)$
   - Single-mutant log-likelihood ratio: $\Delta E_i(a) = \ell_i(a \mid x^{\text{wt}}) - \ell_i(x_i^{\text{wt}} \mid x^{\text{wt}})$ (higher = more favorable/benign/stable; $-\Delta E$ = more pathogenic/deleterious).
   - Arbitrary multi-mutant score: exact Potts energy difference $\Delta E(x^{\text{mut}}) = \sum_{i \in M} [h_i(x_i^{\text{mut}}) - h_i(x_i^{\text{wt}})] + \sum_{\text{edges }(i,j)} \Delta J_{ij}$ with exact epistatic pair correction on mutated-mutated reciprocal edges.

### 4.3 Five Training-Only Privileged Auxiliary Heads (Dropped at Export)
All `self.aux_*` heads attach to the final node representation `h` during training to shape internal biophysical/functional representations and are **completely stripped at `PVVEP01` export (`0 B` / `0 FLOPs`)**:
1. **`aux_interface`** (`1` ch): Binary BioAssembly interface residue classification (`BIOASSEMBLY_INTERFACE`, `pos_weight = 4.0`).
2. **`aux_func_sites`** (`7` ch): Multi-label functional site classification (`BIOLIP2_LIGAND`, `BIOLIP2_METAL`, `SPROT_ACT_SITE`, `SPROT_BINDING`, `SPROT_DISULFID`, `SPROT_PTM`, `SPROT_NUCLEIC_BIND`; `pos_weight = 8.0`).
3. **`aux_dynamics`** (`2` ch): Huber regression on multi-conformer `RMSF` and experimental `norm_bfactor_z` (individually masked by `RMSF_VALID`, `BFACTOR_VALID`, and `isfinite`).
4. **`aux_pvtopo`** (`13` ch): KL/soft cross-entropy against 13-state membrane/signal topology posteriors (`HAS_PVTOPO`).
5. **`aux_phylo_rate`** (`2` ch): Huber regression on evolutionary kingdom rate targets (`HAS_KINGDOM_RATE` & `isfinite`).

---

## 5. Training Approach, Multi-Task Losses & Recipes (`v1.0` / `v1.1`)

### 5.1 Anti-Shortcut 3-Regime Training (`INV-VEP-ANTI-SHORTCUT-1`)
To prevent the encoder from collapsing onto a single modality or echoing shallow MSA profiles:
- **Bimodal Modality Dropout**: Bimodal samples (`has_3d && has_msa`) randomly sample `35%` `STRUCT_3D_ONLY`, `25%` `MSA_ONLY`, and `40%` `DUAL_3D_MSA`. Unimodal `msa_only` and orphan-3D strata clamp strictly to their native regime.
- **MSA Corruption & Depth Subsampling**: Randomly draws one of `3` nested depth tiers (`Shallow 25%` / `Mid 35%` / `Full 40%`), applies independent per-column masking (`--msa-col-mask-prob`, default `0.15`), and optionally drops the shallowest identity shell (`--shallow-shell-drop-prob`, zeroes strictly `shell 0` [`id > 70%` + anchor row `0`] while leaving deeper homolog-only shells `1` & `2` and APC-MI intact).
- **3D Backbone Perturbation**: Draws a random conformer when `num_conformers > 1` and adds isotropic Gaussian backbone noise with per-protein $\sigma \sim \text{LogUniform}(0.02\text{ Å}, 0.30\text{ Å})$.
- **Crops & Token-Budget Batching**: Training crops chains $> 512$ residues to contiguous 512-aa windows (preserving full-sequence positional coordinates); validation runs uncropped up to `2048` aa. `TokenBudgetBatchSampler` length-buckets with small jitter and enforces strict padded `B * L_max <= max_tokens`.

### 5.2 Exact 10-Term Multi-Task Loss (`losses.py`, `fp32`)

$$\mathcal{L} = w_{\text{wt}}(r)\,\mathcal{L}_{\text{PLL}}^{\text{wt}} + w_{\text{hom}}\,\mathcal{L}_{\text{PLL}}^{\text{hom}} + w_{\text{kl}}\,\mathcal{L}_{\text{KL}}^{\text{deep}} + w_{\text{ind}}\,\mathcal{L}_{\text{BCE}}^{\text{indel}} + w_J\,\|J\|_2^2 + \sum_{k=1}^{5} w_{\text{aux},k}\,\mathcal{L}_{\text{aux},k}$$

where every term is branchlessly masked (`torch.where(valid, target, 0.0)`) so missing/NaN targets contribute exact `0.0` loss and `0.0` gradient (`INV-VEP-AUX-MASK-1`).

| Loss Term | CLI Flag | `v1.0` Default | `v1.1` Recommended | Role |
|---|---|---:|---:|---|
| WT Potts PLL (`3D-only` / base) | `--w-potts-wt` | `1.0` | `1.0` | Drives pure 3D inverse-folding physics when MSA is absent |
| WT Potts PLL (when MSA active) | `--w-potts-wt-with-msa` | *(inherits `1.0`)* | **`0.25`** | Prevents `3D+MSA` / `MSA-only` WT over-sharpening from `shell 0` anchor row `0` |
| Multi-homolog Potts PLL (`<=8` homologs) | `--w-potts-homolog` | `0.5` | **`1.0`** | Calibrates Potts energy landscape across diverse evolutionary homologs |
| Deep-MSA simplex KL | `--w-deep-kl` | `0.5` | **`1.0`** | Calibrates full 20-AA mutant probability distribution against deep MSA |
| Native Indel BCE (`del_rate`, `ins_rate`) | `--w-indel` | `0.25` | `0.25` | Trains native 2-channel insertion/deletion head |
| Coupling $L_2$ regularization | `--w-j-l2` | `1e-2` | `1e-2` | Controls pairwise $J_{ij}$ norm |
| 5 Privileged Aux Heads | `--w-aux-*` (`--disable-all-aux`) | `0.10 / 0.15 / 0.10 / 0.10 / 0.05` | same | Shapes shared trunk for interfaces, active sites, dynamics, topology, rates |

### 5.3 Optimization, Stability & Systems Hygiene
- **Optimizer & Schedule**: `AdamW` ($\beta = (0.9, 0.98)$, $\epsilon = 10^{-8}$, weight decay `1e-2` on 2D weights only, automatic CUDA `fused=True` with unfused$\leftrightarrow$fused `--resume` compatibility), linear warmup (`500` steps) + cosine decay (`1e-3 → 2e-5`), gradient clip `1.0`.
- **Authoritative `fp32` `ModelEma`**: Vectorized `torch._foreach_lerp_` shadow weights (`decay = 0.999`) used for all validation, `best.pt` selection, and `PVVEP01` export.
- **Mixed Precision & Compilation**: `--amp bf16` on linear/MPNN ops with exact `fp32` geometry, LayerNorm, Potts gauge, losses, and EMA; `--compile` (`torch.compile(..., dynamic=True)`) used for both training and validation while saving canonical unwrapped (`_orig_mod`-free) checkpoints.
- **Resilience & Reproducibility**: Single-sync fail-closed NaN/Inf guard (rolls back optimizer/EMA/scheduler on any non-finite forward or gradient), persistent `forkserver` workers carrying immutable `EpochSampleIndex(sample_idx, epoch, forced_regime)` tuples (zero stale-epoch RNG bugs), crash-atomic `last.pt` / `best.pt` / `metrics.jsonl` (fsynced + `SIGTERM` epoch-end flush), optional single-flight async Hugging Face sync (`--hf-checkpoint-repo`), and opt-in single-window `--profile-steps N` (`0` = zero-overhead nullcontext).
- **Checkpoint Selection (`--select-metric`)**:
  - `dual_wt_nll` (`v1.0` default): bimodal `3D+MSA` WT NLL.
  - `homolog_plus_kl` / `composite` (`v1.1` recommended): selects `best.pt` on bimodal `homolog_nll + deep_msa_kl` (or `0.5 * homolog_nll + 0.5 * deep_msa_kl + 0.25 * wt_nll`), available on both `full_3_regime` and `fast_dual_only` epochs.

---

## 6. Evaluation Protocols

### 6.1 Unseen-Fold 3-Regime Evaluation (`evaluate.py`)
Evaluates the authoritative EMA weights on the held-out fold (`--val-fold 1`, uncropped `<= 2048` aa), strictly isolating the **bimodal cohort** (`has_3d && has_msa`) from native unimodal strata (`msa_only_native`, `orphan_3d_native`). Every full evaluation runs all 3 regimes (`3D+MSA`, `3D-only`, `MSA-only`) on the **identical bimodal cohort** and enforces the **bimodal monotonicity gate**:
$$\text{NLL}_{\text{wt}}(\text{3D+MSA}) < \text{NLL}_{\text{wt}}(\text{3D-only}) \quad \text{and} \quad \text{NLL}_{\text{wt}}(\text{3D+MSA}) < \text{NLL}_{\text{wt}}(\text{MSA-only})$$
alongside `wt_perplexity`, `wt_recovery`, `homolog_nll`, `deep_msa_kl`, `indel_bce`, and bounded 200k-reservoir `del_auroc`, `aux_interface_auroc`, and `aux_func_site_auroc`. With `--eval-every N`, off-epochs run compiled `fast_dual_only` validation (`3D+MSA` only) so `best.pt` updates every epoch while full 5-pass 3-regime evaluation runs on epoch 1, every `N`th epoch, and the final epoch.

### 6.2 Strictly Disjoint Non-ProteinGym Mutation Dev Set (`eval_disjoint_dev.py`)
To evaluate real mutation-ranking calibration (`v1.0` vs. `v1.1`, width/aux ablations) without adaptive overfitting to ProteinGym, `eval_disjoint_dev.py` scores either an exported `.pvvep` binary (zero PyTorch) or a `.pt` checkpoint across all 3 regimes on a dual-axis non-ProteinGym panel (`< 30%` SIMD Smith-Waterman + global Needleman-Wunsch sequence identity against all ProteinGym DMS, Indel, and Clinical reference sequences):
- **Axis 1 (Thermostability $\Delta\Delta G$)**: Disjoint `S669` experimental mutations (`+delta_e` vs. `ddg_exp`: pooled & per-protein Spearman $\rho$, Pearson $r$, standardized RMSE).
- **Axis 2 (Clinical Pathogenicity)**: Disjoint human `ClinVar` missense genes (`-delta_e` vs. `Pathogenic=1 / Benign=0`: per-gene & pooled AUROC, AUPRC, Spearman $\rho$).
- Every metric is sliced across `all`, `unseen_fold_only` (`fold_1_val` + `not_in_pvvshd01`), and `unseen_strict_30pct` (`< 30%` identity to all training-fold proteins).

---

## 7. `PVVEP01` Zero-Copy BLIS Binary Format

`export_pvvep.py` serializes `1..=5` trained checkpoints into a single zero-copy 64B-aligned binary (`.pvvep`) for pure-Rust SIMD execution:
- **Header (`256 B`)**: `magic = b"PVVEP01\x00"`, `version = 1`, architecture hyperparameters (`hidden_dim`, `num_layers`, `k_neighbors`, `num_rbf`, `max_rel_pos`, `ln_eps`), `num_members (1..=5)`, `ensemble_combine_mode = 0` (`MEAN_POTTS_PARAMETERS`, averaging member $(h_i, J_{ij}, \text{indel})$ predictions directly), `member_stride_bytes`, `payload_sha256`, `header_crc32c`, and `payload_crc32c`.
- **Zero Aux Export**: All `aux_*` parameters are stripped (`aux_heads_exported = 0`).
- **BLIS Weight Packing (`MR = 6, NR = 16`)**: Every linear weight matrix $[N, K]$ is packed into `[N/16, K, 16]` SIMD panels plus an unpadded `[N%16, K]` tail matching `pvault_core::simd::blis_gemm::PackedWeights`, with 64B slab padding between tensors and members.
- **Deterministic Parity Gate**: `export_pvvep.py` automatically loads the newly written `.pvvep` file through the zero-PyTorch `MmapPvvepModel` / `numpy_infer_pvvep` reference engine, verifies `max |Δ| < 1e-4` against PyTorch across all 3 regimes on $h_i$, $J_{ij}$, `indel_logits`, single-mutant $\Delta E$, and multi-mutant $\Delta E$, and emits a golden parity JSON fixture for Rust integration tests.

---

## 8. CLI Usage

### 1. Run Unit, Invariance & Parity Tests

```bash
# Zero-PyTorch tests (dataset, shard verifier, pure-NumPy dual-graph, PVVEP01 reader & disjoint-dev metrics)
PYTHONPATH=scripts python3 -m unittest discover -s scripts/vep_train/tests -v

# Full suite with CPU PyTorch via uv
PYTHONPATH=scripts uv run --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match --with torch --with numpy \
  python -m unittest discover -s scripts/vep_train/tests -v
```

### 2. Local CPU Dry-Run (Real `PVVSHD01` Shards)

```bash
PYTHONPATH=scripts uv run --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match --with torch --with numpy \
  python -m vep_train.train \
  --shards-dir path/to/vep-train \
  --out-dir /tmp/vep-dryrun \
  --val-fold 1 \
  --epochs 2 \
  --max-train-samples 64 \
  --max-val-samples 32 \
  --max-tokens 1024 \
  --eval-max-tokens 1024 \
  --amp none \
  --device cpu \
  --num-workers 0
```

### 3. GPU Training (`v1.0` Baseline & `v1.1` Regime-Balanced Recipe)

```bash
# v1.0 baseline (d=128, Fold 1 held out)
PYTHONPATH=scripts python3 -m vep_train.train \
  --shards-dir ./data/vep-train \
  --out-dir ./runs/pvvep_v10_d128_fold1 \
  --val-fold 1 \
  --hidden-dim 128 \
  --num-layers 4 \
  --epochs 100 \
  --max-tokens 16384 \
  --eval-max-tokens 24576 \
  --eval-every 5 \
  --max-batch-size 32 \
  --lr 1e-3 --lr-min 2e-5 --warmup-steps 500 --ema-decay 0.999 \
  --amp bf16 --compile --num-workers 8 \
  --pdb100-weight 1.2 --afdb-weight 1.0 --msa-only-weight 1.0

# v1.1 regime-balanced recipe (eliminates shell-0 WT over-sharpening while preserving 3D-only folding)
PYTHONPATH=scripts python3 -m vep_train.train \
  --shards-dir ./data/vep-train \
  --out-dir ./runs/pvvep_v11_d128_fold1 \
  --val-fold 1 \
  --hidden-dim 128 \
  --num-layers 4 \
  --epochs 100 \
  --max-tokens 16384 \
  --eval-max-tokens 24576 \
  --eval-every 5 \
  --max-batch-size 32 \
  --lr 1e-3 --lr-min 2e-5 --warmup-steps 500 --ema-decay 0.999 \
  --w-potts-wt 1.0 --w-potts-wt-with-msa 0.25 \
  --w-potts-homolog 1.0 --w-deep-kl 1.0 \
  --msa-col-mask-prob 0.25 --shallow-shell-drop-prob 0.50 \
  --select-metric homolog_plus_kl \
  --amp bf16 --compile --num-workers 8 \
  --pdb100-weight 1.2 --afdb-weight 1.0 --msa-only-weight 1.0

# Crash-atomic resume (with optional async HF sync and opt-in 10-step profiler trace)
PYTHONPATH=scripts python3 -m vep_train.train \
  --shards-dir ./data/vep-train \
  --out-dir ./runs/pvvep_v11_d128_fold1 \
  --resume ./runs/pvvep_v11_d128_fold1/last.pt \
  --hf-checkpoint-repo <org/pvvep01-checkpoints> \
  --profile-steps 10 \
  --val-fold 1 --hidden-dim 128 --num-layers 4 --epochs 100 \
  --max-tokens 16384 --eval-max-tokens 24576 --eval-every 5 --amp bf16 --compile --num-workers 8
```

### 4. Standalone 3-Regime Evaluation, Disjoint Dev Scoring & `PVVEP01` Export

```bash
# Unseen-fold 3-regime evaluation + bimodal monotonicity gate + latency benchmark
PYTHONPATH=scripts python3 -m vep_train.evaluate \
  --checkpoint ./runs/pvvep_v11_d128_fold1/best.pt \
  --shards-dir ./data/vep-train \
  --val-fold 1 \
  --amp bf16 \
  --bench-latency \
  --out-json ./runs/pvvep_v11_d128_fold1/eval_fold1.json

# Export 1..=5 checkpoints to 64B-aligned PVVEP01 + verify pure-NumPy parity (< 1e-4)
PYTHONPATH=scripts python3 -m vep_train.export_pvvep \
  --checkpoints ./runs/pvvep_v11_d128_fold1/best.pt \
  --shards-dir ./data/vep-train \
  --val-fold 1 \
  --out ./runs/pvvep_v11_d128_fold1/pvvep01_d128.pvvep \
  --out-meta-json ./runs/pvvep_v11_d128_fold1/pvvep01_d128.meta.json \
  --out-golden-json ./runs/pvvep_v11_d128_fold1/pvvep01_golden_parity.json

# Score exported zero-PyTorch .pvvep binary on disjoint non-ProteinGym dev set (S669 + ClinVar)
PYTHONPATH=scripts python3 -m vep_train.eval_disjoint_dev \
  --dev-dir ./data/oracles/vep_disjoint_dev \
  --pvvep ./runs/pvvep_v11_d128_fold1/pvvep01_d128.pvvep \
  --out-json ./runs/pvvep_v11_d128_fold1/disjoint_dev.json
```

### 5. Online 5-Fold Ensemble Distillation (`5× d=128 → 1× d=160` Flagship Student)

```bash
# Distill 5 frozen EMA teachers (d=128) into a single K=1 d=160 student (13.01 MiB) across all 5 folds
PYTHONPATH=scripts python3 -m vep_train.distill \
  --teachers \
    ./runs/pvvep_v11_d128_fold0/best.pt \
    ./runs/pvvep_v11_d128_fold1/best.pt \
    ./runs/pvvep_v11_d128_fold2/best.pt \
    ./runs/pvvep_v11_d128_fold3/best.pt \
    ./runs/pvvep_v11_d128_fold4/best.pt \
  --shards-dir ./data/vep-train \
  --out-dir ./runs/pvvep_v11_distill_d160_allfolds \
  --train-all-folds \
  --val-fold 1 \
  --hidden-dim 160 \
  --num-layers 4 \
  --epochs 30 \
  --max-tokens 16384 \
  --eval-max-tokens 24576 \
  --eval-every 5 \
  --lr 1e-3 --lr-min 2e-5 --warmup-steps 300 --ema-decay 0.999 \
  --msa-col-mask-prob 0.10 --shallow-shell-drop-prob 0.0 \
  --w-distill-h 1.0 --w-distill-j 10.0 --w-distill-kl 1.0 --distill-temp 1.5 \
  --w-distill-indel 0.5 --w-anchor 0.15 \
  --select-metric homolog_plus_kl \
  --amp bf16 --compile --num-workers 8

# Export distilled K=1 d=160 flagship binary (13.01 MiB) + verify < 1e-4 pure-NumPy parity
PYTHONPATH=scripts python3 -m vep_train.export_pvvep \
  --checkpoints ./runs/pvvep_v11_distill_d160_allfolds/best.pt \
  --shards-dir ./data/vep-train \
  --val-fold 1 \
  --out ./runs/pvvep_v11_distill_d160_allfolds/pvvep01_d160_distilled.pvvep \
  --out-meta-json ./runs/pvvep_v11_distill_d160_allfolds/pvvep01_d160_distilled.meta.json \
  --out-golden-json ./runs/pvvep_v11_distill_d160_allfolds/pvvep01_d160_golden_parity.json
```
