# `pvault` Multimodal Potts VEP Trainer & `PVVEP01` Exporter (`scripts/vep_train`)

Clean-room OSS (`AGPL-3.0-or-later`) PyTorch GPU training suite, 3-regime unseen-fold evaluator, and zero-copy 64B-aligned `PVVEP01` BLIS weight exporter consuming the 22-section `PVVSHD01` mmap shards (`109,107` clusters, `39.37M` residues).

## Architecture & Scientific Invariants

- **Zero WT-Identity & Target-to-Input Leakage (`INV-VEP-NO-WT-LEAK-1`)**: The encoder NEVER receives raw `aa_u8`, `homolog_aa_u8`, `pvtopo_posteriors_f16` (strictly Privileged Aux Target #4), or experimental `norm_bfactor_z` (strictly Privileged Aux Target #3). AlphaFold `pLDDT` (`coord_qual_f16 / 100.0`) is gated strictly to `StructureModality.ALPHAFOLD`.
- **Unified `k = 32` Dual-Graph (`INV-VEP-DUAL-GRAPH-1`)**:
  - `3D + MSA`: `24` nearest 3D Cα neighbors + `top-8` non-local APC-MI coevolution edges.
  - `3D-only`: `32` nearest 3D Cα neighbors (graceful sequence fallback on unmodeled loops).
  - `MSA-only`: `12` local sequence neighbors (`|i - j| <= 6`) + `top-20` highest APC-MI edges.
- **Exact Reciprocal-Edge Zero-Sum Symmetric Potts GNN (`INV-VEP-POTTS-GAUGE-1`)**: 1-pass encoder-only Edge-Gated Factored MPNN (`d = 128` default, `d % 16 == 0`, configurable `--hidden-dim 160`, `4` layers) + padding-isolated `MaskedGlobalContextGate`, emitting zero-sum site fields $h_i \in \mathbb{R}^{20}$, double-centered reciprocal-symmetric $20 \times 20$ couplings $J_{ij}$ in $O(L \cdot k)$, native 2-channel indel logits (`del_logit`, `ins_logit`), and 5 training-only privileged auxiliary heads (dropped at export: `0` runtime bytes / `0` runtime FLOPs).
- **Anti-Shortcut 3-Regime Training (`INV-VEP-ANTI-SHORTCUT-1`)**: Bimodal training samples (`has_3d && has_msa`) draw `35%` `3D-only`, `25%` `MSA-only`, `40%` `3D+MSA` (nested `Shallow/Mid/Full` depth tiers + configurable `--msa-col-mask-prob` [default `0.15`] + optional `--shallow-shell-drop-prob` [default `0.0`] dropping only the shallowest `shell 0` [`id > 70%` + anchor row 0] while preserving deeper shells `1` [`40–70%`] / `2` [`<40%`] & APC-MI + $\sigma \sim \text{LogUniform}(0.02\text{ Å}, 0.30\text{ Å})$ backbone noise + random conformer draws). Optional `--w-potts-wt-with-msa` downweights WT NLL strictly on MSA-bearing regimes (`DUAL_3D_MSA` / `MSA_ONLY`) without affecting `STRUCT_3D_ONLY`, and `--select-metric {dual_wt_nll,homolog_plus_kl,composite}` controls `best.pt` selection across both full and `fast_dual_only` epochs. Unimodal `msa_only` and orphan-3D strata clamp strictly to their native regime.
- **Strict Padded Token-Budget Batching, Persistent Workers & Low-Overhead Inner Loop**: Enforces `B * L_max <= max_tokens` (`16,384` train / `16,384` uncropped val default, up to `24,576` on 40/80GB A100 with headroom) with compact CPU-to-GPU IPC (on-device `fp32` 25-pair Gaussian RBFs & SE(3) frames), persistent `forkserver` workers carrying immutable `EpochSampleIndex` tuples (zero stale-epoch RNG bugs), CUDA `fused=True` `AdamW` with unfused↔fused `--resume` parity, vectorized `torch._foreach_lerp_` `ModelEma`, single-sync post-backward finiteness guard + once-per-epoch on-device loss accumulation, compiled validation (`--eval-every N` full 3-regime vs. fast bimodal `3D+MSA` off-epochs), separate `train_secs`/`eval_secs` telemetry, and opt-in single-window `--profile-steps N` Chrome trace + op-summary export.
- **Zero-Copy 64B-Aligned `PVVEP01` Exporter (`INV-VEP-PVVEP01-FORMAT-1`)**: `export_pvvep.py` keeps zero top-level PyTorch imports, packs `1..=5` members to `pvault_core::simd::blis_gemm::PackedWeights` (`[N/16, K, 16]` panels + unpadded `[N%16, K]` tail + 64B slab padding), verifies Castagnoli CRC-32C + `payload_sha256` + pure-NumPy parity (`max |Δ| < 1e-4`), and emits a golden parity JSON fixture for Phase 3 Rust.

## Usage

### 1. Run Unit, Invariance & Parity Tests

```bash
# Zero-PyTorch tests (dataset, shard verifier, pure-NumPy dual-graph & PVVEP01 reader)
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

### 3. Cloud GPU Training (`1x A100 SXM4 40/80GB` or `1x RTX A6000`)

```bash
# Optional: pull PVVSHD01 shards from a Hugging Face dataset repo using download_and_unpack.py
# python3 download_and_unpack.py --repo-id <org/vep-train-shards> --out-dir ./data/vep-train

# Primary d=128 run (Fold 1 held out: 16,811 val / 92,296 train)
PYTHONPATH=scripts python3 -m vep_train.train \
  --shards-dir ./data/vep-train \
  --out-dir ./runs/pvvep_d128_fold1 \
  --val-fold 1 \
  --hidden-dim 128 \
  --num-layers 4 \
  --epochs 100 \
  --max-tokens 16384 \
  --eval-max-tokens 16384 \
  --eval-every 5 \
  --max-batch-size 32 \
  --lr 1e-3 \
  --lr-min 2e-5 \
  --warmup-steps 500 \
  --ema-decay 0.999 \
  --amp bf16 \
  --compile \
  --num-workers 8 \
  --pdb100-weight 1.2 \
  --afdb-weight 1.0 \
  --msa-only-weight 1.0

# Resume crash-atomically after spot preemption (compatible with unfused/eval-every=1 checkpoints;
# use --eval-max-tokens 24576 on 40/80GB A100 when headroom allows, and optional --profile-steps 10)
PYTHONPATH=scripts python3 -m vep_train.train \
  --shards-dir ./data/vep-train \
  --out-dir ./runs/pvvep_d128_fold1 \
  --resume ./runs/pvvep_d128_fold1/last.pt \
  --hf-checkpoint-repo <org/pvvep01-checkpoints> \
  --val-fold 1 --hidden-dim 128 --num-layers 4 --epochs 100 \
  --max-tokens 16384 --eval-max-tokens 24576 --eval-every 5 --amp bf16 --compile --num-workers 8

# Capacity scaling run (d=160) or aux-head ablation (--disable-all-aux)
PYTHONPATH=scripts python3 -m vep_train.train \
  --shards-dir ./data/vep-train \
  --out-dir ./runs/pvvep_d160_fold1 \
  --val-fold 1 --hidden-dim 160 --num-layers 4 --epochs 100 \
  --max-tokens 16384 --eval-max-tokens 16384 --eval-every 5 --amp bf16 --compile --num-workers 8
```

### 4. Standalone 3-Regime Evaluation & `PVVEP01` BLIS Export

```bash
# Unseen-fold 3-regime evaluation + bimodal monotonicity gate
PYTHONPATH=scripts python3 -m vep_train.evaluate \
  --checkpoint ./runs/pvvep_d128_fold1/best.pt \
  --shards-dir ./data/vep-train \
  --val-fold 1 \
  --amp bf16 \
  --bench-latency \
  --out-json ./runs/pvvep_d128_fold1/eval_fold1.json

# Export 1..=5 checkpoints to 64B-aligned PVVEP01 + verify pure-NumPy parity (< 1e-4)
PYTHONPATH=scripts python3 -m vep_train.export_pvvep \
  --checkpoints ./runs/pvvep_d128_fold1/best.pt \
  --shards-dir ./data/vep-train \
  --val-fold 1 \
  --out ./runs/pvvep_d128_fold1/pvvep01_d128.pvvep \
  --out-meta-json ./runs/pvvep_d128_fold1/pvvep01_d128.meta.json \
  --out-golden-json ./runs/pvvep_d128_fold1/pvvep01_golden_parity.json
```
