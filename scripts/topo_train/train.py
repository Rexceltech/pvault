# SPDX-License-Identifier: AGPL-3.0-or-later
"""CLI trainer for PVTSHD01 sorting & membrane topology models (exact fp32 partial-label CRF)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import resource
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from .constants import (
    ArchKind,
    DEFAULT_TIER_WEIGHTS,
    ModalityRegime,
    TierLossWeights,
)
from .dataset import (
    ClusterBalancedEpochSampler,
    ModalityDropoutConfig,
    ProteinIndexRef,
    SamplerConfig,
    TopoShardCorpus,
    collate_protein_batch,
    make_eval_batches,
)
from .metrics import EvaluatedSample, evaluate_predictions
from .models import TopoCrfModel, build_model, count_parameters
from .quantize import estimate_weight_footprint


@dataclass(frozen=True)
class TrainConfig:
    """Immutable Stage-1 training configuration persisted inside checkpoints and logs."""

    arch: ArchKind
    val_fold: int = 0
    max_epochs: int = 30
    warmup_epochs: int = 2
    patience: int = 7
    lr: float = 2.0e-3
    lr_min: float = 5.0e-5
    weight_decay: float = 1.0e-2
    grad_clip_norm: float = 1.0
    dropout: float = 0.1
    seed: int = 42
    threads: int = 6
    use_bf16: bool = True
    sampler: SamplerConfig = SamplerConfig()
    modality_dropout: ModalityDropoutConfig = ModalityDropoutConfig()
    tier_weights: TierLossWeights = DEFAULT_TIER_WEIGHTS


def read_peak_rss_mib() -> float:
    """Reads Linux VmHWM (peak RSS) in MiB with getrusage fallback."""
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return float(parts[1]) / 1024.0
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically writes JSON via sibling .tmp_* + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".tmp_{path.name}")
    data = (json.dumps(payload, indent=2, sort_keys=False) + "\n").encode("utf-8")
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Atomically writes a PyTorch checkpoint via sibling .tmp_* + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".tmp_{path.name}")
    try:
        with open(tmp_path, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_optimizer(model: TopoCrfModel, cfg: TrainConfig) -> torch.optim.AdamW:
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("crf.") or param.ndim < 2 or "ln" in name or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(0.9, 0.999),
    )


def compute_step_lr(step: int, total_steps: int, warmup_steps: int, lr_max: float, lr_min: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return lr_max * float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / float(decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_min + (lr_max - lr_min) * cosine


@torch.no_grad()
def run_quick_val_regimes(
    model: TopoCrfModel,
    corpus: TopoShardCorpus,
    val_batches: list[list[ProteinIndexRef]],
    *,
    use_bf16: bool,
) -> dict[str, dict[str, Any]]:
    """Evaluates Fold-0 validation batches across all 4 regimes for checkpoint selection."""
    model.eval()
    results: dict[str, dict[str, Any]] = {}
    for regime in ModalityRegime:
        samples: list[EvaluatedSample] = []
        for batch_refs in val_batches:
            batch = collate_protein_batch(corpus, batch_refs, regime=regime)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
                emissions = model.emit(batch.features, batch.lengths)
            paths = model.crf.viterbi_decode(emissions, batch.lengths)
            for ref, path in zip(batch.refs, paths):
                _, lmask, _, _, _ = corpus.slice_protein_views(ref)
                samples.append(EvaluatedSample(ref=ref, label_masks=lmask.copy(), pred_path=path))
        metrics = evaluate_predictions(samples, corpus.grammar)
        results[regime.value] = {
            "macro_mcc": metrics["macro_mcc"],
            "globular_fpr": metrics["globular_fpr"],
            "topo_dom_acc": metrics["oriented_topo_dom"]["residue_accuracy"],
            "alpha_seg_f1": metrics["segments"]["AlphaTM"]["f1"],
            "beta_seg_f1": metrics["segments"]["BetaOMP"]["f1"],
            "illegal_paths": metrics["illegal_paths"],
        }
    return results


def train_candidate(
    shards_dir: Path,
    out_dir: Path,
    cfg: TrainConfig,
    *,
    verify_sha256: bool = True,
    recompute_transitive_folds: bool = True,
) -> dict[str, Any]:
    """Trains a single Stage-1 architecture on quarantined Fold-0 CV with early stopping."""
    torch.set_num_threads(cfg.threads)
    seed_everything(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0_total = time.perf_counter()
    with TopoShardCorpus(shards_dir, verify_sha256=verify_sha256) as corpus:
        train_refs, val_refs = corpus.split_train_val(
            val_fold=cfg.val_fold,
            recompute_transitive_folds=recompute_transitive_folds,
        )
        model = build_model(cfg.arch, corpus.grammar, dropout=cfg.dropout)
        footprint = estimate_weight_footprint(model)
        sampler = ClusterBalancedEpochSampler(train_refs, config=cfg.sampler, seed=cfg.seed)
        val_batches = make_eval_batches(val_refs, max_tokens_per_batch=16384, max_batch_size=32)

        # Estimate total steps for smooth warmup + cosine decay.
        sample_batches_0 = sampler.sample_epoch_batches(0)
        est_steps_per_epoch = max(1, len(sample_batches_0))
        total_steps = est_steps_per_epoch * cfg.max_epochs
        warmup_steps = est_steps_per_epoch * cfg.warmup_epochs

        optimizer = build_optimizer(model, cfg)
        history: list[dict[str, Any]] = []
        best_score = -1.0
        best_epoch = -1
        epochs_no_improve = 0
        global_step = 0
        ckpt_path = out_dir / "best.pt"

        for epoch in range(cfg.max_epochs):
            t0_ep = time.perf_counter()
            model.train()
            batches = sample_batches_0 if epoch == 0 else sampler.sample_epoch_batches(epoch)
            batch_rng = np.random.default_rng(cfg.seed + 7919 * (epoch + 1))

            loss_sum = 0.0
            n_batches = 0
            total_tokens = 0
            grad_norm_max = 0.0

            for batch_refs in batches:
                lr = compute_step_lr(global_step, total_steps, warmup_steps, cfg.lr, cfg.lr_min)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                batch = collate_protein_batch(
                    corpus,
                    batch_refs,
                    tier_weights_cfg=cfg.tier_weights,
                    dropout_cfg=cfg.modality_dropout,
                    rng=batch_rng,
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                    emissions = model.emit(batch.features, batch.lengths)
                loss = model.crf.weighted_loss(
                    emissions, batch.label_masks, batch.lengths, batch.tier_weights
                )
                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError(
                        f"Non-finite training loss ({loss.item()}) at epoch={epoch} step={global_step}"
                    )
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm))
                if not math.isfinite(grad_norm):
                    raise RuntimeError(
                        f"Non-finite gradient norm ({grad_norm}) at epoch={epoch} step={global_step}"
                    )
                optimizer.step()

                loss_sum += float(loss.item())
                n_batches += 1
                total_tokens += int(batch.lengths.sum().item())
                grad_norm_max = max(grad_norm_max, grad_norm)
                global_step += 1

            train_secs = time.perf_counter() - t0_ep
            t0_val = time.perf_counter()
            val_regimes = run_quick_val_regimes(model, corpus, val_batches, use_bf16=cfg.use_bf16)
            val_secs = time.perf_counter() - t0_val
            mean_macro_mcc = float(np.mean([v["macro_mcc"] for v in val_regimes.values()]))
            peak_rss = read_peak_rss_mib()

            ep_record = {
                "epoch": epoch + 1,
                "train_loss": loss_sum / max(1, n_batches),
                "n_batches": n_batches,
                "train_tokens": total_tokens,
                "lr_end": float(optimizer.param_groups[0]["lr"]),
                "grad_norm_max": grad_norm_max,
                "train_secs": train_secs,
                "val_secs": val_secs,
                "val_mean_macro_mcc": mean_macro_mcc,
                "val_regimes": val_regimes,
                "peak_rss_mib": peak_rss,
            }
            history.append(ep_record)

            improved = mean_macro_mcc > best_score + 1.0e-5
            if improved:
                best_score = mean_macro_mcc
                best_epoch = epoch + 1
                epochs_no_improve = 0
                atomic_save_checkpoint(
                    ckpt_path,
                    {
                        "arch": cfg.arch.value,
                        "dropout": cfg.dropout,
                        "grammar": corpus.grammar.to_manifest_dict(),
                        "model_state_dict": model.state_dict(),
                        "best_epoch": best_epoch,
                        "best_val_mean_macro_mcc": best_score,
                        "num_params": count_parameters(model),
                        "config": {
                            **asdict(cfg),
                            "arch": cfg.arch.value,
                        },
                    },
                )
            else:
                epochs_no_improve += 1

            print(
                f"[{cfg.arch.value}] ep={epoch + 1:02d}/{cfg.max_epochs} "
                f"loss={ep_record['train_loss']:.4f} "
                f"val_mean_mcc={mean_macro_mcc:.4f} "
                f"(1D={val_regimes['1D-only']['macro_mcc']:.4f}, "
                f"MSA={val_regimes['1D+MSA']['macro_mcc']:.4f}, "
                f"3D={val_regimes['1D+3D']['macro_mcc']:.4f}, "
                f"All={val_regimes['1D+MSA+3D']['macro_mcc']:.4f}) "
                f"t={train_secs:.1f}s+{val_secs:.1f}s rss={peak_rss:.0f}MiB"
                + (" *BEST*" if improved else ""),
                flush=True,
            )

            # Persist rolling log atomically after each epoch.
            summary = {
                "arch": cfg.arch.value,
                "val_fold": cfg.val_fold,
                "train_proteins": len(train_refs),
                "val_proteins": len(val_refs),
                "footprint": footprint.to_dict(),
                "class_quotas": sampler.class_quotas,
                "best_epoch": best_epoch,
                "best_val_mean_macro_mcc": best_score,
                "epochs_completed": epoch + 1,
                "total_wall_secs": time.perf_counter() - t0_total,
                "peak_rss_mib": read_peak_rss_mib(),
                "history": history,
            }
            atomic_write_json(out_dir / "train_log.json", summary)

            if epochs_no_improve >= cfg.patience:
                print(
                    f"[{cfg.arch.value}] Early stopping at epoch {epoch + 1} "
                    f"(best epoch {best_epoch}, best mean Macro MCC={best_score:.4f})",
                    flush=True,
                )
                break

        return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PVTSHD01 sorting & topology CRF model.")
    parser.add_argument("--shards-dir", type=Path, required=True, help="Directory with manifest.json and shard_*.pvtshd")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints and JSON logs")
    parser.add_argument(
        "--arch",
        type=str,
        required=True,
        choices=[a.value for a in ArchKind],
        help="Candidate architecture",
    )
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--epoch-samples", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--no-bf16", action="store_true", help="Disable CPU bfloat16 autocast")
    parser.add_argument("--skip-sha256", action="store_true", help="Skip SHA-256 verification (dev only)")
    parser.add_argument(
        "--raw-shard-folds",
        action="store_true",
        help="Use raw shard cv_fold without recomputing transitive (u30, sprot, seq_hash64) closure",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = TrainConfig(
        arch=ArchKind(args.arch),
        val_fold=args.val_fold,
        max_epochs=args.max_epochs,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        lr=args.lr,
        seed=args.seed,
        threads=args.threads,
        use_bf16=not args.no_bf16,
        sampler=SamplerConfig(epoch_samples=args.epoch_samples),
    )
    train_candidate(
        shards_dir=args.shards_dir,
        out_dir=args.out_dir,
        cfg=cfg,
        verify_sha256=not args.skip_sha256,
        recompute_transitive_folds=not args.raw_shard_folds,
    )


if __name__ == "__main__":
    main()
