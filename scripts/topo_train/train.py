# SPDX-License-Identifier: AGPL-3.0-or-later
"""CLI trainer for PVTSHD01 sorting & membrane topology models (exact fp32 partial-label CRF)."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import contextlib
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
from torch import Tensor, nn

from .constants import (
    ArchKind,
    ClassLossWeights,
    DEFAULT_CLASS_WEIGHTS,
    DEFAULT_FEATURE_CONFIG,
    DEFAULT_TIER_WEIGHTS,
    FeatureConfig,
    LabelSourceTier,
    ModalityRegime,
    PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
    STRUCT_3D_CHANNELS_V2,
    TierLossWeights,
)
from .crf import validate_min_tm_duration_aa
from .dataset import (
    ClusterBalancedEpochSampler,
    ModalityDropoutConfig,
    ProteinIndexRef,
    SamplerConfig,
    TopoShardCorpus,
    TrainFilterConfig,
    collate_protein_batch,
    filter_train_refs,
    make_eval_batches,
)
from .metrics import EvaluatedSample, evaluate_predictions
from .models import (
    TopoCrfModel,
    build_model,
    compute_gold_cleavage_aux_loss,
    compute_model_flops_and_budget,
    compute_nterm_orientation_aux_loss,
    count_parameters,
)
from .quantize import estimate_weight_footprint


class ModelEma:
    """Exact fp32 Exponential Moving Average shadow weights over trainable parameters."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        if not math.isfinite(decay) or decay <= 0.0 or decay >= 1.0:
            raise ValueError(f"EMA decay must be finite and in (0.0, 1.0), got {decay!r}")
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, Tensor] = {
            name: param.detach().to(dtype=torch.float32).clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def effective_decay(self, step: int) -> float:
        """Warmup-ramped effective EMA decay d_eff(t) = min(d, (1 + t) / (10 + t))."""
        return min(self.decay, float(1 + step) / float(10 + step))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d_eff = self.effective_decay(self.num_updates)
        one_minus_d = 1.0 - d_eff
        for name, param in model.named_parameters():
            shadow_param = self.shadow.get(name)
            if shadow_param is not None:
                shadow_param.mul_(d_eff).add_(
                    param.detach().to(dtype=torch.float32, device=shadow_param.device),
                    alpha=one_minus_d,
                )

    @contextlib.contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        """Temporarily swaps EMA shadow weights into `model`, restoring live weights in finally."""
        backups: dict[str, Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                shadow_param = self.shadow.get(name)
                if shadow_param is not None:
                    backups[name] = param.detach().clone()
                    param.copy_(shadow_param.to(dtype=param.dtype, device=param.device))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    backup = backups.get(name)
                    if backup is not None:
                        param.copy_(backup)


@dataclass(frozen=True)
class TrainConfig:
    """Immutable training configuration persisted inside checkpoints and logs."""

    arch: ArchKind
    val_fold: int = 0
    max_epochs: int = 30
    min_epochs: int = 0
    warmup_epochs: int = 2
    patience: int = 7
    ema_decay: float = 0.0
    lr: float = 2.0e-3
    lr_min: float = 5.0e-5
    weight_decay: float = 1.0e-2
    grad_clip_norm: float = 1.0
    dropout: float = 0.1
    seed: int = 42
    threads: int = 6
    use_bf16: bool = True
    feature_config: FeatureConfig = DEFAULT_FEATURE_CONFIG
    aux_cleavage_weight: float = 0.0
    min_tm_duration_aa: int = 1
    mask_silver_slab_non_tm: bool = False
    euk_tm_orientation_weight: float = 1.0
    nterm_orientation_aux_weight: float = 0.0
    dilations: tuple[int, ...] | None = None
    sampler: SamplerConfig = SamplerConfig()
    modality_dropout: ModalityDropoutConfig = ModalityDropoutConfig()
    tier_weights: TierLossWeights = DEFAULT_TIER_WEIGHTS
    class_weights: ClassLossWeights = DEFAULT_CLASS_WEIGHTS
    train_filter: TrainFilterConfig = TrainFilterConfig()

    def __post_init__(self) -> None:
        if self.max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1, got {self.max_epochs}")
        if self.min_epochs < 0:
            raise ValueError(f"min_epochs must be >= 0, got {self.min_epochs}")
        if self.warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must be >= 0, got {self.warmup_epochs}")
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}")
        if not math.isfinite(self.ema_decay) or self.ema_decay < 0.0 or self.ema_decay >= 1.0:
            raise ValueError(f"ema_decay must be finite and in [0.0, 1.0), got {self.ema_decay!r}")
        if not math.isfinite(self.lr) or not math.isfinite(self.lr_min) or self.lr_min <= 0.0 or self.lr_min > self.lr:
            raise ValueError(f"Invalid lr bounds: lr={self.lr!r}, lr_min={self.lr_min!r}")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be finite and >= 0.0, got {self.weight_decay!r}")
        if not math.isfinite(self.grad_clip_norm) or self.grad_clip_norm <= 0.0:
            raise ValueError(f"grad_clip_norm must be finite and > 0.0, got {self.grad_clip_norm!r}")
        if not math.isfinite(self.dropout) or self.dropout < 0.0 or self.dropout >= 1.0:
            raise ValueError(f"dropout must be finite and in [0.0, 1.0), got {self.dropout!r}")
        if self.threads < 1:
            raise ValueError(f"threads must be >= 1, got {self.threads}")
        if not math.isfinite(self.aux_cleavage_weight) or self.aux_cleavage_weight < 0.0:
            raise ValueError(
                f"aux_cleavage_weight must be finite and >= 0.0, got {self.aux_cleavage_weight!r}"
            )
        validate_min_tm_duration_aa(self.min_tm_duration_aa)
        if not math.isfinite(self.euk_tm_orientation_weight) or self.euk_tm_orientation_weight <= 0.0:
            raise ValueError(
                f"euk_tm_orientation_weight must be finite and > 0.0, got {self.euk_tm_orientation_weight!r}"
            )
        if (
            not math.isfinite(self.nterm_orientation_aux_weight)
            or self.nterm_orientation_aux_weight < 0.0
        ):
            raise ValueError(
                "nterm_orientation_aux_weight must be finite and >= 0.0, "
                f"got {self.nterm_orientation_aux_weight!r}"
            )
        if self.dilations is not None:
            if len(self.dilations) == 0 or any(int(d) < 1 for d in self.dilations):
                raise ValueError(f"dilations must be non-empty positive ints, got {self.dilations!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch.value,
            "val_fold": self.val_fold,
            "max_epochs": self.max_epochs,
            "min_epochs": self.min_epochs,
            "warmup_epochs": self.warmup_epochs,
            "patience": self.patience,
            "ema_decay": self.ema_decay,
            "lr": self.lr,
            "lr_min": self.lr_min,
            "weight_decay": self.weight_decay,
            "grad_clip_norm": self.grad_clip_norm,
            "dropout": self.dropout,
            "seed": self.seed,
            "threads": self.threads,
            "use_bf16": self.use_bf16,
            "feature_config": self.feature_config.to_dict(),
            "aux_cleavage_weight": self.aux_cleavage_weight,
            "min_tm_duration_aa": self.min_tm_duration_aa,
            "mask_silver_slab_non_tm": self.mask_silver_slab_non_tm,
            "euk_tm_orientation_weight": self.euk_tm_orientation_weight,
            "nterm_orientation_aux_weight": self.nterm_orientation_aux_weight,
            "dilations": list(self.dilations) if self.dilations is not None else None,
            "sampler": asdict(self.sampler),
            "modality_dropout": asdict(self.modality_dropout),
            "tier_weights": asdict(self.tier_weights),
            "class_weights": asdict(self.class_weights),
            "train_filter": self.train_filter.to_dict(),
        }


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
    feature_cfg: FeatureConfig = DEFAULT_FEATURE_CONFIG,
) -> dict[str, dict[str, Any]]:
    """Evaluates Fold-0 validation batches across all 4 regimes for checkpoint selection."""
    model.eval()
    results: dict[str, dict[str, Any]] = {}
    for regime in ModalityRegime:
        samples: list[EvaluatedSample] = []
        for batch_refs in val_batches:
            batch = collate_protein_batch(
                corpus, batch_refs, regime=regime, feature_cfg=feature_cfg
            )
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
    """Trains a v1 or v2 candidate architecture on quarantined CV folds with early stopping."""
    torch.set_num_threads(cfg.threads)
    seed_everything(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0_total = time.perf_counter()
    with TopoShardCorpus(shards_dir, verify_sha256=verify_sha256) as corpus:
        raw_train_refs, val_refs = corpus.split_train_val(
            val_fold=cfg.val_fold,
            recompute_transitive_folds=recompute_transitive_folds,
        )
        # Training-split-only runtime filter: NEVER filter val_refs.
        train_refs, train_filter_stats = filter_train_refs(raw_train_refs, cfg.train_filter)
        in_channels, effective_s3d, *_ = cfg.feature_config.resolve_for_shard_channels(
            corpus.struct3d_channels
        )
        effective_feature_cfg = FeatureConfig(
            use_slab_channels=(effective_s3d == STRUCT_3D_CHANNELS_V2),
            use_biophys_1d=cfg.feature_config.use_biophys_1d,
        )
        use_aux_head = cfg.aux_cleavage_weight > 0.0
        model = build_model(
            cfg.arch,
            corpus.grammar,
            in_channels=in_channels,
            dropout=cfg.dropout,
            dilations=cfg.dilations,
            use_aux_cleavage_head=use_aux_head,
            min_tm_duration_aa=cfg.min_tm_duration_aa,
        )
        ema = ModelEma(model, decay=cfg.ema_decay) if cfg.ema_decay > 0.0 else None
        footprint = estimate_weight_footprint(model)
        compute_budget = compute_model_flops_and_budget(model, seq_len=400)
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
        summary: dict[str, Any] = {}

        for epoch in range(cfg.max_epochs):
            t0_ep = time.perf_counter()
            model.train()
            batches = sample_batches_0 if epoch == 0 else sampler.sample_epoch_batches(epoch)
            batch_rng = np.random.default_rng(cfg.seed + 7919 * (epoch + 1))

            loss_sum = 0.0
            aux_loss_sum = 0.0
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
                    class_weights_cfg=cfg.class_weights,
                    dropout_cfg=cfg.modality_dropout,
                    rng=batch_rng,
                    feature_cfg=effective_feature_cfg,
                    mask_silver_slab_non_tm=cfg.mask_silver_slab_non_tm,
                    min_tm_duration_aa=cfg.min_tm_duration_aa,
                    euk_tm_orientation_weight=cfg.euk_tm_orientation_weight,
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                    if use_aux_head:
                        emissions, aux_logits = model.emit_with_aux(batch.features, batch.lengths)
                    else:
                        emissions = model.emit(batch.features, batch.lengths)
                        aux_logits = None
                crf_loss = model.crf.weighted_loss(
                    emissions, batch.label_masks, batch.lengths, batch.tier_weights
                )
                loss = crf_loss
                if use_aux_head and aux_logits is not None:
                    aux_loss = compute_gold_cleavage_aux_loss(
                        aux_logits,
                        batch.gold_cleavage_targets,
                        batch.lengths,
                        batch.tier_weights,
                    )
                    loss = loss + cfg.aux_cleavage_weight * aux_loss
                    aux_loss_sum += float(aux_loss.item())
                if cfg.nterm_orientation_aux_weight > 0.0:
                    orient_aux = compute_nterm_orientation_aux_loss(
                        emissions,
                        batch.nterm_orient_targets,
                        batch.tier_weights,
                    )
                    loss = loss + cfg.nterm_orientation_aux_weight * orient_aux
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
                if ema is not None:
                    ema.update(model)

                loss_sum += float(loss.item())
                n_batches += 1
                total_tokens += int(batch.lengths.sum().item())
                grad_norm_max = max(grad_norm_max, grad_norm)
                global_step += 1

            train_secs = time.perf_counter() - t0_ep
            t0_val = time.perf_counter()
            eval_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
            with eval_ctx:
                val_regimes = run_quick_val_regimes(
                    model,
                    corpus,
                    val_batches,
                    use_bf16=cfg.use_bf16,
                    feature_cfg=effective_feature_cfg,
                )
                val_secs = time.perf_counter() - t0_val
                mean_macro_mcc = float(np.mean([v["macro_mcc"] for v in val_regimes.values()]))
                peak_rss = read_peak_rss_mib()

                improved = mean_macro_mcc > best_score + 1.0e-5
                if improved:
                    best_score = mean_macro_mcc
                    best_epoch = epoch + 1
                    epochs_no_improve = 0
                    atomic_save_checkpoint(
                        ckpt_path,
                        {
                            "arch": cfg.arch.value,
                            "in_channels": in_channels,
                            "feature_config": effective_feature_cfg.to_dict(),
                            "dilations": list(model.dilations) if model.dilations else None,
                            "use_aux_cleavage_head": use_aux_head,
                            "min_tm_duration_aa": model.min_tm_duration_aa,
                            "dropout": cfg.dropout,
                            "grammar": corpus.grammar.to_manifest_dict(),
                            "model_state_dict": model.state_dict(),
                            "best_epoch": best_epoch,
                            "best_val_mean_macro_mcc": best_score,
                            "num_params": count_parameters(model),
                            "compute_budget": compute_budget.to_dict(),
                            "ema_decay": cfg.ema_decay,
                            "ema_steps": ema.num_updates if ema is not None else 0,
                            "config": cfg.to_dict(),
                        },
                    )
                else:
                    epochs_no_improve += 1

            ep_record = {
                "epoch": epoch + 1,
                "train_loss": loss_sum / max(1, n_batches),
                "train_aux_cleave_loss": aux_loss_sum / max(1, n_batches),
                "n_batches": n_batches,
                "train_tokens": total_tokens,
                "lr_end": float(optimizer.param_groups[0]["lr"]),
                "grad_norm_max": grad_norm_max,
                "train_secs": train_secs,
                "val_secs": val_secs,
                "val_mean_macro_mcc": mean_macro_mcc,
                "val_regimes": val_regimes,
                "peak_rss_mib": peak_rss,
                "ema_steps": ema.num_updates if ema is not None else 0,
            }
            history.append(ep_record)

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
                "in_channels": in_channels,
                "feature_config": effective_feature_cfg.to_dict(),
                "dilations": list(model.dilations) if model.dilations else None,
                "use_aux_cleavage_head": use_aux_head,
                "min_tm_duration_aa": model.min_tm_duration_aa,
                "val_fold": cfg.val_fold,
                "train_proteins": len(train_refs),
                "raw_train_proteins": len(raw_train_refs),
                "val_proteins": len(val_refs),
                "train_filter_stats": train_filter_stats,
                "ema_decay": cfg.ema_decay,
                "ema_steps": ema.num_updates if ema is not None else 0,
                "config": cfg.to_dict(),
                "footprint": footprint.to_dict(),
                "compute_budget": compute_budget.to_dict(),
                "class_quotas": sampler.class_quotas,
                "best_epoch": best_epoch,
                "best_val_mean_macro_mcc": best_score,
                "epochs_completed": epoch + 1,
                "total_wall_secs": time.perf_counter() - t0_total,
                "peak_rss_mib": read_peak_rss_mib(),
                "history": history,
            }
            atomic_write_json(out_dir / "train_log.json", summary)

            if (epoch + 1) >= cfg.min_epochs and epochs_no_improve >= cfg.patience:
                print(
                    f"[{cfg.arch.value}] Early stopping at epoch {epoch + 1} "
                    f"(min_epochs={cfg.min_epochs}, best epoch {best_epoch}, "
                    f"best mean Macro MCC={best_score:.4f})",
                    flush=True,
                )
                break

        return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
    parser.add_argument("--min-epochs", type=int, default=0, help="Minimum completed epochs before early stopping")
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--ema-decay", type=float, default=0.0, help="EMA shadow weight decay in (0, 1); 0 disables EMA")
    parser.add_argument("--epoch-samples", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--lr-min", type=float, default=5.0e-5)
    parser.add_argument("--p-drop-msa", type=float, default=0.50, help="Whole-protein MSA dropout probability")
    parser.add_argument("--p-drop-3d", type=float, default=0.50, help="Whole-protein 3D dropout probability")
    parser.add_argument("--p-span-mask-3d", type=float, default=0.30, help="Contiguous 3D span masking probability")
    parser.add_argument(
        "--p-nterm-mask-3d",
        type=float,
        default=0.0,
        help="Dedicated class-independent N-terminal 3D prefix masking probability on active-3D chains",
    )
    parser.add_argument(
        "--p-drop-slab",
        type=float,
        default=0.0,
        help="Independent slab-channel (ch6..9) dropout probability on active-3D PVTSHD02 chains",
    )
    parser.add_argument(
        "--silver-slab-mask-slab-conf-prob",
        type=float,
        default=0.0,
        help="Probability of masking ch8..9 slab confidence on SilverSlab3d rows when slab is active",
    )
    parser.add_argument(
        "--silver-slab-mask-slab-conf",
        action="store_true",
        help="Shorthand for --silver-slab-mask-slab-conf-prob 1.0",
    )
    parser.add_argument(
        "--use-biophys-1d",
        action="store_true",
        help="Append 18 deterministic pure-Rust-portable 1D biophysical feature channels",
    )
    parser.add_argument(
        "--disable-slab-channels",
        action="store_true",
        help="Slice PVTSHD02 3D features down to v1 6 channels (59-dim data-only control)",
    )
    parser.add_argument(
        "--aux-cleavage-weight",
        type=float,
        default=0.0,
        help="Training-only Gold269-exact cleavage boundary auxiliary CE loss weight (0 disables)",
    )
    parser.add_argument(
        "--min-tm-duration",
        type=int,
        default=PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
        help="Minimum contiguous AlphaTM helix duration in semi-Markov CRF (1=first-order, 10=v3 default)",
    )
    parser.add_argument(
        "--mask-silver-slab-non-tm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable topology-disjoint partial-label masking of unannotated SilverSlab3d non-TM regions",
    )
    parser.add_argument(
        "--euk-tm-orientation-weight",
        type=float,
        default=1.5,
        help="Multiplicative training loss weight for eukaryotic oriented AlphaTM chains",
    )
    parser.add_argument(
        "--nterm-orientation-aux-weight",
        type=float,
        default=0.25,
        help="Training-only Inside/Outside auxiliary CE loss weight on pre-TM1 oriented AlphaTM loops (0 disables)",
    )
    parser.add_argument(
        "--euk-oriented-alpha-tm-boost",
        type=float,
        default=2.0,
        help="Within-AlphaTM cluster boost for eukaryotic oriented TOPO_DOM clusters",
    )
    parser.add_argument(
        "--euk-alpha-tm-boost",
        type=float,
        default=1.5,
        help="Within-AlphaTM cluster boost for eukaryotic AlphaTM clusters",
    )
    parser.add_argument(
        "--beta-omp-curated-boost",
        type=float,
        default=3.0,
        help="Within-BetaOMP cluster boost for Gold269/SilverNonRule curated clusters",
    )
    parser.add_argument(
        "--tat-curated-boost",
        type=float,
        default=2.0,
        help="Within-Tat cluster boost for Gold269/SilverNonRule curated clusters",
    )
    parser.add_argument(
        "--dilations",
        type=str,
        default=None,
        help="Optional comma-separated Conv1D dilation schedule override (e.g. 1,2,4,8,16,48)",
    )
    parser.add_argument("--silver-slab-weight", type=float, default=0.35, help="Loss weight for SilverSlab3d tier")
    parser.add_argument(
        "--min-alpha-slab-score",
        type=float,
        default=12.0,
        help="Training-only minimum dimensionless slab_orientation_score for SilverSlab3d AlphaTM records",
    )
    parser.add_argument("--globular-weight", type=float, default=1.0, help="Class loss weight multiplier for Globular")
    parser.add_argument(
        "--beta-omp-boost",
        type=float,
        default=1.0,
        help="Sampling quota multiplier for BetaOMP in ClusterBalancedEpochSampler",
    )
    parser.add_argument(
        "--beta-omp-weight",
        type=float,
        default=1.0,
        help="Class loss weight multiplier for BetaOMP",
    )
    parser.add_argument(
        "--tat-boost",
        type=float,
        default=1.0,
        help="Sampling quota multiplier for Tat in ClusterBalancedEpochSampler",
    )
    parser.add_argument(
        "--tat-weight",
        type=float,
        default=1.0,
        help="Class loss weight multiplier for Tat",
    )
    parser.add_argument(
        "--mtp-boost",
        type=float,
        default=1.0,
        help="Sampling quota multiplier for mTP in ClusterBalancedEpochSampler",
    )
    parser.add_argument(
        "--mtp-weight",
        type=float,
        default=1.0,
        help="Class loss weight multiplier for mTP",
    )
    parser.add_argument(
        "--exclude-silver-lipobox",
        action="store_true",
        help="Exclude SilverLipoboxMotif records from training split only (val fold unchanged)",
    )
    parser.add_argument(
        "--exclude-silver-tat",
        action="store_true",
        help="Exclude SilverTatSprot records from training split only (val fold unchanged)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--no-bf16", action="store_true", help="Disable CPU bfloat16 autocast")
    parser.add_argument("--skip-sha256", action="store_true", help="Skip SHA-256 verification (dev only)")
    parser.add_argument(
        "--raw-shard-folds",
        action="store_true",
        help="Use raw shard cv_fold without recomputing transitive (u30, sprot, seq_hash64) closure",
    )
    return parser.parse_args(argv)


def build_train_config_from_args(args: argparse.Namespace) -> TrainConfig:
    """Assembles a validated immutable TrainConfig from parsed CLI arguments."""
    excluded: set[LabelSourceTier] = set()
    if args.exclude_silver_lipobox:
        excluded.add(LabelSourceTier.SILVER_LIPOBOX_MOTIF)
    if args.exclude_silver_tat:
        excluded.add(LabelSourceTier.SILVER_TAT_SPROT)

    silver_mask_prob = float(args.silver_slab_mask_slab_conf_prob)
    if args.silver_slab_mask_slab_conf and silver_mask_prob == 0.0:
        silver_mask_prob = 1.0

    dilations_override: tuple[int, ...] | None = None
    if args.dilations is not None:
        parts = [p.strip() for p in str(args.dilations).split(",") if p.strip()]
        dilations_override = tuple(int(p) for p in parts)

    return TrainConfig(
        arch=ArchKind(args.arch),
        val_fold=args.val_fold,
        max_epochs=args.max_epochs,
        min_epochs=args.min_epochs,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        ema_decay=args.ema_decay,
        lr=args.lr,
        lr_min=args.lr_min,
        seed=args.seed,
        threads=args.threads,
        use_bf16=not args.no_bf16,
        feature_config=FeatureConfig(
            use_slab_channels=not args.disable_slab_channels,
            use_biophys_1d=bool(args.use_biophys_1d),
        ),
        aux_cleavage_weight=float(args.aux_cleavage_weight),
        min_tm_duration_aa=int(args.min_tm_duration),
        mask_silver_slab_non_tm=bool(args.mask_silver_slab_non_tm),
        euk_tm_orientation_weight=float(args.euk_tm_orientation_weight),
        nterm_orientation_aux_weight=float(args.nterm_orientation_aux_weight),
        dilations=dilations_override,
        sampler=SamplerConfig(
            epoch_samples=args.epoch_samples,
            euk_oriented_alpha_tm_cluster_boost=float(args.euk_oriented_alpha_tm_boost),
            euk_alpha_tm_cluster_boost=float(args.euk_alpha_tm_boost),
            beta_omp_curated_cluster_boost=float(args.beta_omp_curated_boost),
            tat_curated_cluster_boost=float(args.tat_curated_boost),
            beta_omp_quota_boost=args.beta_omp_boost,
            tat_quota_boost=args.tat_boost,
            mtp_quota_boost=args.mtp_boost,
        ),
        modality_dropout=ModalityDropoutConfig(
            p_drop_msa=args.p_drop_msa,
            p_drop_3d=args.p_drop_3d,
            p_span_mask_3d=args.p_span_mask_3d,
            p_nterm_mask_3d=args.p_nterm_mask_3d,
            p_drop_slab=args.p_drop_slab,
            silver_slab_mask_slab_conf_prob=silver_mask_prob,
        ),
        tier_weights=TierLossWeights(silver_slab_3d=args.silver_slab_weight),
        class_weights=ClassLossWeights(
            globular=args.globular_weight,
            beta_omp=args.beta_omp_weight,
            tat=args.tat_weight,
            mtp=args.mtp_weight,
        ),
        train_filter=TrainFilterConfig(
            min_alpha_slab_score=args.min_alpha_slab_score,
            excluded_tiers=frozenset(excluded),
        ),
    )


def main() -> None:
    args = _parse_args()
    cfg = build_train_config_from_args(args)
    train_candidate(
        shards_dir=args.shards_dir,
        out_dir=args.out_dir,
        cfg=cfg,
        verify_sha256=not args.skip_sha256,
        recompute_transitive_folds=not args.raw_shard_folds,
    )


if __name__ == "__main__":
    main()
