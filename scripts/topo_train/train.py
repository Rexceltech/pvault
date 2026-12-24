# SPDX-License-Identifier: AGPL-3.0-or-later
"""CLI trainer for PVTSHD01/02/03 sorting & membrane topology models (13/23-state CRF + LUPI aux heads)."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import resource
import time
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import torch
from torch import Tensor, nn

from .augment import (
    DEFAULT_AUGMENT_CONFIG,
    V4_TRAIN_AUGMENT_CONFIG,
    V5_TRAIN_AUGMENT_CONFIG,
    AugmentConfig,
    AugmentConfigDict,
)
from .constants import (
    DEFAULT_CLASS_WEIGHTS,
    DEFAULT_FEATURE_CONFIG,
    DEFAULT_TIER_WEIGHTS,
    PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK,
    PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
    PVTOPO_MAX_BIGRU_HIDDEN,
    STRUCT_3D_CHANNELS_V2,
    ArchKind,
    ClassLossWeights,
    FeatureConfig,
    FeatureConfigDict,
    LabelSourceTier,
    ModalityRegime,
    TierLossWeights,
)
from .crf import CrfGrammar, CrfGrammarDict, validate_min_tm_duration_aa
from .dataset import (
    DEFAULT_MODALITY_DROPOUT_CONFIG,
    DEFAULT_SAMPLER_CONFIG,
    DEFAULT_TRAIN_FILTER_CONFIG,
    ClusterBalancedEpochSampler,
    ModalityDropoutConfig,
    ProteinIndexRef,
    SamplerConfig,
    TopoShardCorpus,
    TrainFilterConfig,
    TrainFilterConfigDict,
    TrainFilterStatsDict,
    collate_protein_batch,
    filter_train_refs,
    make_eval_batches,
)
from .metrics import EvaluatedSample, evaluate_predictions
from .models import (
    ModelComputeBudgetDict,
    TopoCrfModel,
    build_model,
    compute_gold_cleavage_aux_loss,
    compute_loc10_memassoc_loss,
    compute_lupi_aux_loss,
    compute_model_flops_and_budget,
    compute_nterm_orientation_aux_loss,
    count_parameters,
)
from .profiler import EpochOneProfiler
from .quantize import WeightFootprintDict, estimate_weight_footprint


class QuickValRegimeDict(TypedDict):
    """Compact per-regime validation metrics tracked per training epoch."""

    macro_mcc: float
    globular_fpr: float
    topo_dom_acc: float
    alpha_seg_f1: float
    beta_seg_f1: float
    cleavage_site_exact_match: float
    wt_spase_i_false_block_rate: float
    illegal_paths: int


class EpochRecordDict(TypedDict):
    """Per-epoch training & validation telemetry record."""

    epoch: int
    train_loss: float
    train_aux_cleave_loss: float
    train_lupi_loss: float
    train_loc10_loss: float
    train_memassoc4_loss: float
    n_batches: int
    train_tokens: int
    lr_end: float
    grad_norm_max: float
    train_secs: float
    val_secs: float
    val_mean_macro_mcc: float
    val_regimes: dict[str, QuickValRegimeDict]
    peak_rss_mib: float
    ema_steps: int


class TrainConfigDict(TypedDict):
    """Typed JSON representation of TrainConfig."""

    arch: str
    val_fold: int
    max_epochs: int
    min_epochs: int
    warmup_epochs: int
    patience: int
    ema_decay: float
    lr: float
    lr_min: float
    weight_decay: float
    grad_clip_norm: float
    dropout: float
    seed: int
    threads: int
    use_bf16: bool
    feature_config: FeatureConfigDict
    use_latent_cs_crf: bool
    use_multiscale_stem: bool
    use_tax_crf_bias: bool
    use_loc10_head: bool
    bigru_hidden: int
    loc_head_bottleneck: int
    loc_head_dropout: float
    use_loc_global_ctx: bool
    detach_loc10_trunk: bool
    use_state18_decode: bool
    loc10_loss_weight: float
    memassoc4_loss_weight: float
    aux_cleavage_weight: float
    lupi_aux_weight: float
    min_tm_duration_aa: int
    mask_silver_slab_non_tm: bool
    euk_tm_orientation_weight: float
    nterm_orientation_aux_weight: float
    dilations: list[int] | None
    sampler: dict[str, int | float]
    modality_dropout: dict[str, int | float]
    augment: AugmentConfigDict
    tier_weights: dict[str, float]
    class_weights: dict[str, float]
    train_filter: TrainFilterConfigDict


class CheckpointPayload(TypedDict):
    """Typed contract persisted to best.pt checkpoints."""

    arch: str
    in_channels: int
    feature_config: FeatureConfigDict
    dilations: list[int] | None
    use_latent_cs_crf: bool
    use_multiscale_stem: bool
    use_tax_crf_bias: bool
    use_loc10_head: bool
    bigru_hidden: int
    loc_head_bottleneck: int
    use_state18_decode: bool
    use_aux_cleavage_head: bool
    use_lupi_aux_heads: bool
    min_tm_duration_aa: int
    dropout: float
    grammar: CrfGrammarDict
    model_state_dict: dict[str, Tensor]
    best_epoch: int
    best_val_mean_macro_mcc: float
    num_params: int
    compute_budget: ModelComputeBudgetDict
    ema_decay: float
    ema_steps: int
    config: TrainConfigDict


class TrainSummaryDict(TypedDict):
    """Typed summary returned by train_candidate and written to train_log.json."""

    arch: str
    in_channels: int
    feature_config: FeatureConfigDict
    dilations: list[int] | None
    use_latent_cs_crf: bool
    use_multiscale_stem: bool
    use_aux_cleavage_head: bool
    use_lupi_aux_heads: bool
    min_tm_duration_aa: int
    fast_val_until_epoch: int
    val_fold: int
    train_proteins: int
    raw_train_proteins: int
    val_proteins: int
    train_filter_stats: TrainFilterStatsDict
    ema_decay: float
    ema_steps: int
    config: TrainConfigDict
    footprint: WeightFootprintDict
    compute_budget: ModelComputeBudgetDict
    class_quotas: dict[int, int]
    best_epoch: int
    best_val_mean_macro_mcc: float
    epochs_completed: int
    total_wall_secs: float
    peak_rss_mib: float
    history: list[EpochRecordDict]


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


@dataclass(frozen=True, slots=True)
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
    use_latent_cs_crf: bool = False
    use_multiscale_stem: bool = False
    use_tax_crf_bias: bool = False
    use_loc10_head: bool = False
    bigru_hidden: int = 0
    loc_head_bottleneck: int = PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK
    loc_head_dropout: float = 0.0
    use_loc_global_ctx: bool = False
    detach_loc10_trunk: bool = False
    use_state18_decode: bool = False
    loc10_loss_weight: float = 0.0
    memassoc4_loss_weight: float = 0.0
    aux_cleavage_weight: float = 0.0
    profile_steps: int = 0
    fast_val_until_epoch: int = 0
    lupi_aux_weight: float = 0.0
    min_tm_duration_aa: int = 1
    mask_silver_slab_non_tm: bool = False
    euk_tm_orientation_weight: float = 1.0
    nterm_orientation_aux_weight: float = 0.0
    dilations: tuple[int, ...] | None = None
    sampler: SamplerConfig = DEFAULT_SAMPLER_CONFIG
    modality_dropout: ModalityDropoutConfig = DEFAULT_MODALITY_DROPOUT_CONFIG
    augment: AugmentConfig = DEFAULT_AUGMENT_CONFIG
    tier_weights: TierLossWeights = DEFAULT_TIER_WEIGHTS
    class_weights: ClassLossWeights = DEFAULT_CLASS_WEIGHTS
    train_filter: TrainFilterConfig = DEFAULT_TRAIN_FILTER_CONFIG

    def __post_init__(self) -> None:
        if self.max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1, got {self.max_epochs}")
        if self.min_epochs < 0:
            raise ValueError(f"min_epochs must be >= 0, got {self.min_epochs}")
        if self.warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must be >= 0, got {self.warmup_epochs}")
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}")
        if self.fast_val_until_epoch < 0:
            raise ValueError(
                f"fast_val_until_epoch must be >= 0, got {self.fast_val_until_epoch}"
            )
        if not math.isfinite(self.ema_decay) or self.ema_decay < 0.0 or self.ema_decay >= 1.0:
            raise ValueError(f"ema_decay must be finite and in [0.0, 1.0), got {self.ema_decay!r}")
        if (
            not math.isfinite(self.lr)
            or not math.isfinite(self.lr_min)
            or self.lr_min <= 0.0
            or self.lr_min > self.lr
        ):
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
        if not math.isfinite(self.lupi_aux_weight) or self.lupi_aux_weight < 0.0:
            raise ValueError(
                f"lupi_aux_weight must be finite and >= 0.0, got {self.lupi_aux_weight!r}"
            )
        if not math.isfinite(self.loc10_loss_weight) or self.loc10_loss_weight < 0.0:
            raise ValueError(
                f"loc10_loss_weight must be finite and >= 0.0, got {self.loc10_loss_weight!r}"
            )
        if not math.isfinite(self.memassoc4_loss_weight) or self.memassoc4_loss_weight < 0.0:
            raise ValueError(
                f"memassoc4_loss_weight must be finite and >= 0.0, got {self.memassoc4_loss_weight!r}"
            )
        if self.bigru_hidden < 0 or self.bigru_hidden > PVTOPO_MAX_BIGRU_HIDDEN:
            raise ValueError(
                f"bigru_hidden must be in 0..={PVTOPO_MAX_BIGRU_HIDDEN}, got {self.bigru_hidden}"
            )
        if self.loc_head_bottleneck < 1 or self.loc_head_bottleneck > 255:
            raise ValueError(
                f"loc_head_bottleneck must be in 1..=255, got {self.loc_head_bottleneck}"
            )
        if (
            not math.isfinite(self.loc_head_dropout)
            or self.loc_head_dropout < 0.0
            or self.loc_head_dropout >= 1.0
        ):
            raise ValueError(
                f"loc_head_dropout must be finite and in [0.0, 1.0), got {self.loc_head_dropout!r}"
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
        if self.dilations is not None and (
            len(self.dilations) == 0 or any(int(d) < 1 for d in self.dilations)
        ):
            raise ValueError(f"dilations must be non-empty positive ints, got {self.dilations!r}")

    def to_dict(self) -> TrainConfigDict:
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
            "use_latent_cs_crf": self.use_latent_cs_crf,
            "use_multiscale_stem": self.use_multiscale_stem,
            "use_tax_crf_bias": self.use_tax_crf_bias,
            "use_loc10_head": self.use_loc10_head,
            "bigru_hidden": self.bigru_hidden,
            "loc_head_bottleneck": self.loc_head_bottleneck,
            "loc_head_dropout": self.loc_head_dropout,
            "use_loc_global_ctx": self.use_loc_global_ctx,
            "detach_loc10_trunk": self.detach_loc10_trunk,
            "use_state18_decode": self.use_state18_decode,
            "loc10_loss_weight": self.loc10_loss_weight,
            "memassoc4_loss_weight": self.memassoc4_loss_weight,
            "aux_cleavage_weight": self.aux_cleavage_weight,
            "lupi_aux_weight": self.lupi_aux_weight,
            "min_tm_duration_aa": self.min_tm_duration_aa,
            "mask_silver_slab_non_tm": self.mask_silver_slab_non_tm,
            "euk_tm_orientation_weight": self.euk_tm_orientation_weight,
            "nterm_orientation_aux_weight": self.nterm_orientation_aux_weight,
            "dilations": list(self.dilations) if self.dilations is not None else None,
            "sampler": asdict(self.sampler),
            "modality_dropout": asdict(self.modality_dropout),
            "augment": self.augment.to_dict(),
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


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically writes JSON via sibling .tmp_* + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".tmp_{path.name}")
    data = (json.dumps(payload, indent=2, sort_keys=False) + "\n").encode("utf-8")
    try:
        with tmp_path.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_save_checkpoint(path: Path, payload: CheckpointPayload) -> None:
    """Atomically writes a PyTorch checkpoint via sibling .tmp_* + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".tmp_{path.name}")
    try:
        with tmp_path.open("wb") as handle:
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


def compute_step_lr(
    step: int, total_steps: int, warmup_steps: int, lr_max: float, lr_min: float
) -> float:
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
    regimes: tuple[ModalityRegime, ...] = tuple(ModalityRegime),
    use_state18_decode: bool = False,
) -> dict[str, QuickValRegimeDict]:
    """Evaluates validation batches across the requested regimes for checkpoint selection."""
    model.eval()
    results: dict[str, QuickValRegimeDict] = {}
    eval_grammar = CrfGrammar.canonical()
    for regime in regimes:
        samples: list[EvaluatedSample] = []
        for batch_refs in val_batches:
            batch = collate_protein_batch(
                corpus,
                batch_refs,
                regime=regime,
                feature_cfg=feature_cfg,
                active_grammar=model.crf.grammar,
            )
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
                emissions = model.emit(batch.features, batch.lengths)
            if use_state18_decode and model.use_latent_cs_crf:
                paths, _, _, _ = model.crf.posterior_viterbi_decode_state18(
                    emissions, batch.lengths, lineage_tax6=batch.lineage_tax6
                )
            else:
                paths = model.crf.viterbi_decode_canon13(
                    emissions, batch.lengths, lineage_tax6=batch.lineage_tax6
                )
            for ref, path in zip(batch.refs, paths, strict=True):
                if not ref.has_topology_crf:
                    continue
                aa_u8, lmask, _, _, _ = corpus.slice_protein_views(ref)
                samples.append(
                    EvaluatedSample(
                        ref=ref, label_masks=lmask.copy(), pred_path=path, aa_u8=aa_u8.copy()
                    )
                )
        metrics = evaluate_predictions(samples, eval_grammar)
        results[regime.value] = {
            "macro_mcc": metrics["macro_mcc"],
            "globular_fpr": metrics["globular_fpr"],
            "topo_dom_acc": metrics["oriented_topo_dom"]["residue_accuracy"],
            "alpha_seg_f1": metrics["segments"]["AlphaTM"]["f1"],
            "beta_seg_f1": metrics["segments"]["BetaOMP"]["f1"],
            "cleavage_site_exact_match": metrics["cleavage_site_exact_match"],
            "wt_spase_i_false_block_rate": metrics["wt_spase_i_false_block_rate"],
            "illegal_paths": metrics["illegal_paths"],
        }
    return results


def train_candidate(
    shards_dir: Path,
    out_dir: Path,
    cfg: TrainConfig,
    *,
    verify_sha256: bool = True,
    recompute_transitive_folds: bool | None = None,
) -> TrainSummaryDict:
    """Trains a candidate architecture on quarantined CV folds with early stopping."""
    torch.set_num_threads(cfg.threads)
    seed_everything(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0_total = time.perf_counter()
    with TopoShardCorpus(shards_dir, verify_sha256=verify_sha256) as corpus:
        raw_train_refs, val_refs = corpus.split_train_val(
            val_fold=cfg.val_fold,
            recompute_transitive_folds=recompute_transitive_folds,
        )
        train_refs, train_filter_stats = filter_train_refs(
            raw_train_refs,
            cfg.train_filter,
            min_sorting_cleavage_for_latent23=cfg.use_latent_cs_crf,
        )
        layout = cfg.feature_config.resolve_layout(
            corpus.struct3d_channels, format_version=corpus.format_version
        )
        in_channels = layout.feature_dim
        effective_s3d = layout.effective_s3d_ch
        effective_feature_cfg = FeatureConfig(
            use_slab_channels=(effective_s3d == STRUCT_3D_CHANNELS_V2),
            use_biophys_1d=cfg.feature_config.use_biophys_1d,
            use_lineage_tax6=cfg.feature_config.use_lineage_tax6,
            use_continuous_neff=cfg.feature_config.use_continuous_neff,
            use_pssm_profile_feats=cfg.feature_config.use_pssm_profile_feats,
            use_v5_motifs=cfg.feature_config.use_v5_motifs,
        )
        active_grammar = CrfGrammar.latent23() if cfg.use_latent_cs_crf else corpus.grammar
        use_aux_head = cfg.aux_cleavage_weight > 0.0
        use_lupi_heads = cfg.lupi_aux_weight > 0.0

        model = build_model(
            cfg.arch,
            active_grammar,
            in_channels=in_channels,
            dropout=cfg.dropout,
            dilations=cfg.dilations,
            use_multiscale_stem=cfg.use_multiscale_stem,
            use_aux_cleavage_head=use_aux_head,
            use_lupi_aux_heads=use_lupi_heads,
            min_tm_duration_aa=cfg.min_tm_duration_aa,
            use_tax_crf_bias=cfg.use_tax_crf_bias,
            use_loc10_head=cfg.use_loc10_head,
            bigru_hidden=cfg.bigru_hidden,
            loc_head_bottleneck=cfg.loc_head_bottleneck,
            loc_head_dropout=cfg.loc_head_dropout,
            use_loc_global_ctx=cfg.use_loc_global_ctx,
        )
        ema = ModelEma(model, decay=cfg.ema_decay) if cfg.ema_decay > 0.0 else None
        footprint = estimate_weight_footprint(model)
        compute_budget = compute_model_flops_and_budget(model, seq_len=400)
        sampler = ClusterBalancedEpochSampler(train_refs, config=cfg.sampler, seed=cfg.seed)
        val_topo_refs = [r for r in val_refs if r.has_topology_crf]
        val_batches = make_eval_batches(
            val_topo_refs if val_topo_refs else val_refs,
            max_tokens_per_batch=16384,
            max_batch_size=32,
        )

        sample_batches_0 = sampler.sample_epoch_batches(0)
        est_steps_per_epoch = max(1, len(sample_batches_0))
        total_steps = est_steps_per_epoch * cfg.max_epochs
        warmup_steps = est_steps_per_epoch * cfg.warmup_epochs

        optimizer = build_optimizer(model, cfg)
        history: list[EpochRecordDict] = []
        best_score = -1.0
        best_epoch = -1
        epochs_no_improve = 0
        global_step = 0
        ckpt_path = out_dir / "best.pt"
        summary: TrainSummaryDict | None = None
        epoch1_prof = EpochOneProfiler(
            out_dir=out_dir,
            profile_steps=cfg.profile_steps,
            steps_in_epoch=est_steps_per_epoch,
        )
        loop_ok = False
        try:
            for epoch in range(cfg.max_epochs):
                t0_ep = time.perf_counter()
                model.train()
                batches = sample_batches_0 if epoch == 0 else sampler.sample_epoch_batches(epoch)
                batch_rng = np.random.default_rng(cfg.seed + 7919 * (epoch + 1))

                loss_sum = 0.0
                aux_loss_sum = 0.0
                lupi_loss_sum = 0.0
                loc10_loss_sum = 0.0
                mem4_loss_sum = 0.0
                n_batches = 0
                total_tokens = 0
                grad_norm_max = 0.0

                for batch_refs in batches:
                    lr = compute_step_lr(global_step, total_steps, warmup_steps, cfg.lr, cfg.lr_min)
                    for group in optimizer.param_groups:
                        group["lr"] = lr

                    with (
                        torch.profiler.record_function("topo/collate")
                        if epoch1_prof.active
                        else contextlib.nullcontext()
                    ):
                        batch = collate_protein_batch(
                            corpus,
                            batch_refs,
                            tier_weights_cfg=cfg.tier_weights,
                            class_weights_cfg=cfg.class_weights,
                            dropout_cfg=cfg.modality_dropout,
                            augment_cfg=cfg.augment if cfg.augment.any_enabled else None,
                            rng=batch_rng,
                            feature_cfg=effective_feature_cfg,
                            mask_silver_slab_non_tm=cfg.mask_silver_slab_non_tm,
                            min_tm_duration_aa=cfg.min_tm_duration_aa,
                            euk_tm_orientation_weight=cfg.euk_tm_orientation_weight,
                            active_grammar=active_grammar,
                            chimera_tm_pool=sampler.chimera_tm_pool,
                        )
                    optimizer.zero_grad(set_to_none=True)
                    with (
                        torch.profiler.record_function("topo/backbone_emit")
                        if epoch1_prof.active
                        else contextlib.nullcontext(),
                        torch.amp.autocast(
                            device_type="cpu", dtype=torch.bfloat16, enabled=cfg.use_bf16
                        ),
                    ):
                        if model.use_loc10_head:
                            emissions, aux_logits, lupi_logits, loc_out = (
                                model.forward_trunk_and_heads(
                                    batch.features,
                                    batch.lengths,
                                    batch.lineage_tax6,
                                    compute_aux=(use_aux_head or use_lupi_heads),
                                    detach_loc10_trunk=cfg.detach_loc10_trunk,
                                )
                            )
                        elif use_aux_head or use_lupi_heads:
                            emissions, aux_logits, lupi_logits = model.emit_with_all_aux(
                                batch.features, batch.lengths
                            )
                            loc_out = None
                        else:
                            emissions = model.emit(batch.features, batch.lengths)
                            aux_logits = None
                            lupi_logits = None
                            loc_out = None
                    with (
                        torch.profiler.record_function("topo/crf_loss")
                        if epoch1_prof.active
                        else contextlib.nullcontext()
                    ):
                        # LOC10-only rows (HAS_TOPOLOGY_CRF_LABEL == 0) skip CRF Forward-Backward DP completely!
                        crf_idx = batch.has_topology_crf.nonzero(as_tuple=False).flatten()
                        if crf_idx.numel() == batch.lengths.shape[0]:
                            crf_loss = model.crf.weighted_loss(
                                emissions,
                                batch.label_masks,
                                batch.lengths,
                                batch.tier_weights,
                                lineage_tax6=batch.lineage_tax6,
                            )
                        elif crf_idx.numel() > 0:
                            t_crf = int(batch.lengths[crf_idx].max().item())
                            crf_loss = model.crf.weighted_loss(
                                emissions[crf_idx, :t_crf],
                                batch.label_masks[crf_idx, :t_crf],
                                batch.lengths[crf_idx],
                                batch.tier_weights[crf_idx],
                                lineage_tax6=batch.lineage_tax6[crf_idx],
                            )
                        else:
                            # When detach_loc10_trunk is enabled on LOC10-only batches, keep crf_loss
                            # detached so AdamW does not apply spurious weight decay to trunk weights.
                            crf_loss = (
                                emissions.new_zeros((), dtype=torch.float32)
                                if (cfg.detach_loc10_trunk and loc_out is not None)
                                else (emissions.sum() * 0.0)
                            )
                    with (
                        torch.profiler.record_function("topo/aux_and_lupi")
                        if epoch1_prof.active
                        else contextlib.nullcontext()
                    ):
                        loss = crf_loss
                        if loc_out is not None and (
                            cfg.loc10_loss_weight > 0.0 or cfg.memassoc4_loss_weight > 0.0
                        ):
                            loc_loss, mem_loss = compute_loc10_memassoc_loss(
                                loc_out,
                                batch.loc10_targets,
                                batch.loc10_loss_mask,
                                batch.mem_assoc4_targets,
                                batch.mem_assoc4_loss_mask,
                                batch.lineage_tax6,
                            )
                            if cfg.loc10_loss_weight > 0.0:
                                loss = loss + cfg.loc10_loss_weight * loc_loss
                                loc10_loss_sum += float(loc_loss.item())
                            if cfg.memassoc4_loss_weight > 0.0:
                                loss = loss + cfg.memassoc4_loss_weight * mem_loss
                                mem4_loss_sum += float(mem_loss.item())
                        if use_aux_head and aux_logits is not None and crf_idx.numel() > 0:
                            aux_loss = compute_gold_cleavage_aux_loss(
                                aux_logits,
                                batch.gold_cleavage_targets,
                                batch.lengths,
                                batch.tier_weights,
                            )
                            loss = loss + cfg.aux_cleavage_weight * aux_loss
                            aux_loss_sum += float(aux_loss.item())
                        if use_lupi_heads and lupi_logits is not None and not (
                            cfg.detach_loc10_trunk and crf_idx.numel() == 0
                        ):
                            lupi_loss = compute_lupi_aux_loss(
                                lupi_logits,
                                batch.lupi_dssp_targets,
                                batch.lupi_hse_targets,
                                batch.lupi_3di_targets,
                                batch.lupi_mask,
                                batch.tier_weights,
                            )
                            loss = loss + cfg.lupi_aux_weight * lupi_loss
                            lupi_loss_sum += float(lupi_loss.item())
                        if cfg.nterm_orientation_aux_weight > 0.0 and crf_idx.numel() > 0:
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
                    with (
                        torch.profiler.record_function("topo/backward_and_optim")
                        if epoch1_prof.active
                        else contextlib.nullcontext()
                    ):
                        loss.backward()  # type: ignore[no-untyped-call]
                        grad_norm = float(
                            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                        )
                        if not math.isfinite(grad_norm):
                            raise RuntimeError(
                                f"Non-finite gradient norm ({grad_norm}) at epoch={epoch} step={global_step}"
                            )
                        optimizer.step()
                        if ema is not None:
                            ema.update(model)

                    if epoch1_prof.active:
                        epoch1_prof.step()

                    loss_sum += float(loss.item())
                    n_batches += 1
                    total_tokens += int(batch.lengths.sum().item())
                    grad_norm_max = max(grad_norm_max, grad_norm)
                    global_step += 1

                if epoch == 0 and epoch1_prof.active:
                    epoch1_prof.finish(loop_ok=True)

                train_secs = time.perf_counter() - t0_ep
                t0_val = time.perf_counter()
                fast_val_only = (
                    (epoch + 1) <= cfg.fast_val_until_epoch
                    and cfg.fast_val_until_epoch < cfg.max_epochs
                )
                active_val_regimes: tuple[ModalityRegime, ...] = (
                    (ModalityRegime.SEQ_1D_MSA_3D,) if fast_val_only else tuple(ModalityRegime)
                )
                eval_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
                with eval_ctx:
                    val_regimes = run_quick_val_regimes(
                        model,
                        corpus,
                        val_batches,
                        use_bf16=cfg.use_bf16,
                        feature_cfg=effective_feature_cfg,
                        regimes=active_val_regimes,
                        use_state18_decode=cfg.use_state18_decode,
                    )
                    val_secs = time.perf_counter() - t0_val
                    mean_macro_mcc = float(np.mean([v["macro_mcc"] for v in val_regimes.values()]))
                    peak_rss = read_peak_rss_mib()

                    improved = (not fast_val_only) and (mean_macro_mcc > best_score + 1.0e-5)
                    if improved:
                        best_score = mean_macro_mcc
                        best_epoch = epoch + 1
                        epochs_no_improve = 0
                        payload: CheckpointPayload = {
                            "arch": cfg.arch.value,
                            "in_channels": in_channels,
                            "feature_config": effective_feature_cfg.to_dict(),
                            "dilations": list(model.dilations) if model.dilations else None,
                            "use_latent_cs_crf": model.use_latent_cs_crf,
                            "use_multiscale_stem": model.use_multiscale_stem,
                            "use_tax_crf_bias": model.use_tax_crf_bias,
                            "use_loc10_head": model.use_loc10_head,
                            "bigru_hidden": model.bigru_hidden,
                            "loc_head_bottleneck": model.loc_head_bottleneck,
                            "use_state18_decode": cfg.use_state18_decode,
                            "use_aux_cleavage_head": use_aux_head,
                            "use_lupi_aux_heads": use_lupi_heads,
                            "min_tm_duration_aa": model.min_tm_duration_aa,
                            "dropout": cfg.dropout,
                            "grammar": active_grammar.to_manifest_dict(),
                            "model_state_dict": model.state_dict(),
                            "best_epoch": best_epoch,
                            "best_val_mean_macro_mcc": best_score,
                            "num_params": count_parameters(model),
                            "compute_budget": compute_budget.to_dict(),
                            "ema_decay": cfg.ema_decay,
                            "ema_steps": ema.num_updates if ema is not None else 0,
                            "config": cfg.to_dict(),
                        }
                        atomic_save_checkpoint(ckpt_path, payload)
                    elif not fast_val_only:
                        epochs_no_improve += 1

                ep_record: EpochRecordDict = {
                    "epoch": epoch + 1,
                    "train_loss": loss_sum / max(1, n_batches),
                    "train_aux_cleave_loss": aux_loss_sum / max(1, n_batches),
                    "train_lupi_loss": lupi_loss_sum / max(1, n_batches),
                    "train_loc10_loss": loc10_loss_sum / max(1, n_batches),
                    "train_memassoc4_loss": mem4_loss_sum / max(1, n_batches),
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

                if fast_val_only:
                    regime_str = f"fast-val All={val_regimes['1D+MSA+3D']['macro_mcc']:.4f}"
                else:
                    regime_str = (
                        f"val_mean_mcc={mean_macro_mcc:.4f} "
                        f"(1D={val_regimes['1D-only']['macro_mcc']:.4f}, "
                        f"MSA={val_regimes['1D+MSA']['macro_mcc']:.4f}, "
                        f"3D={val_regimes['1D+3D']['macro_mcc']:.4f}, "
                        f"All={val_regimes['1D+MSA+3D']['macro_mcc']:.4f})"
                    )
                print(
                    f"[{cfg.arch.value}] ep={epoch + 1:02d}/{cfg.max_epochs} "
                    f"loss={ep_record['train_loss']:.4f} "
                    f"{regime_str} "
                    f"t={train_secs:.1f}s+{val_secs:.1f}s rss={peak_rss:.0f}MiB"
                    + (" *BEST*" if improved else ""),
                    flush=True,
                )

                summary = {
                    "arch": cfg.arch.value,
                    "in_channels": in_channels,
                    "feature_config": effective_feature_cfg.to_dict(),
                    "dilations": list(model.dilations) if model.dilations else None,
                    "use_latent_cs_crf": model.use_latent_cs_crf,
                    "use_multiscale_stem": model.use_multiscale_stem,
                    "use_aux_cleavage_head": use_aux_head,
                    "use_lupi_aux_heads": use_lupi_heads,
                    "min_tm_duration_aa": model.min_tm_duration_aa,
                    "fast_val_until_epoch": cfg.fast_val_until_epoch,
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
            loop_ok = True
        finally:
            epoch1_prof.finish(loop_ok=loop_ok)

        assert summary is not None
        return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PVTSHD01/02/03 sorting & topology CRF model.")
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
    parser.add_argument("--min-epochs", type=int, default=0)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--epoch-samples", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--lr-min", type=float, default=5.0e-5)
    parser.add_argument("--p-drop-msa", type=float, default=0.50)
    parser.add_argument("--p-drop-3d", type=float, default=0.50)
    parser.add_argument("--p-span-mask-3d", type=float, default=0.30)
    parser.add_argument("--p-nterm-mask-3d", type=float, default=0.0)
    parser.add_argument("--p-nterm-3d-jitter", type=float, default=0.0)
    parser.add_argument("--nterm-3d-jitter-min", type=int, default=1)
    parser.add_argument("--nterm-3d-jitter-max", type=int, default=45)
    parser.add_argument("--p-drop-slab", type=float, default=0.0)
    parser.add_argument("--silver-slab-mask-slab-conf-prob", type=float, default=0.0)
    parser.add_argument("--silver-slab-mask-slab-conf", action="store_true")
    parser.add_argument("--use-biophys-1d", action="store_true")
    parser.add_argument("--use-lineage-tax6", action="store_true", help="Use 6-bucket LineageTax6 (79-ch with biophys_1d)")
    parser.add_argument("--use-pssm-profile-feats", action="store_true", help="Enable 3-ch PSSM profile features (PVTOPO05)")
    parser.add_argument("--use-v5-motifs", action="store_true", help="Extend biophys_1d from 18 to 23 ch (PVTOPO05)")
    parser.add_argument("--disable-continuous-neff", action="store_true", help="Revert IDX_HAS_MSA to binary 0/1")
    parser.add_argument(
        "--enable-slab-channels",
        action="store_true",
        help="Opt in to legacy PVTSHD02 10-ch slab features (forbidden on PVTSHD03/04)",
    )
    parser.add_argument(
        "--disable-slab-channels",
        action="store_true",
        help="Explicitly disable legacy slab channels (default in PVTOPO04/05)",
    )
    parser.add_argument(
        "--use-latent-cs-crf",
        action="store_true",
        help="Enable 23-state Latent Region Sub-State semi-Markov CRF (PVTOPO04/05)",
    )
    parser.add_argument(
        "--use-multiscale-stem",
        action="store_true",
        help="Use parallel k=3 + k=9 multi-scale stem on dilated ConvNeXt backbones",
    )
    parser.add_argument("--use-tax-crf-bias", action="store_true", help="Enable O(1) 6x23 LineageTax6 CRF start prior")
    parser.add_argument("--use-loc10-head", action="store_true", help="Enable decoupled LOC10 + MemAssoc4 head (E57)")
    parser.add_argument("--bigru-hidden", type=int, default=0, help="Optional 1-layer BiGRU hidden size (64 for Arm 4)")
    parser.add_argument("--loc-head-bottleneck", type=int, default=PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK)
    parser.add_argument("--loc-head-dropout", type=float, default=0.0, help="Dropout rate inside Loc10MemAssocHead MLP during training")
    parser.add_argument("--use-loc-global-ctx", action="store_true", help="Concatenate [pooled_c, g_mean, g_max, tax6] inside Loc10MemAssocHead.loc_fc1")
    parser.add_argument("--detach-loc10-trunk", action="store_true", help="Stop-gradient from LOC10/MemAssoc4 head into shared trunk (0 topology interference)")
    parser.add_argument("--use-state18-decode", action="store_true", help="Use gauge-invariant 18-state *_CS Posterior-Viterbi")
    parser.add_argument("--loc-loss-weight", type=float, default=0.0, help="LOC10 multi-label BCE loss weight (e.g. 0.5)")
    parser.add_argument("--mem-assoc-loss-weight", type=float, default=None, help="MemAssoc4 BCE loss weight (defaults to loc-loss-weight)")
    parser.add_argument("--aux-cleavage-weight", type=float, default=0.0)
    parser.add_argument(
        "--lupi-aux-weight",
        type=float,
        default=0.0,
        help="Training-only 0-FLOP privileged LUPI (DSSP/HSE/3Di) aux loss weight (0 disables; 0.15 for Arms 1-3)",
    )
    parser.add_argument("--use-v4-augment", action="store_true", help="Enable PVTOPO04 shallow-MSA & construct augmentations")
    parser.add_argument("--use-v5-augment", action="store_true", help="Enable PVTOPO05 augmentations including synthetic chimeras")
    parser.add_argument("--p-shallow-msa", type=float, default=None)
    parser.add_argument("--p-nterm-msa-mask", type=float, default=None)
    parser.add_argument("--p-mature-crop", type=float, default=None)
    parser.add_argument("--p-synthetic-tag", type=float, default=None)
    parser.add_argument("--p-benign-mut-jitter", type=float, default=None)
    parser.add_argument("--p-chimera", type=float, default=None)
    parser.add_argument("--min-tm-duration", type=int, default=PVTOPO_DEFAULT_MIN_TM_DURATION_AA)
    parser.add_argument(
        "--mask-silver-slab-non-tm",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--euk-tm-orientation-weight", type=float, default=1.5)
    parser.add_argument("--nterm-orientation-aux-weight", type=float, default=0.25)
    parser.add_argument("--euk-oriented-alpha-tm-boost", type=float, default=2.0)
    parser.add_argument("--euk-alpha-tm-boost", type=float, default=1.5)
    parser.add_argument("--beta-omp-curated-boost", type=float, default=3.0)
    parser.add_argument("--tat-curated-boost", type=float, default=2.0)
    parser.add_argument("--dilations", type=str, default=None)
    parser.add_argument("--silver-slab-weight", type=float, default=0.35)
    parser.add_argument("--gold-memprotmd-weight", type=float, default=1.0)
    parser.add_argument("--min-alpha-slab-score", type=float, default=12.0)
    parser.add_argument("--globular-weight", type=float, default=1.0)
    parser.add_argument("--beta-omp-boost", type=float, default=1.0)
    parser.add_argument("--beta-omp-oversample", type=float, default=1.0, help="BetaOMP batch oversampling multiplier (e.g. 2.5)")
    parser.add_argument("--loc-only-epoch-samples", type=int, default=0, help="LOC10-only rows sampled per epoch (skip CRF DP)")
    parser.add_argument("--beta-omp-weight", type=float, default=1.0)
    parser.add_argument("--tat-boost", type=float, default=1.0)
    parser.add_argument("--tat-weight", type=float, default=1.0)
    parser.add_argument("--mtp-boost", type=float, default=1.0)
    parser.add_argument("--mtp-weight", type=float, default=1.0)
    parser.add_argument("--exclude-silver-lipobox", action="store_true")
    parser.add_argument("--exclude-silver-tat", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--skip-sha256", action="store_true")
    parser.add_argument("--raw-shard-folds", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-steps", type=int, default=0)
    parser.add_argument(
        "--fast-val-until-epoch",
        type=int,
        default=0,
        help="Evaluate only 1D+MSA+3D during warmup epochs 1..=N (full 4-regime checkpointing starts at N+1)",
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

    if args.use_v5_augment:
        base_aug = V5_TRAIN_AUGMENT_CONFIG
    elif args.use_v4_augment:
        base_aug = V4_TRAIN_AUGMENT_CONFIG
    else:
        base_aug = DEFAULT_AUGMENT_CONFIG
    augment_cfg = AugmentConfig(
        p_shallow_msa=base_aug.p_shallow_msa if args.p_shallow_msa is None else float(args.p_shallow_msa),
        shallow_msa_depths=base_aug.shallow_msa_depths,
        p_nterm_msa_mask=(
            base_aug.p_nterm_msa_mask if args.p_nterm_msa_mask is None else float(args.p_nterm_msa_mask)
        ),
        nterm_msa_min=base_aug.nterm_msa_min,
        nterm_msa_max=base_aug.nterm_msa_max,
        p_mature_crop=base_aug.p_mature_crop if args.p_mature_crop is None else float(args.p_mature_crop),
        mature_crop_min_len=base_aug.mature_crop_min_len,
        p_synthetic_tag=(
            base_aug.p_synthetic_tag if args.p_synthetic_tag is None else float(args.p_synthetic_tag)
        ),
        p_benign_mut_jitter=(
            base_aug.p_benign_mut_jitter
            if args.p_benign_mut_jitter is None
            else float(args.p_benign_mut_jitter)
        ),
        benign_mut_rate_min=base_aug.benign_mut_rate_min,
        benign_mut_rate_max=base_aug.benign_mut_rate_max,
        p_chimera=base_aug.p_chimera if args.p_chimera is None else float(args.p_chimera),
        chimera_ecto_min_len=base_aug.chimera_ecto_min_len,
        chimera_ecto_max_len=base_aug.chimera_ecto_max_len,
        chimera_stalk_collar_min=base_aug.chimera_stalk_collar_min,
        chimera_stalk_collar_max=base_aug.chimera_stalk_collar_max,
    )

    use_slab = bool(args.enable_slab_channels) and not bool(args.disable_slab_channels)
    loc_w = float(args.loc_loss_weight)
    mem_w = loc_w if args.mem_assoc_loss_weight is None else float(args.mem_assoc_loss_weight)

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
            use_slab_channels=use_slab,
            use_biophys_1d=bool(args.use_biophys_1d),
            use_lineage_tax6=bool(args.use_lineage_tax6),
            use_continuous_neff=not bool(args.disable_continuous_neff),
            use_pssm_profile_feats=bool(args.use_pssm_profile_feats),
            use_v5_motifs=bool(args.use_v5_motifs),
        ),
        use_latent_cs_crf=bool(args.use_latent_cs_crf),
        use_multiscale_stem=bool(args.use_multiscale_stem),
        use_tax_crf_bias=bool(args.use_tax_crf_bias),
        use_loc10_head=bool(args.use_loc10_head),
        bigru_hidden=int(args.bigru_hidden),
        loc_head_bottleneck=int(args.loc_head_bottleneck),
        loc_head_dropout=float(args.loc_head_dropout),
        use_loc_global_ctx=bool(args.use_loc_global_ctx),
        detach_loc10_trunk=bool(args.detach_loc10_trunk),
        use_state18_decode=bool(args.use_state18_decode),
        loc10_loss_weight=loc_w,
        memassoc4_loss_weight=mem_w,
        aux_cleavage_weight=float(args.aux_cleavage_weight),
        profile_steps=(
            int(args.profile_steps)
            if int(args.profile_steps) > 0
            else (6 if bool(args.profile) else 0)
        ),
        fast_val_until_epoch=int(args.fast_val_until_epoch),
        lupi_aux_weight=float(args.lupi_aux_weight),
        min_tm_duration_aa=int(args.min_tm_duration),
        mask_silver_slab_non_tm=bool(args.mask_silver_slab_non_tm),
        euk_tm_orientation_weight=float(args.euk_tm_orientation_weight),
        nterm_orientation_aux_weight=float(args.nterm_orientation_aux_weight),
        dilations=dilations_override,
        sampler=SamplerConfig(
            epoch_samples=args.epoch_samples,
            loc_only_epoch_samples=int(args.loc_only_epoch_samples),
            euk_oriented_alpha_tm_cluster_boost=float(args.euk_oriented_alpha_tm_boost),
            euk_alpha_tm_cluster_boost=float(args.euk_alpha_tm_boost),
            beta_omp_curated_cluster_boost=float(args.beta_omp_curated_boost),
            tat_curated_cluster_boost=float(args.tat_curated_boost),
            beta_omp_quota_boost=args.beta_omp_boost,
            beta_omp_oversample=float(args.beta_omp_oversample),
            tat_quota_boost=args.tat_boost,
            mtp_quota_boost=args.mtp_boost,
        ),
        modality_dropout=ModalityDropoutConfig(
            p_drop_msa=args.p_drop_msa,
            p_drop_3d=args.p_drop_3d,
            p_span_mask_3d=args.p_span_mask_3d,
            p_nterm_mask_3d=args.p_nterm_mask_3d,
            p_nterm_3d_jitter=float(args.p_nterm_3d_jitter),
            nterm_3d_jitter_min=int(args.nterm_3d_jitter_min),
            nterm_3d_jitter_max=int(args.nterm_3d_jitter_max),
            p_drop_slab=args.p_drop_slab,
            silver_slab_mask_slab_conf_prob=silver_mask_prob,
        ),
        augment=augment_cfg,
        tier_weights=TierLossWeights(
            silver_slab_3d=float(args.silver_slab_weight),
            gold_memprotmd=float(args.gold_memprotmd_weight),
        ),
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
        recompute_transitive_folds=False if args.raw_shard_folds else None,
    )


if __name__ == "__main__":
    main()
