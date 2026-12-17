# SPDX-License-Identifier: AGPL-3.0-or-later
"""Clean `PVVEP08` training loop, unseen-fold validation, `--smoke-step`, and crash-atomic checkpointing."""

from __future__ import annotations

import contextlib
import functools
import math
import multiprocessing
import os
import signal
import sysconfig
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Final

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from ..constants import (
    EVO_V6_MODEL_ARCH,
    NUM_CV_FOLDS,
    STRUCT3D_V4_MODEL_ARCH,
    AmpDtype,
    OptimizerKind,
    SchedulerKind,
    SelectMetric,
    TowerKind,
)
from ..data.batching import (
    EpochSampleIndex,
    SampleIndexMeta,
    TokenBudgetBatchSampler,
    TowerShardDataset,
    collate_evo_v6_packed,
    collate_evo_v6_padded,
    collate_struct3d_batch,
    scan_corpus_metadata,
)
from ..data.fold_override import FoldOverrideMap, load_fold_override, validate_fold_override_sha256_match
from ..data.gemme34_sidecar import verify_gemme_ind_pure_lw7
from ..data.shards import PvvshdCorpus
from ..data.struct3d_features import DEFAULT_MODALITY_DROPOUT, ModalityDropoutConfig, StratumWeightsConfig
from ..models.evo import EvoTowerV6, EvoV6Config
from ..models.layers import count_parameters
from ..models.struct3d import Struct3dTowerV4, Struct3dV4Config
from .dev_panel import PreloadedDevPanel, evaluate_dev_panel, preload_dev_panel
from .eval_loop import (
    compute_select_metric,
    default_select_metric_for_tower,
    evaluate_validation,
    validate_resume_compat,
)
from .losses import LOSS_TERM_KEYS, LossBreakdown, LossWeights, compute_evo_v6_losses, compute_struct3d_losses
from .optim import (
    ModelEma,
    atomic_save_checkpoint,
    atomic_write_metrics_jsonl,
    build_lr_scheduler,
    build_optimizer,
    canonical_state_dict,
    capture_rng_state,
    clean_state_dict,
    load_validated_metrics_jsonl,
    restore_rng_state,
    seed_everything,
    sweep_orphan_temps,
    unwrap_model,
)
from .profiler import EpochOneProfiler

DEFAULT_MAX_SMOKE_VRAM_GIB: Final[float] = 75.0
_PHYS_SKIP_NAMES: Final[tuple[str, ...]] = ("lambda_mj_h", "lambda_mj_j", "lambda_helix", "lambda_sheet", "lambda_pos_phi")


def _pin_single_thread_blas() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _dataloader_worker_init(_worker_id: int) -> None:
    _pin_single_thread_blas()
    torch.set_num_threads(1)


@dataclass(frozen=True, slots=True)
class TokenBatchConfig:
    max_tokens: int = 16_384
    max_batch_size: int = 32
    eval_max_tokens: int = 16_384
    bucket_jitter: float = 0.05


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Safe-by-default `PVVEP08` training configuration (`0` auxiliary heads)."""

    tower_kind: TowerKind
    val_fold: int = 1
    epochs: int = 20
    lr: float = 1.0e-3
    lr_min: float = 2.0e-5
    warmup_steps: int = 500
    weight_decay: float = 1.0e-2
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.999
    amp: AmpDtype = AmpDtype.BF16
    compile_model: bool = False
    seed: int = 42
    num_workers: int = 8
    max_nonfinite_steps: int = 20
    eval_every: int = 1
    dev_eval_epochs: tuple[int, ...] = ()
    save_snapshot_epochs: tuple[int, ...] = ()
    select_metric: SelectMetric | None = None
    partner_dropout_prob: float = 0.50
    pocket_dropout_prob: float = 0.50
    max_smoke_vram_gib: float = DEFAULT_MAX_SMOKE_VRAM_GIB
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    batch: TokenBatchConfig = field(default_factory=TokenBatchConfig)
    dropout_cfg: ModalityDropoutConfig = DEFAULT_MODALITY_DROPOUT
    stratum_weights: StratumWeightsConfig = field(default_factory=StratumWeightsConfig)
    loss_weights: LossWeights | None = None
    optimizer_kind: OptimizerKind = OptimizerKind.MUON
    muon_lr: float = 0.02
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    scheduler_kind: SchedulerKind = SchedulerKind.WSD
    wsd_warmup_frac: float = 0.02
    wsd_decay_frac: float = 0.20
    wsd_decay_type: str = "cosine"
    pack_tokens: bool = True
    pack_pad_multiple: int = 256
    decoupled_masking: bool = True
    masked_view_prob: float = 0.50
    homolog_k_sub: int = 8
    progressive_crop_len: int | None = None
    progressive_crop_until_epoch: int = 0
    fold_override: str | None = None
    fold_override_sha256: str | None = None
    evo_shell0_dropout_prob: float = 0.30
    gemme_ind_sidecar_dir: str | None = None
    profile_steps: int = 0

    @property
    def resolved_loss_weights(self) -> LossWeights:
        return self.loss_weights if self.loss_weights is not None else LossWeights.for_tower(self.tower_kind)

    @property
    def resolved_select_metric(self) -> SelectMetric:
        return self.select_metric if self.select_metric is not None else default_select_metric_for_tower(self.tower_kind)

    def effective_crop_len_for_epoch(self, epoch: int) -> int:
        if (
            self.progressive_crop_len is not None
            and self.progressive_crop_until_epoch > 0
            and epoch <= self.progressive_crop_until_epoch
        ):
            return int(self.progressive_crop_len)
        return int(self.dropout_cfg.max_train_crop_len)


def _build_model(tk: TowerKind, cfg: Struct3dV4Config | EvoV6Config) -> Struct3dTowerV4 | EvoTowerV6:
    if tk is TowerKind.STRUCT3D_V4:
        if not isinstance(cfg, Struct3dV4Config):
            raise TypeError(f"STRUCT3D_V4 requires Struct3dV4Config, got {type(cfg).__name__}")
        return Struct3dTowerV4(cfg)
    if not isinstance(cfg, EvoV6Config):
        raise TypeError(f"EVO_V6 requires EvoV6Config, got {type(cfg).__name__}")
    return EvoTowerV6(cfg)


def _model_arch(tk: TowerKind) -> str:
    return STRUCT3D_V4_MODEL_ARCH if tk is TowerKind.STRUCT3D_V4 else EVO_V6_MODEL_ARCH


def _maybe_compile(model: nn.Module, *, compile_model: bool, device: torch.device) -> Any:
    if not (compile_model and hasattr(torch, "compile")):
        return model
    if device.type == "cpu" and not (Path(sysconfig.get_path("include") or "") / "Python.h").is_file():
        return torch.compile(model, backend="aot_eager", dynamic=True)
    return torch.compile(model, dynamic=True)


def _effective_dropout_cfg(cfg: Struct3dV4Config | EvoV6Config, drop: ModalityDropoutConfig) -> ModalityDropoutConfig:
    if isinstance(cfg, Struct3dV4Config) and cfg.gpu_coord_noise_max > 0.0 and drop.coord_noise_max_angstrom > 0.0:
        return replace(drop, coord_noise_min_angstrom=0.0, coord_noise_max_angstrom=0.0)
    return drop


def _verify_evo_gemme_ind(shards_dir: str | Path, train_cfg: TrainConfig) -> None:
    if train_cfg.tower_kind is TowerKind.EVO_V6:
        with PvvshdCorpus(shards_dir, gemme_ind_sidecar_dir=train_cfg.gemme_ind_sidecar_dir) as corp:
            verify_gemme_ind_pure_lw7(corp)


def _collate_fn(tk: TowerKind, *, pack_tokens: bool, pad_multiple: int) -> Callable[[list[Any]], Any]:
    if tk is TowerKind.STRUCT3D_V4:
        return collate_struct3d_batch
    if pack_tokens:
        return functools.partial(collate_evo_v6_packed, pad_multiple=pad_multiple)
    return collate_evo_v6_padded


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    nb = device.type == "cuda"
    return {k: (v.to(device=device, non_blocking=nb) if isinstance(v, Tensor) else v) for k, v in batch.items()}


def _compute_loss(tk: TowerKind, out: Any, b_dev: dict[str, Any], b_cpu: dict[str, Any], lw: LossWeights, *, decoupled: bool) -> LossBreakdown:
    if tk is TowerKind.STRUCT3D_V4:
        hv = b_cpu["homolog_valid"]
        active_h = tuple(s for s in range(int(hv.shape[1])) if bool(hv[:, s].any().item()))
        return compute_struct3d_losses(out, b_dev, lw, active_homolog_slots=active_h)  # type: ignore[arg-type]
    return compute_evo_v6_losses(out, b_dev, lw, decoupled_masking=decoupled)  # type: ignore[arg-type]


def _resolve_fold_splits(cfg: TrainConfig, *, ctx: str) -> tuple[FoldOverrideMap | None, set[int], str | None]:
    if cfg.fold_override is None and cfg.fold_override_sha256 is not None:
        raise ValueError(f"{ctx}: fold_override_sha256 cannot be set without fold_override")
    fo = load_fold_override(cfg.fold_override, expected_num_folds=None) if cfg.fold_override is not None else None
    if fo is not None:
        fo.validate_val_fold(cfg.val_fold)
        if cfg.fold_override_sha256 is not None:
            validate_fold_override_sha256_match(cfg.fold_override_sha256, fo.sha256_hex, context=ctx)
        eff_folds, fo_sha = fo.num_folds, fo.sha256_hex
    else:
        eff_folds, fo_sha = NUM_CV_FOLDS, None
    return fo, {f for f in range(eff_folds) if f != cfg.val_fold}, fo_sha


def _build_dataset_and_sampler(
    shards_dir: str | Path, shard_files: tuple[str, ...], metas: list[SampleIndexMeta],
    model_cfg: Struct3dV4Config | EvoV6Config, train_cfg: TrainConfig, *, is_training: bool,
) -> tuple[TowerShardDataset, TokenBudgetBatchSampler]:
    tk = train_cfg.tower_kind
    use_pack = (tk is TowerKind.EVO_V6) and bool(train_cfg.pack_tokens)
    max_p = model_cfg.max_partner_nodes if isinstance(model_cfg, Struct3dV4Config) else 0
    ds = TowerShardDataset(
        shard_dir=shards_dir, shard_files=shard_files, metas=metas, tower_kind=tk, k_neighbors=model_cfg.k_neighbors,
        partner_k_neighbors=(model_cfg.partner_k_neighbors if isinstance(model_cfg, Struct3dV4Config) else 0),
        max_partner_nodes=max_p,
        use_gauss_dca_skip=(model_cfg.use_gauss_dca_skip if isinstance(model_cfg, EvoV6Config) else False),
        use_blosum_pca4_edge=(model_cfg.use_blosum_pca4_edge if isinstance(model_cfg, EvoV6Config) else False),
        is_training=is_training,
        dropout_cfg=(_effective_dropout_cfg(model_cfg, train_cfg.dropout_cfg) if is_training else DEFAULT_MODALITY_DROPOUT),
        partner_dropout_prob=train_cfg.partner_dropout_prob, pocket_dropout_prob=train_cfg.pocket_dropout_prob,
        base_seed=train_cfg.seed, homolog_k_sub=train_cfg.homolog_k_sub,
        decoupled_masking=(train_cfg.decoupled_masking if is_training else False),
        masked_view_prob=train_cfg.masked_view_prob, progressive_crop_len=train_cfg.progressive_crop_len,
        progressive_crop_until_epoch=train_cfg.progressive_crop_until_epoch,
        evo_shell0_dropout_prob=train_cfg.evo_shell0_dropout_prob,
        gemme_ind_sidecar_dir=train_cfg.gemme_ind_sidecar_dir,
    )
    sampler = TokenBudgetBatchSampler(
        metas=metas, tower_kind=tk,
        max_tokens=(train_cfg.batch.max_tokens if is_training else train_cfg.batch.eval_max_tokens),
        max_batch_size=train_cfg.batch.max_batch_size,
        max_effective_len=(train_cfg.effective_crop_len_for_epoch(1) if is_training else None),
        max_partner_nodes=max_p, stratum_weights=train_cfg.stratum_weights, shuffle=is_training,
        seed=train_cfg.seed, bucket_jitter=(train_cfg.batch.bucket_jitter if is_training else 0.0),
        include_epoch=is_training, pack_mode=use_pack,
    )
    return ds, sampler


def _estimate_total_steps(train_sampler: TokenBudgetBatchSampler, train_cfg: TrainConfig) -> int:
    """Exact two-phase total_steps accounting for progressive crop & WSD schedule parity."""
    orig_max_len = train_sampler.max_effective_len
    try:
        if (
            train_cfg.progressive_crop_len is not None
            and train_cfg.progressive_crop_until_epoch > 0
            and int(train_cfg.progressive_crop_len) != int(train_cfg.dropout_cfg.max_train_crop_len)
        ):
            n_p1 = min(int(train_cfg.epochs), int(train_cfg.progressive_crop_until_epoch))
            n_p2 = max(int(train_cfg.epochs) - n_p1, 0)
            train_sampler.set_max_effective_len(int(train_cfg.progressive_crop_len))
            s_p1 = max(len(train_sampler), 1)
            train_sampler.set_max_effective_len(int(train_cfg.dropout_cfg.max_train_crop_len))
            s_p2 = max(len(train_sampler), 1)
            return max(n_p1 * s_p1 + n_p2 * s_p2, 1)
        train_sampler.set_max_effective_len(int(train_cfg.dropout_cfg.max_train_crop_len))
        return max(len(train_sampler), 1) * max(int(train_cfg.epochs), 1)
    finally:
        train_sampler.set_max_effective_len(orig_max_len)


def run_smoke_step(*, shards_dir: str | Path, model_cfg: Struct3dV4Config | EvoV6Config, train_cfg: TrainConfig, device: torch.device) -> dict[str, Any]:
    """Worst-case peak-batch forward/backward/step check (exercises `torch.compile(dynamic=True)` across `>= 2` batches)."""
    torch.set_num_threads(1)
    seed_everything(train_cfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    tk = train_cfg.tower_kind
    use_pack = (tk is TowerKind.EVO_V6) and bool(train_cfg.pack_tokens)
    max_p = model_cfg.max_partner_nodes if isinstance(model_cfg, Struct3dV4Config) else 0
    fo, train_folds, _ = _resolve_fold_splits(train_cfg, ctx="--smoke-step")
    _verify_evo_gemme_ind(shards_dir, train_cfg)
    shard_files, train_metas = scan_corpus_metadata(
        shards_dir, tower_kind=tk, folds=train_folds, max_samples=train_cfg.max_train_samples, max_partner_nodes=max_p, fold_override=fo,
    )
    if not train_metas:
        raise ValueError(f"No {tk.value} training records found in {shards_dir}")
    ds, sampler = _build_dataset_and_sampler(shards_dir, shard_files, train_metas, model_cfg, train_cfg, is_training=True)
    sampler.set_epoch(1)
    batches = sampler.build_batches()
    if not batches:
        raise RuntimeError("Empty training sampler during --smoke-step")
    ranked = sorted(batches, key=lambda idxs: (sum(sampler.effective_len(train_metas[i]) for i in idxs) if use_pack else len(idxs) * max(sampler.effective_len(train_metas[i]) for i in idxs)), reverse=True)
    collate = _collate_fn(tk, pack_tokens=use_pack, pad_multiple=train_cfg.pack_pad_multiple)
    n_smoke = 2 if (train_cfg.compile_model and len(ranked) >= 2) else 1
    smoke_cpu = [collate([ds[EpochSampleIndex(i, 1)] for i in ranked[b_i]]) for b_i in range(n_smoke)]
    ds.close()

    model = _build_model(tk, model_cfg).to(device).train()
    opt = build_optimizer(model, optimizer_kind=train_cfg.optimizer_kind, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay, muon_lr=train_cfg.muon_lr, muon_momentum=train_cfg.muon_momentum, muon_ns_steps=train_cfg.muon_ns_steps)
    amp_en = (train_cfg.amp is AmpDtype.BF16) and (device.type == "cuda")
    lw = train_cfg.resolved_loss_weights
    fwd = _maybe_compile(model, compile_model=train_cfg.compile_model, device=device)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    step_finite, grad_norm, loss_bd = True, torch.tensor(0.0, device=device), None
    for b_cpu in smoke_cpu:
        opt.zero_grad(set_to_none=True)
        b_dev = _move_batch(b_cpu, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_en):
            out = fwd(b_dev)
        loss_bd = _compute_loss(tk, out, b_dev, b_cpu, lw, decoupled=train_cfg.decoupled_masking)
        raw_m = unwrap_model(model)
        tot = loss_bd.total + (raw_m.compute_phys_skip_l2_anchor_loss() if isinstance(raw_m, Struct3dTowerV4) else 0.0)
        torch.autograd.backward(tot)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_cfg.grad_clip_norm)
        ok = bool((torch.isfinite(tot.detach()) & torch.isfinite(grad_norm)).item())
        step_finite = step_finite and ok
        if ok:
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)
            break

    peak_vram = float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 3) if device.type == "cuda" else 0.0
    if device.type == "cuda":
        torch.cuda.synchronize()
    assert loss_bd is not None
    b0 = smoke_cpu[0]
    bsz_s = int(b0["num_proteins"]) if use_pack else int(b0["res_mask"].shape[0])
    summary: dict[str, Any] = {
        "smoke_step": True, "model_arch": _model_arch(tk), "tower_kind": tk.value,
        "compiled": bool(train_cfg.compile_model), "smoke_batches_run": n_smoke,
        "param_counts": count_parameters(model), "batch_size": bsz_s,
        "padded_tokens": int(b0["n_pad"]) if use_pack else bsz_s * int(b0["res_mask"].shape[1]),
        "loss_total": float(loss_bd.total.detach().item()), "loss_terms": loss_bd.as_float_dict(),
        "grad_norm": float(grad_norm.detach().item()), "step_finite": step_finite,
        "peak_vram_gib": round(peak_vram, 3), "max_smoke_vram_gib": float(train_cfg.max_smoke_vram_gib),
        "elapsed_secs": round(time.perf_counter() - t0, 3),
    }
    if not step_finite:
        raise RuntimeError(f"--smoke-step non-finite loss or grad: {summary}")
    if peak_vram >= train_cfg.max_smoke_vram_gib:
        raise RuntimeError(f"--smoke-step exceeded VRAM cap ({peak_vram:.3f} >= {train_cfg.max_smoke_vram_gib:.3f} GiB)")
    return summary


def train_model(
    *, shards_dir: str | Path, out_dir: str | Path, model_cfg: Struct3dV4Config | EvoV6Config, train_cfg: TrainConfig,
    device: torch.device, dev_dir: str | Path | None = None, dev_pvvshd_dir: str | Path | None = None, resume_path: str | Path | None = None,
) -> dict[str, Any]:
    """Crash-resumable standalone `PVVEP08` single-tower training loop (`0` auxiliary heads)."""
    _pin_single_thread_blas()
    torch.set_num_threads(1)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    sweep_orphan_temps(out_p)

    tk = train_cfg.tower_kind
    use_pack = (tk is TowerKind.EVO_V6) and bool(train_cfg.pack_tokens)
    max_p = model_cfg.max_partner_nodes if isinstance(model_cfg, Struct3dV4Config) else 0
    lw, select_metric = train_cfg.resolved_loss_weights, train_cfg.resolved_select_metric
    dev_panel: PreloadedDevPanel | None = preload_dev_panel(dev_dir, tower_kind=tk, model_cfg=model_cfg, dev_pvvshd_dir=dev_pvvshd_dir) if dev_dir is not None else None

    seed_everything(train_cfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    fo, train_folds, fo_sha = _resolve_fold_splits(train_cfg, ctx="--fold-override")
    _verify_evo_gemme_ind(shards_dir, train_cfg)
    shard_files, train_metas = scan_corpus_metadata(shards_dir, tower_kind=tk, folds=train_folds, max_samples=train_cfg.max_train_samples, max_partner_nodes=max_p, fold_override=fo)
    _, val_metas = scan_corpus_metadata(shards_dir, tower_kind=tk, folds={train_cfg.val_fold}, max_samples=train_cfg.max_val_samples, max_partner_nodes=max_p, fold_override=fo)
    if not train_metas:
        raise ValueError(f"No {tk.value} training records found in {shards_dir}")

    train_ds, train_sampler = _build_dataset_and_sampler(shards_dir, shard_files, train_metas, model_cfg, train_cfg, is_training=True)
    model = _build_model(tk, model_cfg).to(device)
    ema = ModelEma(model, decay=train_cfg.ema_decay) if train_cfg.ema_decay > 0.0 else None
    opt = build_optimizer(model, optimizer_kind=train_cfg.optimizer_kind, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay, muon_lr=train_cfg.muon_lr, muon_momentum=train_cfg.muon_momentum, muon_ns_steps=train_cfg.muon_ns_steps)
    total_steps = _estimate_total_steps(train_sampler, train_cfg)
    sched = build_lr_scheduler(opt, scheduler_kind=train_cfg.scheduler_kind, total_steps=total_steps, warmup_steps=train_cfg.warmup_steps, lr=train_cfg.lr, lr_min=train_cfg.lr_min, wsd_warmup_frac=train_cfg.wsd_warmup_frac, wsd_decay_frac=train_cfg.wsd_decay_frac, wsd_decay_type=train_cfg.wsd_decay_type)

    start_epoch, global_step, best_val_metric = 1, 0, float("inf")
    best_epoch: int | None = None
    best_step: int | None = None
    metrics_path = out_p / "metrics.jsonl"
    metrics_rows: list[dict[str, Any]] = []
    if resume_path is not None:
        ckpt: dict[str, Any] = torch.load(Path(resume_path), map_location="cpu", weights_only=False)
        validate_resume_compat(ckpt, model_cfg, train_cfg, current_fold_override_sha256=fo_sha)
        unwrap_model(model).load_state_dict(clean_state_dict(ckpt["model_state_dict"]), strict=True)
        if ema is not None and isinstance(ckpt.get("ema_meta"), dict):
            ema.load_state_dict(ckpt["ema_meta"], device=device)
        if isinstance(ckpt.get("optimizer_state_dict"), dict):
            opt.load_state_dict(ckpt["optimizer_state_dict"])
        if isinstance(ckpt.get("scheduler_state_dict"), dict):
            sched.load_state_dict(ckpt["scheduler_state_dict"])
        if isinstance(ckpt.get("rng_state"), dict):
            restore_rng_state(ckpt["rng_state"])
        start_epoch, global_step = int(ckpt["epoch"]) + 1, int(ckpt.get("global_step", 0))
        best_val_metric, best_epoch, best_step = float(ckpt.get("best_val_metric", float("inf"))), ckpt.get("best_epoch"), ckpt.get("best_step")
        metrics_rows = [r for r in load_validated_metrics_jsonl(metrics_path) if int(r.get("epoch", 0)) < start_epoch]

    fwd = _maybe_compile(model, compile_model=train_cfg.compile_model, device=device)
    amp_en = (train_cfg.amp is AmpDtype.BF16) and (device.type == "cuda")
    print(
        f"[v8-{tk.value}] start train={len(train_metas)} val={len(val_metas)} steps={total_steps} "
        f"max_tok={train_cfg.batch.max_tokens} max_bsz={train_cfg.batch.max_batch_size} "
        f"device={device} amp={'bf16' if amp_en else 'fp32'} compile={train_cfg.compile_model}",
        flush=True,
    )
    stop_requested = False

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_sig = signal.getsignal(signal.SIGTERM)
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _on_sigterm)

    loader: DataLoader[Any] = DataLoader(
        train_ds, batch_sampler=train_sampler, num_workers=train_cfg.num_workers,
        collate_fn=_collate_fn(tk, pack_tokens=use_pack, pad_multiple=train_cfg.pack_pad_multiple),
        pin_memory=(device.type == "cuda"), persistent_workers=(train_cfg.num_workers > 0),
        worker_init_fn=(_dataloader_worker_init if train_cfg.num_workers > 0 else None),
        multiprocessing_context=(multiprocessing.get_context("forkserver") if train_cfg.num_workers > 0 else None),
    )

    dev_eval_set, snap_set = set(train_cfg.dev_eval_epochs), set(train_cfg.save_snapshot_epochs)
    consecutive_nf, last_val = 0, None
    try:
        for epoch in range(start_epoch, train_cfg.epochs + 1):
            t_ep0 = time.perf_counter()
            train_ds.set_epoch(epoch)
            train_sampler.set_max_effective_len(train_cfg.effective_crop_len_for_epoch(epoch))
            train_sampler.set_epoch(epoch)
            model.train()

            prof = EpochOneProfiler(out_dir=out_p, device=device, profile_steps=(train_cfg.profile_steps if epoch == start_epoch else 0), steps_in_epoch=len(train_sampler))
            ep_acc = torch.zeros(len(LOSS_TERM_KEYS), device=device, dtype=torch.float64)
            ep_anc = torch.zeros((), device=device, dtype=torch.float64)
            ep_steps, ep_tokens, loop_ok = 0, 0, False
            try:
                for b_cpu in loader:
                    b_dev = _move_batch(b_cpu, device)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_en):
                        out = fwd(b_dev)
                    bd = _compute_loss(tk, out, b_dev, b_cpu, lw, decoupled=train_cfg.decoupled_masking)
                    raw_m = unwrap_model(model)
                    anc_t = raw_m.compute_phys_skip_l2_anchor_loss() if isinstance(raw_m, Struct3dTowerV4) else None
                    tot = bd.total + anc_t if anc_t is not None else bd.total
                    torch.autograd.backward(tot)
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_cfg.grad_clip_norm)
                    if not bool((torch.isfinite(tot.detach()) & torch.isfinite(gn)).item()):
                        opt.zero_grad(set_to_none=True)
                        consecutive_nf += 1
                        if consecutive_nf >= train_cfg.max_nonfinite_steps:
                            raise RuntimeError(f"Aborted after {consecutive_nf} consecutive non-finite steps")
                        prof.step()
                        continue
                    opt.step()
                    if ema is not None:
                        ema.update(model)
                    sched.step()
                    consecutive_nf, global_step, ep_steps = 0, global_step + 1, ep_steps + 1
                    ep_tokens += int(b_cpu["lengths"].sum().item())
                    ep_acc.add_(bd.as_detached_tensor().to(torch.float64))
                    if anc_t is not None:
                        ep_anc.add_(anc_t.detach().to(torch.float64))
                    prof.step()
                loop_ok = True
            finally:
                prof.finish(loop_ok=loop_ok)

            mean_terms = {k: float(v) / max(ep_steps, 1) for k, v in zip(LOSS_TERM_KEYS, ep_acc.cpu().tolist(), strict=True)}
            run_val = train_cfg.eval_every <= 1 or epoch in (1, train_cfg.epochs) or (epoch % train_cfg.eval_every) == 0 or stop_requested
            val_report, val_metric, is_best = None, None, False
            if run_val:
                with (ema.apply_to(model) if ema is not None else contextlib.nullcontext()):
                    val_report = evaluate_validation(
                        model=unwrap_model(model), shard_dir=shards_dir, shard_files=shard_files,
                        val_metas=val_metas, tower_kind=tk, model_cfg=model_cfg,
                        eval_max_tokens=train_cfg.batch.eval_max_tokens,
                        max_batch_size=train_cfg.batch.max_batch_size,
                        homolog_k_sub=train_cfg.homolog_k_sub, device=device, use_bf16=amp_en,
                        num_workers=train_cfg.num_workers,
                        gemme_ind_sidecar_dir=train_cfg.gemme_ind_sidecar_dir,
                    )
                last_val = val_report
                val_metric = compute_select_metric(val_report, select_metric)
                is_best = math.isfinite(val_metric) and val_metric < best_val_metric
                if is_best:
                    best_val_metric, best_epoch, best_step = val_metric, epoch, global_step

            ckpt_payload: dict[str, Any] = {
                "schema_version": "PVVEP08_CKPT_V1", "model_arch": _model_arch(tk), "tower_kind": tk.value,
                "select_metric_name": select_metric.value, "select_metric": select_metric.value,
                "model_config": model_cfg.to_dict(), "train_config": asdict(train_cfg), "fold_override_sha256": fo_sha,
                "epoch": epoch, "global_step": global_step, "best_val_metric": best_val_metric,
                "best_epoch": best_epoch, "best_step": best_step, "weights_source": "ema" if ema is not None else "raw",
                "model_state_dict": {k: v.detach().cpu() for k, v in canonical_state_dict(model).items()},
                "ema_state_dict": ema.full_model_state_dict(model) if ema is not None else None,
                "ema_meta": ema.state_dict() if ema is not None else None,
                "optimizer_state_dict": opt.state_dict(), "scheduler_state_dict": sched.state_dict(), "rng_state": capture_rng_state(),
            }
            atomic_save_checkpoint(out_p / "last.pt", ckpt_payload)
            if is_best:
                atomic_save_checkpoint(out_p / "best.pt", ckpt_payload)
            if epoch in snap_set:
                atomic_save_checkpoint(out_p / f"epoch_{epoch:03d}.pt", ckpt_payload)

            dev_metrics: dict[str, Any] | None = None
            if dev_panel is not None and (epoch in dev_eval_set or epoch == train_cfg.epochs):
                with (ema.apply_to(model) if ema is not None else contextlib.nullcontext()):
                    dev_metrics = evaluate_dev_panel(model, dev_panel, device=device, use_bf16=amp_en)

            raw_final = unwrap_model(model)
            row: dict[str, Any] = {
                "epoch": epoch, "global_step": global_step, "steps": ep_steps, "tokens": ep_tokens,
                "lr": float(opt.param_groups[0]["lr"]), "train": mean_terms, "val": val_report,
                "val_metric": val_metric, "is_best": is_best, "dev": dev_metrics,
                "elapsed_secs": round(time.perf_counter() - t_ep0, 3),
            }
            if isinstance(raw_final, Struct3dTowerV4):
                with torch.no_grad():
                    row["phys_skip_weights"] = dict(zip(_PHYS_SKIP_NAMES, (float(x) for x in raw_final.effective_phys_skip_weights().detach().cpu().tolist()), strict=True))
                row["phys_skip_anchor_loss"] = float(ep_anc.cpu().item()) / max(ep_steps, 1)
            metrics_rows.append(row)
            atomic_write_metrics_jsonl(metrics_path, metrics_rows)
            el_s = float(row["elapsed_secs"])
            parts = [
                f"[v8-{tk.value} ep {epoch}/{train_cfg.epochs}]",
                f"step={global_step}", f"lr={row['lr']:.2e}", f"L={mean_terms['total']:.4f}",
            ]
            if val_metric is not None:
                parts.append(f"val_{select_metric.value}={val_metric:.4f}{'*' if is_best else ''}")
            if val_report is not None and val_report.get("val_wtcond_homolog_nll_tstar_hopoff") is not None:
                wt_nll_s = float(val_report["val_wtcond_homolog_nll_tstar_hopoff"])
                wt_t_s = float(val_report["val_wtcond_t_star_hopoff"])
                hg_s = val_report.get("hop_gamma_mean")
                hg_txt = f",hg={float(hg_s):.3f}" if hg_s is not None else ""
                parts.append(f"hopoff[wt_nll*={wt_nll_s:.4f},T*={wt_t_s:.2f}{hg_txt}]")
            if "phys_skip_weights" in row:
                pw = row["phys_skip_weights"]
                parts.append(
                    f"phys[h={pw['lambda_mj_h']:.4f},j={pw['lambda_mj_j']:.4f},H={pw['lambda_helix']:.4f},"
                    f"E={pw['lambda_sheet']:.4f},G={pw['lambda_pos_phi']:.4f},anc={row['phys_skip_anchor_loss']:.2e}]"
                )
            if dev_metrics is not None:
                parts.append(
                    f"dev(s669={dev_metrics.get('s669_spearman', float('nan')):.3f},"
                    f"clin={dev_metrics.get('clinvar_auroc', float('nan')):.3f},"
                    f"ms={dev_metrics.get('megascale_spearman_all', float('nan')):.3f})"
                )
            parts.append(f"tok/s={int(ep_tokens / max(el_s, 1.0e-6))} ({el_s:.1f}s)")
            print(" ".join(parts), flush=True)
            if stop_requested:
                break
    finally:
        train_ds.close()
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, prev_sig)

    return {
        "model_arch": _model_arch(tk), "tower_kind": tk.value, "out_dir": str(out_p),
        "epochs_completed": len(metrics_rows), "global_step": global_step,
        "best_val_metric": best_val_metric, "best_epoch": best_epoch, "best_step": best_step,
        "last_val": last_val, "param_counts": count_parameters(model),
    }
