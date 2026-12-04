# SPDX-License-Identifier: AGPL-3.0-or-later
"""GPU/CPU trainer for PVVEP01 Edge-Gated Factored Potts GNN (`RM-178` Phase 2).

Features:
- Default `--val-fold 1` (16,811 val / 92,296 train) with natural cluster-uniform stratum weights
- Strict padded token-budget batching (`B * L_max <= max_tokens`) + lazy per-worker shard mmaps
- `--amp bf16|none` with exact fp32 geometry, LayerNorm, Potts gauge/losses, and fp32 ModelEma
- Optional `--compile` (`torch.compile(..., dynamic=True)`) with canonical unwrapped checkpoints
- Forward & post-backward finiteness guard skipping optimizer/EMA/scheduler/step on any NaN/Inf
- Atomic crash-resumable `last.pt`, `best.pt`, `metrics.jsonl` (with dir fsync & orphan `.tmp_*` sweep)
- Optional single-flight snapshot-isolated `--hf-checkpoint-repo` sync with SIGTERM/exit flush
"""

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
import shutil
import signal
import threading
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .constants import NUM_CV_FOLDS
from .evaluate import evaluate_three_regimes
from .features import (
    DualGraphConfig,
    ModalityDropoutConfig,
    StratumWeightsConfig,
    TokenBatchConfig,
    TokenBudgetBatchSampler,
    VepShardTorchDataset,
    collate_vep_batch,
    scan_corpus_metadata,
)
from .losses import VepLossWeights, compute_vep_losses
from .model import VepModelConfig, VepPottsGnn, count_parameters


# ---------------------------------------------------------------------------
# Exact fp32 ModelEma (Authoritative Validation / Best / Export Weights)
# ---------------------------------------------------------------------------


def unwrap_model(model: nn.Module) -> nn.Module:
    """Returns underlying unwrapped nn.Module even when wrapped by `torch.compile`."""
    return getattr(model, "_orig_mod", model)


def canonical_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Returns CPU/device-preserving canonical state_dict free of `_orig_mod.` prefixes."""
    raw = unwrap_model(model).state_dict()
    return {
        (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v.detach().clone()
        for k, v in raw.items()
    }


class ModelEma:
    """Exact fp32 Exponential Moving Average shadow weights over canonical unwrapped parameters."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        if not math.isfinite(decay) or decay <= 0.0 or decay >= 1.0:
            raise ValueError(f"EMA decay must be in (0.0, 1.0), got {decay!r}")
        self.decay = float(decay)
        self.num_updates = 0
        unwrapped = unwrap_model(model)
        self.shadow: dict[str, Tensor] = {
            name: param.detach().to(dtype=torch.float32).clone()
            for name, param in unwrapped.named_parameters()
            if param.requires_grad
        }

    def effective_decay(self, step: int) -> float:
        return min(self.decay, float(1 + step) / float(10 + step))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d_eff = self.effective_decay(self.num_updates)
        one_minus_d = 1.0 - d_eff
        unwrapped = unwrap_model(model)
        for name, param in unwrapped.named_parameters():
            sp = self.shadow.get(name)
            if sp is not None:
                sp.mul_(d_eff).add_(
                    param.detach().to(dtype=torch.float32, device=sp.device),
                    alpha=one_minus_d,
                )

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, data: dict[str, Any], device: torch.device) -> None:
        self.decay = float(data["decay"])
        self.num_updates = int(data["num_updates"])
        loaded = data["shadow"]
        for k, sp in self.shadow.items():
            if k in loaded:
                sp.copy_(loaded[k].to(dtype=torch.float32, device=device))

    def full_model_state_dict(self, model: nn.Module) -> dict[str, Tensor]:
        """Builds a complete canonical state_dict replacing trainable params with fp32 EMA shadows."""
        sd = canonical_state_dict(model)
        for name, sp in self.shadow.items():
            if name in sd:
                sd[name] = sp.detach().to(dtype=torch.float32, device="cpu").clone()
        return sd

    @contextlib.contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        """Temporarily swaps EMA shadow weights into `model` for authoritative validation/export."""
        unwrapped = unwrap_model(model)
        backups: dict[str, Tensor] = {}
        with torch.no_grad():
            for name, param in unwrapped.named_parameters():
                sp = self.shadow.get(name)
                if sp is not None:
                    backups[name] = param.detach().clone()
                    param.copy_(sp.to(dtype=param.dtype, device=param.device))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in unwrapped.named_parameters():
                    bk = backups.get(name)
                    if bk is not None:
                        param.copy_(bk)


# ---------------------------------------------------------------------------
# Atomic Disk I/O, Directory fsync, Orphan `.tmp_*` Sweep & Crash-Safe JSONL
# ---------------------------------------------------------------------------


def _fsync_parent_dir(path: Path) -> None:
    try:
        fd = os.open(str(path.parent), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def sweep_orphan_temps(out_dir: Path) -> int:
    """Recursively removes orphaned `.tmp_*` files and directories in `out_dir` left by crashes."""
    if not out_dir.exists():
        return 0
    removed = 0
    for child in list(out_dir.iterdir()):
        if child.name.startswith(".tmp_"):
            try:
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    return removed


def atomic_save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Atomically writes a PyTorch checkpoint via `.tmp_<name>.<pid>` + fsync + os.replace + dir fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".tmp_{path.name}.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        _fsync_parent_dir(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_metrics_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically rewrites `metrics.jsonl` from validated epoch rows (zero torn lines)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".tmp_{path.name}.{os.getpid()}")
    content = "".join(json.dumps(r, sort_keys=False) + "\n" for r in rows).encode("utf-8")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        _fsync_parent_dir(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def load_validated_metrics_jsonl(path: Path) -> list[dict[str, Any]]:
    """Loads complete valid JSON lines from `metrics.jsonl`, discarding any torn trailing line."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            # Discard torn trailing line cleanly on crash recovery
            break
    return rows


# ---------------------------------------------------------------------------
# Single-Flight Snapshot-Isolated Optional HF Checkpoint Sync Worker
# ---------------------------------------------------------------------------


def _resolve_hf_token() -> str | None:
    """Reads HF_TOKEN from environment or `~/.env` without ever printing or logging secrets."""
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(key)
        if val and val.strip():
            return val.strip()
    env_path = Path.home() / ".env"
    if env_path.is_file():
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                t = line.strip()
                if not t or t.startswith("#") or "=" not in t:
                    continue
                k, v = t.split("=", 1)
                if k.strip() in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                    cleaned = v.strip().strip('"').strip("'")
                    if cleaned:
                        return cleaned
        except OSError:
            pass
    return None


class SingleFlightHfSyncer:
    """Latest-wins single-flight background uploader reading immutable `.tmp_hf_snap_*` bundles."""

    def __init__(self, repo_id: str | None, out_dir: Path, subdir: str = "checkpoints") -> None:
        self.repo_id = repo_id
        self.out_dir = out_dir
        self.subdir = subdir
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending_snap: Path | None = None
        self._stop = False
        self._thread: threading.Thread | None = None
        self._token = _resolve_hf_token() if repo_id else None
        if self.repo_id:
            self._thread = threading.Thread(target=self._run, name="hf-ckpt-sync", daemon=True)
            self._thread.start()

    def enqueue_epoch_snapshot(self, epoch: int, filenames: tuple[str, ...]) -> None:
        if not self.repo_id:
            return
        snap_dir = self.out_dir / f".tmp_hf_snap_ep{epoch}_{os.getpid()}_{int(time.time() * 1000)}"
        snap_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for name in filenames:
            src = self.out_dir / name
            if not src.is_file():
                continue
            dst = snap_dir / name
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            copied += 1
        if copied == 0:
            shutil.rmtree(snap_dir, ignore_errors=True)
            return

        with self._cond:
            old = self._pending_snap
            self._pending_snap = snap_dir
            self._cond.notify()
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)

    def _upload_snapshot(self, snap_dir: Path) -> None:
        try:
            from huggingface_hub import HfApi  # type: ignore[import-not-found]
        except ImportError:
            print("[hf-sync] huggingface_hub not installed; skipping remote checkpoint sync", flush=True)
            return
        api = HfApi(token=self._token)
        for attempt in range(3):
            try:
                api.upload_folder(
                    folder_path=str(snap_dir),
                    path_in_repo=self.subdir,
                    repo_id=self.repo_id,
                    repo_type="model",
                )
                return
            except Exception as err:
                if attempt == 2:
                    print(f"[hf-sync] WARNING: upload failed after 3 attempts: {type(err).__name__}", flush=True)
                else:
                    time.sleep(2.0 * (attempt + 1))

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._pending_snap is None and not self._stop:
                    self._cond.wait(timeout=1.0)
                snap = self._pending_snap
                self._pending_snap = None
                stopping = self._stop and snap is None
            if stopping:
                return
            if snap is not None:
                try:
                    self._upload_snapshot(snap)
                finally:
                    shutil.rmtree(snap, ignore_errors=True)

    def flush_and_close(self, timeout_secs: float = 30.0) -> None:
        if self._thread is None:
            return
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=timeout_secs)
        with self._cond:
            if self._pending_snap is not None:
                shutil.rmtree(self._pending_snap, ignore_errors=True)
                self._pending_snap = None


# ---------------------------------------------------------------------------
# Typed Training Config & Core Training Loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VepTrainConfig:
    """Immutable training configuration persisted inside checkpoints."""

    val_fold: int = 1
    epochs: int = 100
    lr: float = 1.0e-3
    lr_min: float = 2.0e-5
    warmup_steps: int = 500
    weight_decay: float = 1.0e-2
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.999
    amp: str = "bf16"
    compile_model: bool = False
    seed: int = 42
    num_workers: int = 8
    max_nonfinite_steps: int = 5
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    batch: TokenBatchConfig = TokenBatchConfig()
    stratum_weights: StratumWeightsConfig = StratumWeightsConfig()
    dropout_cfg: ModalityDropoutConfig = ModalityDropoutConfig()
    loss_weights: VepLossWeights = VepLossWeights()

    def __post_init__(self) -> None:
        if not (0 <= self.val_fold < NUM_CV_FOLDS):
            raise ValueError(f"val_fold must be in 0..{NUM_CV_FOLDS - 1}, got {self.val_fold}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.amp not in ("bf16", "none"):
            raise ValueError(f"amp must be 'bf16' or 'none', got {self.amp!r}")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0.0, 1.0), got {self.ema_decay}")
        if self.lr_min <= 0.0 or self.lr_min > self.lr:
            raise ValueError(f"Invalid LR bounds lr={self.lr}, lr_min={self.lr_min}")
        if self.max_nonfinite_steps < 1:
            raise ValueError("max_nonfinite_steps must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "val_fold": self.val_fold,
            "epochs": self.epochs,
            "lr": self.lr,
            "lr_min": self.lr_min,
            "warmup_steps": self.warmup_steps,
            "weight_decay": self.weight_decay,
            "grad_clip_norm": self.grad_clip_norm,
            "ema_decay": self.ema_decay,
            "amp": self.amp,
            "compile_model": self.compile_model,
            "seed": self.seed,
            "num_workers": self.num_workers,
            "max_nonfinite_steps": self.max_nonfinite_steps,
            "max_train_samples": self.max_train_samples,
            "max_val_samples": self.max_val_samples,
            "batch": asdict(self.batch),
            "stratum_weights": asdict(self.stratum_weights),
            "dropout_cfg": asdict(self.dropout_cfg),
            "loss_weights": self.loss_weights.to_dict(),
        }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["torch_cuda"])
        except Exception:
            pass


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in unwrap_model(model).named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "ln" in name or "norm" in name or "emb" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.98),
        eps=1.0e-8,
    )


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    lr_min_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(int(total_steps), 1)
    warm = min(max(int(warmup_steps), 0), total)

    def lr_lambda(step: int) -> float:
        if warm > 0 and step < warm:
            return float(step + 1) / float(warm)
        denom = max(total - warm, 1)
        prog = min(max(float(step - warm) / float(denom), 0.0), 1.0)
        return lr_min_ratio + 0.5 * (1.0 - lr_min_ratio) * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _validate_resume_compat(
    ckpt: dict[str, Any],
    model_cfg: VepModelConfig,
    train_cfg: VepTrainConfig,
) -> None:
    saved_m = ckpt.get("model_config", {})
    for key in ("hidden_dim", "msg_dim", "ffn_dim", "j_head_hidden", "global_ctx_bottleneck", "num_layers", "k_neighbors", "num_rbf", "max_rel_pos"):
        if int(saved_m.get(key, -1)) != getattr(model_cfg, key):
            raise ValueError(
                f"--resume config mismatch on model_config.{key}: checkpoint has {saved_m.get(key)}, current has {getattr(model_cfg, key)}"
            )
    saved_t = ckpt.get("train_config", {})
    if int(saved_t.get("val_fold", -1)) != train_cfg.val_fold:
        raise ValueError(
            f"--resume val_fold mismatch: checkpoint has {saved_t.get('val_fold')}, current has {train_cfg.val_fold}"
        )


def train_vep_model(
    *,
    shards_dir: str | Path,
    out_dir: str | Path,
    model_cfg: VepModelConfig,
    train_cfg: VepTrainConfig,
    device: torch.device,
    resume_path: str | Path | None = None,
    hf_checkpoint_repo: str | None = None,
    hf_subdir: str = "checkpoints",
) -> dict[str, Any]:
    """Runs crash-resumable training with per-epoch 3-regime unseen-fold validation."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    sweep_orphan_temps(out_p)

    # Prime a clean single-threaded forkserver BEFORE CUDA initialization and
    # before starting SingleFlightHfSyncer, avoiding POSIX fork() deadlocks in
    # multi-worker DataLoaders once background upload threads are active.
    mp_ctx = None
    if train_cfg.num_workers > 0:
        import multiprocessing as mp

        if "forkserver" in mp.get_all_start_methods():
            from multiprocessing import forkserver

            mp_ctx = mp.get_context("forkserver")
            mp_ctx.set_forkserver_preload(["numpy", "torch"])
            forkserver.ensure_running()

    seed_everything(train_cfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_folds = {f for f in range(NUM_CV_FOLDS) if f != train_cfg.val_fold}
    shard_files, train_metas = scan_corpus_metadata(
        shards_dir, folds=train_folds, max_samples=train_cfg.max_train_samples
    )
    _, val_metas = scan_corpus_metadata(
        shards_dir, folds={train_cfg.val_fold}, max_samples=train_cfg.max_val_samples
    )
    if not train_metas:
        raise ValueError(f"No training records found in {shards_dir} for folds={sorted(train_folds)}")

    graph_cfg = DualGraphConfig.for_k(
        k_neighbors=model_cfg.k_neighbors,
        num_rbf=model_cfg.num_rbf,
        max_rel_pos=model_cfg.max_rel_pos,
    )
    train_ds = VepShardTorchDataset(
        shard_dir=shards_dir,
        shard_files=shard_files,
        metas=train_metas,
        is_training=True,
        forced_regime=None,
        graph_cfg=graph_cfg,
        dropout_cfg=train_cfg.dropout_cfg,
        base_seed=train_cfg.seed,
    )
    train_sampler = TokenBudgetBatchSampler(
        metas=train_metas,
        max_tokens=train_cfg.batch.max_tokens,
        max_batch_size=train_cfg.batch.max_batch_size,
        max_effective_len=train_cfg.dropout_cfg.max_train_crop_len,
        stratum_weights=train_cfg.stratum_weights,
        shuffle=True,
        seed=train_cfg.seed,
        bucket_jitter=train_cfg.batch.bucket_jitter,
    )

    model: nn.Module = VepPottsGnn(model_cfg).to(device)
    param_counts = count_parameters(model)
    ema = ModelEma(model, decay=train_cfg.ema_decay) if train_cfg.ema_decay > 0.0 else None

    if train_cfg.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model, dynamic=True)  # type: ignore[assignment]

    steps_per_epoch_est = max(len(train_sampler), 1)
    total_steps_est = steps_per_epoch_est * train_cfg.epochs
    optimizer = build_optimizer(model, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    scheduler = build_cosine_scheduler(
        optimizer,
        warmup_steps=train_cfg.warmup_steps,
        total_steps=total_steps_est,
        lr_min_ratio=train_cfg.lr_min / train_cfg.lr,
    )

    metrics_path = out_p / "metrics.jsonl"
    last_ckpt_path = out_p / "last.pt"
    best_ckpt_path = out_p / "best.pt"

    start_epoch = 1
    global_step = 0
    best_val_nll = float("inf")
    metrics_rows: list[dict[str, Any]] = []

    if resume_path is not None:
        rp = Path(resume_path)
        ckpt = torch.load(rp, map_location="cpu", weights_only=False)
        _validate_resume_compat(ckpt, model_cfg, train_cfg)
        clean_sd = {
            (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
            for k, v in ckpt["model_state_dict"].items()
        }
        unwrap_model(model).load_state_dict(clean_sd, strict=True)
        if ema is not None:
            if ckpt.get("ema_meta") is not None:
                ema.load_state_dict(ckpt["ema_meta"], device=device)
            elif ckpt.get("ema_state_dict") is not None:
                ema_sd = {
                    (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
                    for k, v in ckpt["ema_state_dict"].items()
                }
                for name, sp in ema.shadow.items():
                    if name in ema_sd:
                        sp.copy_(ema_sd[name].to(dtype=torch.float32, device=device))
                ema.num_updates = max(int(ckpt.get("global_step", 0)), 0)
            else:
                # Sync EMA shadow from loaded model weights so untrained random init never leaks into EMA
                for name, param in unwrap_model(model).named_parameters():
                    sp = ema.shadow.get(name)
                    if sp is not None:
                        sp.copy_(param.detach().to(dtype=torch.float32, device=device))
                ema.num_updates = max(int(ckpt.get("global_step", 0)), 0)
        if ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("rng_state") is not None:
            restore_rng_state(ckpt["rng_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_val_nll = float(ckpt.get("best_val_nll", float("inf")))
        metrics_rows = [r for r in load_validated_metrics_jsonl(metrics_path) if int(r.get("epoch", 0)) < start_epoch]

    hf_syncer = SingleFlightHfSyncer(hf_checkpoint_repo, out_p, subdir=hf_subdir)
    stop_requested = False

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _handle_sigterm)

    amp_enabled = (train_cfg.amp == "bf16") and (device.type == "cuda")
    use_aux = train_cfg.loss_weights.any_aux_enabled()
    consecutive_nonfinite = 0
    last_eval: dict[str, Any] = {}

    try:
        for epoch in range(start_epoch, train_cfg.epochs + 1):
            t_ep0 = time.perf_counter()
            train_ds.set_epoch(epoch)
            train_sampler.set_epoch(epoch)
            loader = DataLoader(
                train_ds,
                batch_sampler=train_sampler,
                num_workers=train_cfg.num_workers,
                collate_fn=collate_vep_batch,
                pin_memory=(device.type == "cuda"),
                persistent_workers=False,
                multiprocessing_context=(mp_ctx if train_cfg.num_workers > 0 else None),
            )

            model.train()
            ep_loss_sum = 0.0
            ep_terms_sum: dict[str, float] = {}
            ep_steps = 0
            ep_tokens = 0
            ep_skipped_nonfinite = 0

            for batch_cpu in loader:
                active_h_slots = tuple(
                    h_slot
                    for h_slot in range(int(batch_cpu["homolog_valid"].shape[1]))
                    if bool(batch_cpu["homolog_valid"][:, h_slot].any().item())
                )
                batch = {
                    k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch_cpu.items()
                }
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    outputs = model(batch, return_aux=use_aux)
                breakdown = compute_vep_losses(
                    outputs,
                    batch,
                    train_cfg.loss_weights,
                    active_homolog_slots=active_h_slots,
                )

                # Guard 1: forward loss finiteness BEFORE backward
                if not bool(torch.isfinite(breakdown.total).item()):
                    consecutive_nonfinite += 1
                    ep_skipped_nonfinite += 1
                    print(
                        f"[nonfinite-forward] ep={epoch} step={global_step} consecutive={consecutive_nonfinite} "
                        f"accs={batch_cpu['accessions'][:4]} lens={batch_cpu['lengths'][:4].tolist()} "
                        f"terms={breakdown.as_float_dict()}",
                        flush=True,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    if consecutive_nonfinite >= train_cfg.max_nonfinite_steps:
                        raise RuntimeError(f"Aborted after {consecutive_nonfinite} consecutive non-finite steps")
                    continue

                breakdown.total.backward()

                # Guard 2: post-backward clipped gradient finiteness BEFORE optimizer/EMA/scheduler/step!
                grad_norm_t = torch.nn.utils.clip_grad_norm_(
                    unwrap_model(model).parameters(),
                    max_norm=train_cfg.grad_clip_norm,
                )
                grad_norm = float(grad_norm_t.detach().item())
                if not math.isfinite(grad_norm):
                    consecutive_nonfinite += 1
                    ep_skipped_nonfinite += 1
                    print(
                        f"[nonfinite-grad] ep={epoch} step={global_step} consecutive={consecutive_nonfinite} "
                        f"grad_norm={grad_norm} accs={batch_cpu['accessions'][:4]} "
                        f"lens={batch_cpu['lengths'][:4].tolist()} terms={breakdown.as_float_dict()}",
                        flush=True,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    if consecutive_nonfinite >= train_cfg.max_nonfinite_steps:
                        raise RuntimeError(f"Aborted after {consecutive_nonfinite} consecutive non-finite steps")
                    continue

                consecutive_nonfinite = 0
                optimizer.step()
                if ema is not None:
                    ema.update(model)
                scheduler.step()
                global_step += 1

                ep_steps += 1
                ep_tokens += int(batch_cpu["lengths"].sum().item())
                term_dict = breakdown.as_float_dict()
                ep_loss_sum += term_dict["total"]
                for tk, tv in term_dict.items():
                    ep_terms_sum[tk] = ep_terms_sum.get(tk, 0.0) + tv

            # Authoritative 3-regime validation using EMA weights (if enabled)
            val_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
            with val_ctx:
                last_eval = evaluate_three_regimes(
                    model=unwrap_model(model),  # type: ignore[arg-type]
                    shard_dir=shards_dir,
                    shard_files=shard_files,
                    val_metas=val_metas,
                    device=device,
                    graph_cfg=graph_cfg,
                    eval_max_tokens=train_cfg.batch.eval_max_tokens,
                    max_batch_size=train_cfg.batch.max_batch_size,
                    num_workers=train_cfg.num_workers,
                    use_bf16=amp_enabled,
                    multiprocessing_context=mp_ctx,
                )

            dual_nll = float(last_eval["bimodal_regimes"]["3d_plus_msa"]["wt_nll"])
            # Primary selection metric: bimodal 3D+MSA WT NLL (fallback to unimodal MSA if val slice has 0 bimodal)
            if not math.isfinite(dual_nll) or last_eval["cohort_counts"]["bimodal_3d_and_msa"] == 0:
                unim = last_eval.get("unimodal_strata", {}).get("msa_only_native")
                val_metric = float(unim["wt_nll"]) if unim is not None else float("inf")
            else:
                val_metric = dual_nll

            is_best = math.isfinite(val_metric) and val_metric < best_val_nll
            if is_best:
                best_val_nll = val_metric

            ep_elapsed = time.perf_counter() - t_ep0
            mean_terms = {k: v / max(ep_steps, 1) for k, v in ep_terms_sum.items()}
            row = {
                "epoch": epoch,
                "global_step": global_step,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_steps": ep_steps,
                "train_tokens": ep_tokens,
                "skipped_nonfinite": ep_skipped_nonfinite,
                "train_loss": ep_loss_sum / max(ep_steps, 1),
                "train_terms": mean_terms,
                "val_metric_nll": val_metric,
                "best_val_nll": best_val_nll,
                "is_best": is_best,
                "eval": last_eval,
                "elapsed_secs": round(ep_elapsed, 3),
                "tokens_per_sec": round(ep_tokens / max(ep_elapsed, 1.0e-6), 1),
            }
            metrics_rows.append(row)

            # Save canonical unwrapped checkpoints atomically
            raw_sd_cpu = {k: v.detach().cpu() for k, v in canonical_state_dict(model).items()}
            ema_full_sd = ema.full_model_state_dict(model) if ema is not None else None
            last_payload: dict[str, Any] = {
                "epoch": epoch,
                "global_step": global_step,
                "best_val_nll": best_val_nll,
                "weights_source": "ema" if ema is not None else "raw",
                "model_config": model_cfg.to_dict(),
                "train_config": train_cfg.to_dict(),
                "param_counts": param_counts,
                "model_state_dict": raw_sd_cpu,
                "ema_state_dict": ema_full_sd,
                "ema_meta": ema.state_dict() if ema is not None else None,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "rng_state": capture_rng_state(),
            }
            atomic_save_checkpoint(last_ckpt_path, last_payload)

            if is_best:
                best_payload: dict[str, Any] = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "best_val_nll": best_val_nll,
                    "weights_source": "ema" if ema is not None else "raw",
                    "model_config": model_cfg.to_dict(),
                    "train_config": train_cfg.to_dict(),
                    "param_counts": param_counts,
                    "model_state_dict": ema_full_sd if ema_full_sd is not None else raw_sd_cpu,
                    "ema_state_dict": ema_full_sd,
                    "eval": last_eval,
                }
                atomic_save_checkpoint(best_ckpt_path, best_payload)

            atomic_write_metrics_jsonl(metrics_path, metrics_rows)
            hf_syncer.enqueue_epoch_snapshot(epoch, ("last.pt", "best.pt", "metrics.jsonl"))

            print(
                f"[epoch {epoch}/{train_cfg.epochs}] step={global_step} train_loss={row['train_loss']:.4f} "
                f"val_3d_msa_nll={val_metric:.4f} best={best_val_nll:.4f} "
                f"mono={last_eval['monotonicity_gate']['passed']} "
                f"tok/s={row['tokens_per_sec']:.0f} ({ep_elapsed:.1f}s)",
                flush=True,
            )
            if stop_requested:
                print("[train] SIGTERM received; exiting cleanly after atomic epoch checkpoint.", flush=True)
                break
    finally:
        train_ds.close()
        hf_syncer.flush_and_close(timeout_secs=30.0)
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, prev_sigterm)

    return {
        "out_dir": str(out_p),
        "param_counts": param_counts,
        "epochs_completed": len(metrics_rows),
        "global_step": global_step,
        "best_val_nll": best_val_nll,
        "last_eval": last_eval,
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Train PVVEP01 Edge-Gated Factored Potts GNN on PVVSHD01 shards.")
    parser.add_argument("--shards-dir", required=True, help="Directory containing shard_*.pvvshd and manifest.json")
    parser.add_argument("--out-dir", required=True, help="Output directory for checkpoints and metrics.jsonl")
    parser.add_argument("--val-fold", type=int, default=1, help="Held-out unseen validation fold (default: 1)")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden width d (multiple of 16; default: 128)")
    parser.add_argument("--num-layers", type=int, default=4, help="Number of EdgeGatedMpnnLayer blocks (default: 4)")
    parser.add_argument("--k-neighbors", type=int, default=32, help="Unified dual-graph degree k (default: 32)")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=16_384, help="Strict padded B * L_max training token budget")
    parser.add_argument("--eval-max-tokens", type=int, default=8_192, help="Strict padded B * L_max val token budget")
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--lr-min", type=float, default=2.0e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--amp", default="bf16", choices=("bf16", "none"))
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(..., dynamic=True)")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap for local CPU dry-runs")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional cap for local CPU dry-runs")
    parser.add_argument("--resume", default=None, help="Path to last.pt to resume crash-atomically")
    parser.add_argument("--hf-checkpoint-repo", default=None, help="Optional Hugging Face model repo for async sync")
    parser.add_argument("--hf-subdir", default="checkpoints")
    # Stratum weights
    parser.add_argument("--pdb100-weight", type=float, default=1.2)
    parser.add_argument("--afdb-weight", type=float, default=1.0)
    parser.add_argument("--msa-only-weight", type=float, default=1.0)
    # Individually toggleable loss weights (enables 1-flag baseline vs. aux ablations)
    parser.add_argument("--w-potts-wt", type=float, default=1.0)
    parser.add_argument("--w-potts-homolog", type=float, default=0.5)
    parser.add_argument("--w-deep-kl", type=float, default=0.5)
    parser.add_argument("--w-indel", type=float, default=0.25)
    parser.add_argument("--w-j-l2", type=float, default=1.0e-2)
    parser.add_argument("--w-aux-interface", type=float, default=0.10)
    parser.add_argument("--w-aux-func-sites", type=float, default=0.15)
    parser.add_argument("--w-aux-dynamics", type=float, default=0.10)
    parser.add_argument("--w-aux-pvtopo", type=float, default=0.10)
    parser.add_argument("--w-aux-phylo-rate", type=float, default=0.05)
    parser.add_argument("--disable-all-aux", action="store_true", help="Zero all 5 privileged aux head weights (ablation)")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    model_cfg = VepModelConfig.for_hidden_dim(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        k_neighbors=args.k_neighbors,
        dropout=args.dropout,
    )
    loss_weights = VepLossWeights(
        w_potts_wt=args.w_potts_wt,
        w_potts_homolog=args.w_potts_homolog,
        w_deep_kl=args.w_deep_kl,
        w_indel=args.w_indel,
        w_j_l2=args.w_j_l2,
        w_aux_interface=0.0 if args.disable_all_aux else args.w_aux_interface,
        w_aux_func_sites=0.0 if args.disable_all_aux else args.w_aux_func_sites,
        w_aux_dynamics=0.0 if args.disable_all_aux else args.w_aux_dynamics,
        w_aux_pvtopo=0.0 if args.disable_all_aux else args.w_aux_pvtopo,
        w_aux_phylo_rate=0.0 if args.disable_all_aux else args.w_aux_phylo_rate,
    )
    train_cfg = VepTrainConfig(
        val_fold=args.val_fold,
        epochs=args.epochs,
        lr=args.lr,
        lr_min=args.lr_min,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        ema_decay=args.ema_decay,
        amp=args.amp,
        compile_model=args.compile,
        seed=args.seed,
        num_workers=args.num_workers,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        batch=TokenBatchConfig(
            max_tokens=args.max_tokens,
            max_batch_size=args.max_batch_size,
            eval_max_tokens=args.eval_max_tokens,
        ),
        stratum_weights=StratumWeightsConfig(
            pdb100=args.pdb100_weight,
            afdb_swissprot=args.afdb_weight,
            msa_only=args.msa_only_weight,
        ),
        loss_weights=loss_weights,
    )
    summary = train_vep_model(
        shards_dir=args.shards_dir,
        out_dir=args.out_dir,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        device=device,
        resume_path=args.resume,
        hf_checkpoint_repo=args.hf_checkpoint_repo,
        hf_subdir=args.hf_subdir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _cli()
