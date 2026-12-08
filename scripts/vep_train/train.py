# SPDX-License-Identifier: AGPL-3.0-or-later
"""GPU/CPU trainer for PVVEP01 Edge-Gated Factored Potts GNN (`RM-178` Phase 2).

Features:
- Default `--val-fold 1` (16,811 val / 92,296 train) with natural cluster-uniform stratum weights
- Strict padded token-budget batching (`B * L_max <= max_tokens`) + persistent workers with immutable `EpochSampleIndex`
- `--amp bf16|none` with exact fp32 geometry, LayerNorm, Potts gauge/losses, CUDA fused AdamW, and vectorized foreach fp32 ModelEma
- Optional `--compile` (`torch.compile(..., dynamic=True)`) used for both training & EMA validation with canonical unwrapped checkpoints
- Single-sync post-backward finiteness guard skipping optimizer/EMA/scheduler/step on any NaN/Inf + on-device epoch loss accumulation
- Configurable `--eval-every N` (full 5-pass 3-regime on Epoch 1 / N-th / final; fast bimodal `3D+MSA` on off-epochs) & opt-in `--profile-steps N`
- Atomic crash-resumable `last.pt`, `best.pt`, `metrics.jsonl` (with dir fsync & orphan `.tmp_*` sweep)
- Optional single-flight snapshot-isolated `--hf-checkpoint-repo` sync with SIGTERM/exit flush
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import contextlib
from dataclasses import asdict, dataclass
from enum import Enum
import gzip
import inspect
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

from .constants import MsaSupervisionPolicy, NUM_CV_FOLDS
from .evaluate import (
    EvalMode,
    evaluate_fast_dual_only,
    evaluate_three_regimes,
    shutdown_dataloader_workers,
)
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
from .losses import LOSS_TERM_KEYS, VepLossWeights, compute_vep_losses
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
        self._bound_model_id: int = -1
        self._bound_param_device: torch.device | None = None
        self._bound_param_dtype: torch.dtype | None = None
        self._shadow_list: list[Tensor] = []
        self._param_list: list[nn.Parameter] = []
        self._can_foreach: bool = False
        self._bind_model(unwrapped)

    def _bind_model(self, unwrapped: nn.Module) -> None:
        shadows: list[Tensor] = []
        params: list[nn.Parameter] = []
        for name, param in unwrapped.named_parameters():
            sp = self.shadow.get(name)
            if sp is not None:
                shadows.append(sp)
                params.append(param)
        self._bound_model_id = id(unwrapped)
        self._bound_param_device = params[0].device if params else None
        self._bound_param_dtype = params[0].dtype if params else None
        self._shadow_list = shadows
        self._param_list = params
        self._can_foreach = (
            bool(shadows)
            and hasattr(torch, "_foreach_lerp_")
            and all(
                sp.device == p.device and sp.dtype == torch.float32 and p.dtype == torch.float32
                for sp, p in zip(shadows, params)
            )
        )

    def effective_decay(self, step: int) -> float:
        return min(self.decay, float(1 + step) / float(10 + step))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d_eff = self.effective_decay(self.num_updates)
        one_minus_d = 1.0 - d_eff
        unwrapped = unwrap_model(model)
        if id(unwrapped) != self._bound_model_id or (
            self._param_list
            and (
                self._param_list[0].device != self._bound_param_device
                or self._param_list[0].dtype != self._bound_param_dtype
            )
        ):
            self._bind_model(unwrapped)
        if self._can_foreach:
            # Batched multi-tensor lerp: shadow = shadow + (1 - d_eff) * (param - shadow) = d_eff * shadow + (1 - d_eff) * param
            torch._foreach_lerp_(self._shadow_list, self._param_list, one_minus_d)
        else:
            for sp, param in zip(self._shadow_list, self._param_list):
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
        device_changed = False
        for k, sp in list(self.shadow.items()):
            if k in loaded:
                src = loaded[k].to(dtype=torch.float32, device=device)
                if sp.device == device and sp.dtype == torch.float32:
                    sp.copy_(src)
                else:
                    self.shadow[k] = src.clone()
                    device_changed = True
        if device_changed:
            self._bound_model_id = -1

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


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    """Atomically writes raw bytes via `.tmp_<name>.<pid>` + fsync + os.replace + dir fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".tmp_{path.name}.{os.getpid()}")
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


def atomic_write_metrics_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically rewrites `metrics.jsonl` from validated epoch rows (zero torn lines)."""
    content = "".join(json.dumps(r, sort_keys=False) + "\n" for r in rows).encode("utf-8")
    _atomic_write_bytes(path, content)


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


class SelectMetric(str, Enum):
    """Lower-is-better `best.pt` selection criterion on bimodal `3D+MSA` validation."""

    DUAL_WT_NLL = "dual_wt_nll"
    HOMOLOG_NLL = "homolog_nll"
    HOMOLOG_PLUS_KL = "homolog_plus_kl"
    COMPOSITE = "composite"


SELECT_METRIC_CHOICES: tuple[str, ...] = tuple(m.value for m in SelectMetric)


def compute_selection_metric(eval_report: dict[str, Any], select_metric: str | SelectMetric) -> float:
    """Computes lower-is-better checkpoint selection scalar from `evaluate_three_regimes` or `evaluate_fast_dual_only`.

    Uses bimodal `3d_plus_msa` (available on every epoch including `fast_dual_only`) with fallback
    to `unimodal_strata.msa_only_native` when the validation slice contains zero bimodal records.
    """
    metric_name = select_metric.value if isinstance(select_metric, SelectMetric) else str(select_metric)
    bimodal_cnt = int(eval_report.get("cohort_counts", {}).get("bimodal_3d_and_msa", 0))
    reg: dict[str, Any] | None = (
        eval_report.get("bimodal_regimes", {}).get("3d_plus_msa")
        if bimodal_cnt > 0
        else eval_report.get("unimodal_strata", {}).get("msa_only_native")
    )
    if reg is None:
        return float("inf")

    wt_raw = reg.get("wt_nll")
    wt_val = float(wt_raw) if wt_raw is not None else float("inf")

    if metric_name == SelectMetric.DUAL_WT_NLL.value:
        if not math.isfinite(wt_val) and bimodal_cnt > 0:
            unim = eval_report.get("unimodal_strata", {}).get("msa_only_native")
            return float(unim["wt_nll"]) if (unim is not None and unim.get("wt_nll") is not None) else float("inf")
        return wt_val

    hom_raw = reg.get("homolog_nll")
    if metric_name == SelectMetric.HOMOLOG_NLL.value:
        if hom_raw is None:
            return float("inf")
        hom_val = float(hom_raw)
        return hom_val if math.isfinite(hom_val) else float("inf")

    kl_raw = reg.get("deep_msa_kl")
    if hom_raw is None or kl_raw is None:
        return float("inf")
    hom_val = float(hom_raw)
    kl_val = float(kl_raw)
    if not (math.isfinite(hom_val) and math.isfinite(kl_val)):
        return float("inf")

    if metric_name == SelectMetric.HOMOLOG_PLUS_KL.value:
        return hom_val + kl_val
    if metric_name == SelectMetric.COMPOSITE.value:
        if not math.isfinite(wt_val):
            return float("inf")
        return 0.5 * hom_val + 0.5 * kl_val + 0.25 * wt_val
    raise ValueError(f"Unsupported select_metric={select_metric!r}; expected one of {SELECT_METRIC_CHOICES}")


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
    eval_every: int = 1
    profile_steps: int = 0
    select_metric: str | SelectMetric = SelectMetric.DUAL_WT_NLL.value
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
        if self.eval_every < 1:
            raise ValueError(f"eval_every must be >= 1, got {self.eval_every}")
        if self.profile_steps < 0:
            raise ValueError(f"profile_steps must be >= 0, got {self.profile_steps}")
        metric_str = self.select_metric.value if isinstance(self.select_metric, SelectMetric) else str(self.select_metric)
        if metric_str not in SELECT_METRIC_CHOICES:
            raise ValueError(f"select_metric must be one of {SELECT_METRIC_CHOICES}, got {self.select_metric!r}")

    def select_metric_str(self) -> str:
        return self.select_metric.value if isinstance(self.select_metric, SelectMetric) else str(self.select_metric)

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
            "eval_every": self.eval_every,
            "profile_steps": self.profile_steps,
            "select_metric": self.select_metric_str(),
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


def _adamw_supports_fused() -> bool:
    try:
        return "fused" in inspect.signature(torch.optim.AdamW).parameters
    except (TypeError, ValueError):
        return False


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    *,
    fused: bool | None = None,
) -> torch.optim.AdamW:
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in unwrap_model(model).named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or name.endswith(".bias")
            or name.endswith("pssm_blosum_logits")
            or name.endswith("ctmc_pi_logits")
            or name.endswith("ctmc_s_raw_sym")
            or "ln" in name
            or "norm" in name
            or "emb" in name
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    all_params = decay_params + no_decay_params
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if fused is None:
        use_fused = _adamw_supports_fused() and bool(all_params) and all(p.is_cuda for p in all_params)
    else:
        use_fused = bool(fused) and _adamw_supports_fused()

    if use_fused:
        try:
            return torch.optim.AdamW(
                param_groups,
                lr=lr,
                betas=(0.9, 0.98),
                eps=1.0e-8,
                fused=True,
            )
        except (RuntimeError, ValueError, TypeError):
            pass

    return torch.optim.AdamW(
        param_groups,
        lr=lr,
        betas=(0.9, 0.98),
        eps=1.0e-8,
    )


def load_optimizer_state_dict_compat(
    optimizer: torch.optim.Optimizer,
    saved_state_dict: dict[str, Any],
) -> None:
    """Loads an AdamW state_dict across unfused <-> fused backends cleanly (`INV-VEP-OPT-RESUME-1`).

    Reconciles each saved param_group's execution-backend flags (`fused`, `foreach`) to the live
    target optimizer BEFORE `load_state_dict`, so PyTorch's parameter policy automatically places
    `state[p]["step"]` on the parameter's device when `fused=True` and never silently disables
    CUDA fused kernels when resuming an unfused checkpoint.
    """
    saved_groups = saved_state_dict.get("param_groups", [])
    live_groups = optimizer.param_groups
    if len(saved_groups) == len(live_groups):
        reconciled_groups: list[dict[str, Any]] = []
        for live_g, saved_g in zip(live_groups, saved_groups):
            ng = dict(saved_g)
            for flag_key in ("fused", "foreach"):
                if flag_key in live_g:
                    ng[flag_key] = live_g[flag_key]
            reconciled_groups.append(ng)
        adapted_sd = dict(saved_state_dict)
        adapted_sd["param_groups"] = reconciled_groups
        optimizer.load_state_dict(adapted_sd)
    else:
        optimizer.load_state_dict(saved_state_dict)


def _compute_profile_schedule(profile_steps: int, steps_in_epoch: int) -> tuple[int, int, int]:
    """Returns `(wait, warmup, active)` for single-window profiling (`repeat=1`)."""
    n_act = max(int(profile_steps), 1)
    total = max(int(steps_in_epoch), 1)
    if total >= 10 + n_act:
        return (5, 5, n_act)
    if total >= 2 + n_act:
        rem = total - n_act
        warmup = min(5, max(1, rem // 2))
        wait = rem - warmup
        return (wait, warmup, n_act)
    if total >= 2:
        return (0, 1, max(1, min(n_act, total - 1)))
    return (0, 0, 1)


def _export_profiler_artifacts(prof: Any, out_dir: Path, device: torch.device) -> None:
    """Atomically writes `<out_dir>/profile_trace.json.gz` and `<out_dir>/profile_summary.txt`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    tmp_json = out_dir / f".tmp_profile_trace.json.{pid}"
    tmp_gz = out_dir / f".tmp_profile_trace.json.gz.{pid}"
    trace_gz = out_dir / "profile_trace.json.gz"
    try:
        prof.export_chrome_trace(str(tmp_json))
        with open(tmp_json, "rb") as src_fh, open(tmp_gz, "wb") as raw_gz_fh:
            with gzip.GzipFile(filename="profile_trace.json", mode="wb", fileobj=raw_gz_fh, compresslevel=6) as gz_fh:
                shutil.copyfileobj(src_fh, gz_fh, length=1 << 20)
            raw_gz_fh.flush()
            os.fsync(raw_gz_fh.fileno())
        os.replace(tmp_gz, trace_gz)
        _fsync_parent_dir(trace_gz)
    except BaseException:
        tmp_gz.unlink(missing_ok=True)
        raise
    finally:
        tmp_json.unlink(missing_ok=True)

    avgs = prof.key_averages()
    sections: list[str] = []
    if device.type == "cuda":
        sections.append("=== Top-25 Operators by self_cuda_time_total ===")
        sections.append(avgs.table(sort_by="self_cuda_time_total", row_limit=25))
    sections.append("=== Top-25 Operators by self_cpu_time_total ===")
    sections.append(avgs.table(sort_by="self_cpu_time_total", row_limit=25))
    sections.append("=== Top-25 Operators by cpu_time_total ===")
    sections.append(avgs.table(sort_by="cpu_time_total", row_limit=25))
    summary_text = "\n\n".join(sections) + "\n"
    _atomic_write_bytes(out_dir / "profile_summary.txt", summary_text.encode("utf-8"))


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


def prime_forkserver(num_workers: int) -> Any:
    """Primes a clean single-threaded forkserver BEFORE CUDA init and background threads.

    Returns the multiprocessing context when `num_workers > 0` and `forkserver` is available,
    otherwise `None`. Avoids POSIX fork() deadlocks in multi-worker DataLoaders once background
    threads (e.g., SingleFlightHfSyncer) or CUDA contexts are active.
    """
    if num_workers <= 0:
        return None
    import multiprocessing as mp

    if "forkserver" not in mp.get_all_start_methods():
        return None
    from multiprocessing import forkserver

    mp_ctx = mp.get_context("forkserver")
    mp_ctx.set_forkserver_preload(["numpy", "torch"])
    forkserver.ensure_running()
    return mp_ctx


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

    mp_ctx = prime_forkserver(train_cfg.num_workers)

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
        include_epoch=True,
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
            load_optimizer_state_dict_compat(optimizer, ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("rng_state") is not None:
            restore_rng_state(ckpt["rng_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", 0))
        saved_select_metric = ckpt.get("select_metric_name", ckpt.get("train_config", {}).get("select_metric", "dual_wt_nll"))
        if saved_select_metric == train_cfg.select_metric_str():
            best_val_nll = float(ckpt.get("best_val_nll", float("inf")))
        else:
            best_val_nll = float("inf")
        metrics_rows = [r for r in load_validated_metrics_jsonl(metrics_path) if int(r.get("epoch", 0)) < start_epoch]

    last_mono_epoch: int | None = None
    last_mono_passed: bool | None = None
    for prev_row in reversed(metrics_rows):
        gate = prev_row.get("eval", {}).get("monotonicity_gate", {})
        if gate.get("checked_this_epoch", True) and isinstance(gate.get("passed"), bool):
            last_mono_epoch = int(prev_row["epoch"])
            last_mono_passed = bool(gate["passed"])
            break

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
    trainable_params = tuple(p for p in unwrap_model(model).parameters() if p.requires_grad)
    train_loader: DataLoader | None = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=train_cfg.num_workers,
        collate_fn=collate_vep_batch,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(train_cfg.num_workers > 0),
        multiprocessing_context=(mp_ctx if train_cfg.num_workers > 0 else None),
    )
    active_profiler: Any = None
    _null_ctx = contextlib.nullcontext()
    _record_fn = torch.profiler.record_function if train_cfg.profile_steps > 0 else None

    try:
        for epoch in range(start_epoch, train_cfg.epochs + 1):
            t_ep0 = time.perf_counter()
            train_ds.set_epoch(epoch)
            train_sampler.set_epoch(epoch)

            profile_done = False
            trace_written = False
            if train_cfg.profile_steps > 0 and epoch == start_epoch:
                p_wait, p_warmup, p_active = _compute_profile_schedule(
                    train_cfg.profile_steps,
                    len(train_sampler),
                )
                activities = [torch.profiler.ProfilerActivity.CPU]
                if device.type == "cuda":
                    activities.append(torch.profiler.ProfilerActivity.CUDA)

                def _on_trace_ready(prof: Any) -> None:
                    nonlocal profile_done, trace_written
                    if trace_written:
                        return
                    trace_written = True
                    _export_profiler_artifacts(prof, out_p, device)
                    profile_done = True

                active_profiler = torch.profiler.profile(
                    activities=activities,
                    schedule=torch.profiler.schedule(wait=p_wait, warmup=p_warmup, active=p_active, repeat=1),
                    on_trace_ready=_on_trace_ready,
                    record_shapes=True,
                    profile_memory=True,
                    with_stack=False,
                )
                active_profiler.__enter__()

            model.train()
            t_train0 = time.perf_counter()
            ep_terms_acc = torch.zeros(len(LOSS_TERM_KEYS), device=device, dtype=torch.float64)
            ep_steps = 0
            ep_tokens = 0
            ep_skipped_nonfinite = 0

            try:
                for batch_cpu in train_loader:
                    prof_active = active_profiler is not None
                    active_h_slots = tuple(
                        h_slot
                        for h_slot in range(int(batch_cpu["homolog_valid"].shape[1]))
                        if bool(batch_cpu["homolog_valid"][:, h_slot].any().item())
                    )
                    with (_record_fn("h2d") if (prof_active and _record_fn is not None) else _null_ctx):
                        batch = {
                            k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                            for k, v in batch_cpu.items()
                        }
                    optimizer.zero_grad(set_to_none=True)

                    with (_record_fn("forward") if (prof_active and _record_fn is not None) else _null_ctx):
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                            outputs = model(batch, return_aux=use_aux)

                    with (_record_fn("loss") if (prof_active and _record_fn is not None) else _null_ctx):
                        breakdown = compute_vep_losses(
                            outputs,
                            batch,
                            train_cfg.loss_weights,
                            active_homolog_slots=active_h_slots,
                        )

                    with (_record_fn("backward") if (prof_active and _record_fn is not None) else _null_ctx):
                        breakdown.total.backward()

                    # Single-sync strict 1-step fail-closed finiteness guard (`INV-VEP-SYNC-1`):
                    # backward() mutates only .grad buffers; on any non-finite loss or grad norm,
                    # zero_grad(set_to_none=True) discards all grads before optimizer/EMA/scheduler!
                    with (_record_fn("grad_clip_sync") if (prof_active and _record_fn is not None) else _null_ctx):
                        grad_norm_t = torch.nn.utils.clip_grad_norm_(
                            trainable_params,
                            max_norm=train_cfg.grad_clip_norm,
                        )
                        step_finite = bool((torch.isfinite(breakdown.total) & torch.isfinite(grad_norm_t)).item())

                    if not step_finite:
                        optimizer.zero_grad(set_to_none=True)
                        consecutive_nonfinite += 1
                        ep_skipped_nonfinite += 1
                        loss_finite = bool(torch.isfinite(breakdown.total).item())
                        grad_norm_val = float(grad_norm_t.detach().item())
                        tag = "nonfinite-grad" if loss_finite else "nonfinite-forward"
                        print(
                            f"[{tag}] ep={epoch} step={global_step} consecutive={consecutive_nonfinite} "
                            f"grad_norm={grad_norm_val} accs={batch_cpu['accessions'][:4]} "
                            f"lens={batch_cpu['lengths'][:4].tolist()} terms={breakdown.as_float_dict()}",
                            flush=True,
                        )
                        if active_profiler is not None:
                            active_profiler.step()
                            if profile_done:
                                active_profiler.__exit__(None, None, None)
                                active_profiler = None
                        if consecutive_nonfinite >= train_cfg.max_nonfinite_steps:
                            raise RuntimeError(f"Aborted after {consecutive_nonfinite} consecutive non-finite steps")
                        continue

                    with (_record_fn("optim_and_ema") if (prof_active and _record_fn is not None) else _null_ctx):
                        consecutive_nonfinite = 0
                        optimizer.step()
                        if ema is not None:
                            ema.update(model)
                        scheduler.step()
                        global_step += 1

                        ep_steps += 1
                        ep_tokens += int(batch_cpu["lengths"].sum().item())
                        ep_terms_acc.add_(breakdown.as_detached_tensor().to(torch.float64))

                    if active_profiler is not None:
                        active_profiler.step()
                        if profile_done:
                            active_profiler.__exit__(None, None, None)
                            active_profiler = None
            finally:
                if active_profiler is not None:
                    active_profiler.__exit__(None, None, None)
                    active_profiler = None

            if device.type == "cuda":
                torch.cuda.synchronize()
            train_elapsed = time.perf_counter() - t_train0

            # Single once-per-epoch host transfer for all 11 loss telemetry terms
            ep_terms_host = ep_terms_acc.cpu().tolist()
            mean_terms = {
                k: float(v) / max(ep_steps, 1)
                for k, v in zip(LOSS_TERM_KEYS, ep_terms_host)
            }
            ep_loss_mean = mean_terms["total"]

            # Authoritative validation using EMA weights & compiled model when enabled
            eval_mode = (
                EvalMode.FULL_3_REGIME
                if (
                    train_cfg.eval_every <= 1
                    or epoch == 1
                    or epoch == train_cfg.epochs
                    or (epoch % train_cfg.eval_every) == 0
                )
                else EvalMode.FAST_DUAL_ONLY
            )
            t_eval0 = time.perf_counter()
            val_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
            with val_ctx:
                if eval_mode is EvalMode.FULL_3_REGIME:
                    last_eval = evaluate_three_regimes(
                        model=model,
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
                    last_mono_epoch = epoch
                    last_mono_passed = bool(last_eval["monotonicity_gate"]["passed"])
                else:
                    last_eval = evaluate_fast_dual_only(
                        model=model,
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
                        last_checked_epoch=last_mono_epoch,
                        last_checked_passed=last_mono_passed,
                    )
            if device.type == "cuda":
                torch.cuda.synchronize()
            eval_elapsed = time.perf_counter() - t_eval0

            val_metric = compute_selection_metric(last_eval, train_cfg.select_metric)

            is_best = math.isfinite(val_metric) and val_metric < best_val_nll
            if is_best:
                best_val_nll = val_metric

            ep_elapsed = time.perf_counter() - t_ep0
            row = {
                "epoch": epoch,
                "global_step": global_step,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_steps": ep_steps,
                "train_tokens": ep_tokens,
                "skipped_nonfinite": ep_skipped_nonfinite,
                "train_loss": ep_loss_mean,
                "train_terms": mean_terms,
                "select_metric_name": train_cfg.select_metric_str(),
                "val_metric_value": val_metric,
                "val_metric_nll": val_metric,
                "best_val_nll": best_val_nll,
                "is_best": is_best,
                "eval_mode": eval_mode.value,
                "eval": last_eval,
                "train_secs": round(train_elapsed, 3),
                "eval_secs": round(eval_elapsed, 3),
                "elapsed_secs": round(ep_elapsed, 3),
                "train_tokens_per_sec": round(ep_tokens / max(train_elapsed, 1.0e-6), 1),
                "tokens_per_sec": round(ep_tokens / max(ep_elapsed, 1.0e-6), 1),
            }
            metrics_rows.append(row)

            # Save canonical unwrapped checkpoints atomically
            raw_sd_cpu = {k: v.detach().cpu() for k, v in canonical_state_dict(model).items()}
            ema_full_sd = ema.full_model_state_dict(model) if ema is not None else None
            last_payload: dict[str, Any] = {
                "epoch": epoch,
                "global_step": global_step,
                "select_metric_name": train_cfg.select_metric_str(),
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
                    "select_metric_name": train_cfg.select_metric_str(),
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

            if eval_mode is EvalMode.FULL_3_REGIME:
                mono_str = str(last_eval["monotonicity_gate"]["passed"])
                mode_tag = "full"
            else:
                mono_str = (
                    f"skip(last={last_mono_passed}@ep{last_mono_epoch})"
                    if last_mono_epoch is not None
                    else "skip"
                )
                mode_tag = "fast"

            metric_name_str = train_cfg.select_metric_str()
            metric_label = "val_3d_msa_nll" if metric_name_str == "dual_wt_nll" else f"val_{metric_name_str}"
            print(
                f"[epoch {epoch}/{train_cfg.epochs}] step={global_step} train_loss={row['train_loss']:.4f} "
                f"{metric_label}={val_metric:.4f} best={best_val_nll:.4f} "
                f"eval_mode={mode_tag} mono={mono_str} "
                f"tok/s={row['tokens_per_sec']:.0f} (train={train_elapsed:.1f}s eval={eval_elapsed:.1f}s total={ep_elapsed:.1f}s)",
                flush=True,
            )
            if stop_requested:
                print("[train] SIGTERM received; exiting cleanly after atomic epoch checkpoint.", flush=True)
                break
    finally:
        if active_profiler is not None:
            try:
                active_profiler.__exit__(None, None, None)
            except Exception:
                pass
            active_profiler = None
        shutdown_dataloader_workers(train_loader)
        train_ds.close()
        hf_syncer.flush_and_close(timeout_secs=30.0)
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, prev_sigterm)

    return {
        "out_dir": str(out_p),
        "param_counts": param_counts,
        "epochs_completed": len(metrics_rows),
        "global_step": global_step,
        "select_metric_name": train_cfg.select_metric_str(),
        "best_val_nll": best_val_nll,
        "last_eval": last_eval,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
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
    parser.add_argument("--eval-max-tokens", type=int, default=16_384, help="Strict padded B * L_max val token budget")
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=1, help="Run full 5-pass 3-regime eval every N epochs (1 = every epoch; off-epochs run fast bimodal 3D+MSA)")
    parser.add_argument("--profile-steps", type=int, default=0, help="Opt-in single-window PyTorch profiler active steps in first epoch (0 = disabled, 0%% overhead)")
    parser.add_argument(
        "--select-metric",
        default=SelectMetric.DUAL_WT_NLL.value,
        choices=SELECT_METRIC_CHOICES,
        help="Best-checkpoint selection metric on bimodal 3D+MSA validation (default: dual_wt_nll)",
    )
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
    # MSA & 3D anti-shortcut augmentation knobs
    parser.add_argument("--msa-col-mask-prob", type=float, default=0.15, help="Per-column MSA masking probability during training (default: 0.15)")
    parser.add_argument(
        "--msa-span-mask-frac",
        type=float,
        default=0.0,
        help="Fraction of --msa-col-mask-prob allocated to contiguous spans of length 3..=9 (default: 0.0)",
    )
    parser.add_argument(
        "--shallow-shell-drop-prob",
        type=float,
        default=0.0,
        help="Training-only probability of dropping shallowest shell 0 (id > 70%% + anchor row 0) while preserving deeper shells & APC-MI (default: 0.0)",
    )
    parser.add_argument(
        "--edge-3d-drop-prob",
        type=float,
        default=0.0,
        help="Training-only symmetric canonical undirected-pair 3D spatial edge dropout probability (default: 0.0)",
    )
    parser.add_argument(
        "--token-3di-drop-prob",
        type=float,
        default=0.0,
        help="Training-only per-residue dssp_3di masking probability on 3D-active samples (default: 0.0)",
    )
    parser.add_argument(
        "--msa-depth-thin-prob",
        type=float,
        default=0.0,
        help="Training-only synthetic PoET depth-thinning probability when MSA tier N_eff > 4.0 (default: 0.0)",
    )
    # Individually toggleable loss weights & supervision policy
    parser.add_argument(
        "--msa-supervision-policy",
        default=MsaSupervisionPolicy.ALL_VALID_TOKENS.value,
        choices=tuple(p.value for p in MsaSupervisionPolicy),
        help="Supervision mask policy for deep-MSA KL and indel BCE (default: all_valid)",
    )
    parser.add_argument("--w-potts-wt", type=float, default=1.0)
    parser.add_argument(
        "--w-potts-wt-with-msa",
        type=float,
        default=None,
        help="Optional WT NLL loss multiplier for MSA-active samples (DUAL_3D_MSA/MSA_ONLY); defaults to --w-potts-wt when omitted",
    )
    parser.add_argument(
        "--wt-label-smoothing",
        type=float,
        default=0.0,
        help="Label smoothing applied strictly to STRUCT_3D_ONLY WT cross-entropy (default: 0.0)",
    )
    parser.add_argument("--w-potts-homolog", type=float, default=0.5)
    parser.add_argument("--w-deep-kl", type=float, default=0.5)
    parser.add_argument("--w-indel", type=float, default=0.25)
    parser.add_argument("--w-h-l2", type=float, default=0.0, help="Site field h_i L2 penalty weight (default: 0.0)")
    parser.add_argument("--w-j-l2", type=float, default=1.0e-2, help="Pairwise coupling J_ij L2 penalty weight (default: 1e-2)")
    parser.add_argument(
        "--tjet-loss-alpha",
        type=float,
        default=0.0,
        help="Target-only deep_t_jet conservation weighting alpha on potts_homolog_nll & deep_msa_kl (default: 0.0)",
    )
    parser.add_argument("--w-aux-interface", type=float, default=0.10)
    parser.add_argument("--w-aux-func-sites", type=float, default=0.15)
    parser.add_argument("--w-aux-dynamics", type=float, default=0.10)
    parser.add_argument("--w-aux-pvtopo", type=float, default=0.10)
    parser.add_argument("--w-aux-phylo-rate", type=float, default=0.05)
    parser.add_argument("--disable-all-aux", action="store_true", help="Zero all 5 privileged aux head weights (ablation)")
    return parser


def _cli() -> None:
    parser = _build_arg_parser()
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
        w_potts_wt_with_msa=args.w_potts_wt_with_msa,
        wt_label_smoothing=args.wt_label_smoothing,
        w_potts_homolog=args.w_potts_homolog,
        w_deep_kl=args.w_deep_kl,
        w_indel=args.w_indel,
        w_h_l2=args.w_h_l2,
        w_j_l2=args.w_j_l2,
        tjet_loss_alpha=args.tjet_loss_alpha,
        msa_supervision_policy=MsaSupervisionPolicy(args.msa_supervision_policy),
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
        eval_every=args.eval_every,
        profile_steps=args.profile_steps,
        select_metric=args.select_metric,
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
        dropout_cfg=ModalityDropoutConfig(
            msa_col_mask_prob=args.msa_col_mask_prob,
            msa_span_mask_frac=args.msa_span_mask_frac,
            shallow_shell_drop_prob=args.shallow_shell_drop_prob,
            edge_3d_drop_prob=args.edge_3d_drop_prob,
            token_3di_drop_prob=args.token_3di_drop_prob,
            msa_depth_thin_prob=args.msa_depth_thin_prob,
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
