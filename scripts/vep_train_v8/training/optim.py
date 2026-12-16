# SPDX-License-Identifier: AGPL-3.0-or-later
"""Muon + AdamW optimizer, WSD/cosine schedules, fp32 `ModelEma`, RNG state, and crash-atomic I/O."""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from torch import Tensor, nn

from ..constants import OptimizerKind, SchedulerKind

_NODE_NO_DECAY_SUBSTRS: Final[tuple[str, ...]] = ("ln", "norm", "ctmc")


def unwrap_model(model: nn.Module) -> nn.Module:
    """Unwraps `torch.compile` (`_orig_mod`) or `DataParallel` wrappers cleanly."""
    cur = model
    while True:
        inner = getattr(cur, "_orig_mod", None)
        if isinstance(inner, nn.Module):
            cur = inner
            continue
        mod = getattr(cur, "module", None)
        if isinstance(mod, nn.Module):
            cur = mod
            continue
        return cur


def canonical_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Returns a stripped `state_dict` without `_orig_mod.` or `module.` prefixes."""
    return {k: v for k, v in unwrap_model(model).state_dict().items()}


def clean_state_dict(state_dict: dict[str, Any]) -> dict[str, Tensor]:
    """Strips `_orig_mod.` / `module.` prefixes from a loaded checkpoint state dict."""
    out: dict[str, Tensor] = {}
    for k, v in state_dict.items():
        clean_k = k
        while clean_k.startswith(("_orig_mod.", "module.")):
            clean_k = clean_k.split(".", 1)[1]
        if isinstance(v, Tensor):
            out[clean_k] = v
    return out


def seed_everything(seed: int) -> None:
    """Deterministic Python, NumPy, and PyTorch seeding."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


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
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def fsync_parent_dir(path: Path) -> None:
    """Best-effort POSIX parent-directory fsync after `os.replace`."""
    try:
        fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Crash-atomic write via `.tmp_<name>.<pid>` + `fsync` + `os.replace` + dir fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{path.name}.{os.getpid()}"
    try:
        with tmp.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        fsync_parent_dir(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Crash-atomic PyTorch checkpoint write with fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{path.name}.{os.getpid()}"
    try:
        with tmp.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        fsync_parent_dir(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_metrics_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    body = "".join(json.dumps(r, sort_keys=False) + "\n" for r in rows).encode("utf-8")
    atomic_write_bytes(path, body)


def load_validated_metrics_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def sweep_orphan_temps(out_dir: Path) -> int:
    removed = 0
    if not out_dir.is_dir():
        return 0
    for child in out_dir.iterdir():
        if child.is_file() and child.name.startswith(".tmp_"):
            try:
                child.unlink()
                removed += 1
            except OSError:
                pass
    return removed


class ModelEma:
    """Exact fp32 Exponential Moving Average shadow parameter tracker (`INV-VEP-EMA-1`)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        raw = unwrap_model(model)
        self.shadow: dict[str, Tensor] = {
            name: param.detach().to(dtype=torch.float32).clone()
            for name, param in raw.named_parameters()
            if param.requires_grad
        }

    def effective_decay(self) -> float:
        return min(self.decay, float(1 + self.num_updates) / float(10 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = self.effective_decay()
        raw = unwrap_model(model)
        for name, param in raw.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(param.detach().to(dtype=torch.float32), 1.0 - d)

    @contextlib.contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        raw = unwrap_model(model)
        saved: dict[str, Tensor] = {}
        with torch.no_grad():
            for name, param in raw.named_parameters():
                if name in self.shadow:
                    saved[name] = param.detach().clone()
                    param.copy_(self.shadow[name].to(dtype=param.dtype, device=param.device))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in raw.named_parameters():
                    if name in saved:
                        param.copy_(saved[name])

    def full_model_state_dict(self, model: nn.Module) -> dict[str, Tensor]:
        sd = {k: v.detach().cpu().clone() for k, v in canonical_state_dict(model).items()}
        for name, sp in self.shadow.items():
            if name in sd:
                sd[name] = sp.detach().cpu().to(dtype=sd[name].dtype).clone()
        return sd

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any], *, device: torch.device) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.num_updates = int(state.get("num_updates", 0))
        loaded = state.get("shadow", {})
        if isinstance(loaded, dict):
            for name, sp in self.shadow.items():
                if name in loaded and isinstance(loaded[name], Tensor):
                    sp.copy_(loaded[name].to(dtype=torch.float32, device=device))


@dataclass(frozen=True, slots=True)
class MuonParamPartition:
    """Exact 3-way Muon / AdamW-decay / AdamW-nodecay parameter partition."""

    muon_names: tuple[str, ...]
    adamw_decay_names: tuple[str, ...]
    adamw_nodecay_names: tuple[str, ...]
    muon_params: tuple[nn.Parameter, ...]
    adamw_decay_params: tuple[nn.Parameter, ...]
    adamw_nodecay_params: tuple[nn.Parameter, ...]


def partition_params_for_muon(model: nn.Module) -> MuonParamPartition:
    """Partitions trainable parameters: 2D `layers.*` (`min(m,n)>=16`) -> Muon; 1D/0D/norms/ctmc -> nodecay."""
    raw = unwrap_model(model)
    m_n: list[str] = []
    d_n: list[str] = []
    nd_n: list[str] = []
    m_p: list[nn.Parameter] = []
    d_p: list[nn.Parameter] = []
    nd_p: list[nn.Parameter] = []
    for name, param in raw.named_parameters():
        if not param.requires_grad:
            continue
        low = name.lower()
        is_nd = any(sub in low for sub in _NODE_NO_DECAY_SUBSTRS)
        if param.ndim == 2 and name.startswith("layers.") and (not is_nd) and min(int(param.shape[0]), int(param.shape[1])) >= 16:
            m_n.append(name)
            m_p.append(param)
        elif param.ndim >= 2 and (not is_nd):
            d_n.append(name)
            d_p.append(param)
        else:
            nd_n.append(name)
            nd_p.append(param)
    return MuonParamPartition(tuple(m_n), tuple(d_n), tuple(nd_n), tuple(m_p), tuple(d_p), tuple(nd_p))


def zeropower_via_newtonschulz5_batched(g: Tensor, *, steps: int = 5, eps: float = 1.0e-7) -> Tensor:
    """Batched 5-step Newton-Schulz polar orthogonalization (`a=3.4445, b=-4.7750, c=2.0315`)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if g.is_cuda else torch.float32
    x = g.to(dtype=work_dtype)
    transposed = int(x.shape[-2]) > int(x.shape[-1])
    if transposed:
        x = x.transpose(-2, -1)
    norms = x.to(torch.float32).norm(dim=(-2, -1), keepdim=True).to(dtype=work_dtype)
    x = x / (norms + eps)
    for _ in range(int(steps)):
        a_mat = torch.matmul(x, x.transpose(-2, -1))
        b_mat = b * a_mat + c * torch.matmul(a_mat, a_mat)
        x = a * x + torch.matmul(b_mat, x)
    if transposed:
        x = x.transpose(-2, -1)
    out: Tensor = x.to(dtype=g.dtype)
    return out


class MuonWithAdamW(torch.optim.Optimizer):
    """Exact hybrid Muon (`layers.*` 2D hidden weights) + decoupled AdamW (heads/norms/physics scalars)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        muon_lr: float = 0.02,
        adamw_lr: float = 1.0e-3,
        weight_decay: float = 1.0e-2,
        muon_momentum: float = 0.95,
        muon_ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1.0e-8,
    ) -> None:
        part = partition_params_for_muon(model)
        groups: list[dict[str, Any]] = []
        if part.muon_params:
            groups.append({
                "params": list(part.muon_params),
                "lr": float(muon_lr),
                "weight_decay": float(weight_decay),
                "momentum": float(muon_momentum),
                "ns_steps": int(muon_ns_steps),
                "use_muon": True,
                "param_role": "muon",
            })
        if part.adamw_decay_params:
            groups.append({
                "params": list(part.adamw_decay_params),
                "lr": float(adamw_lr),
                "weight_decay": float(weight_decay),
                "betas": betas,
                "eps": float(eps),
                "use_muon": False,
                "param_role": "adamw_decay",
            })
        if part.adamw_nodecay_params:
            groups.append({
                "params": list(part.adamw_nodecay_params),
                "lr": float(adamw_lr),
                "weight_decay": 0.0,
                "betas": betas,
                "eps": float(eps),
                "use_muon": False,
                "param_role": "adamw_nodecay",
            })
        super().__init__(groups, defaults={})

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            if group["use_muon"]:
                beta = float(group["momentum"])
                ns_steps = int(group["ns_steps"])
                by_shape: dict[tuple[int, int], list[tuple[Tensor, Tensor]]] = {}
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                    buf: Tensor = st["momentum_buffer"]
                    g_f = grad.to(torch.float32)
                    buf.mul_(beta).add_(g_f)
                    nesterov = g_f.add(buf, alpha=beta)
                    by_shape.setdefault((int(p.shape[0]), int(p.shape[1])), []).append((p, nesterov))
                for (m_dim, n_dim), items in by_shape.items():
                    stacked = torch.stack([u for _, u in items], dim=0)
                    orth = zeropower_via_newtonschulz5_batched(stacked, steps=ns_steps)
                    rms_scale = math.sqrt(max(1.0, float(m_dim) / float(n_dim)))
                    for idx, (p, _) in enumerate(items):
                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(orth[idx].to(dtype=p.dtype), alpha=-lr * rms_scale)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] = int(st["step"]) + 1
                    step_i = int(st["step"])
                    exp_avg: Tensor = st["exp_avg"]
                    exp_avg_sq: Tensor = st["exp_avg_sq"]
                    g_f = grad.to(torch.float32)
                    exp_avg.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                    bc1 = 1.0 - (beta1 ** step_i)
                    bc2 = 1.0 - (beta2 ** step_i)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_((exp_avg / bc1 / denom).to(dtype=p.dtype), alpha=-lr)
        return loss


def build_optimizer(
    model: nn.Module,
    *,
    optimizer_kind: OptimizerKind,
    lr: float,
    weight_decay: float,
    muon_lr: float = 0.02,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
) -> torch.optim.Optimizer:
    if optimizer_kind is OptimizerKind.MUON:
        return MuonWithAdamW(
            model,
            muon_lr=muon_lr,
            adamw_lr=lr,
            weight_decay=weight_decay,
            muon_momentum=muon_momentum,
            muon_ns_steps=muon_ns_steps,
        )
    part = partition_params_for_muon(model)
    decay_params = list(part.muon_params) + list(part.adamw_decay_params)
    nodecay_params = list(part.adamw_nodecay_params)
    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay), "param_role": "adamw_decay"})
    if nodecay_params:
        groups.append({"params": nodecay_params, "weight_decay": 0.0, "param_role": "adamw_nodecay"})
    return torch.optim.AdamW(groups, lr=float(lr), betas=(0.9, 0.999), eps=1.0e-8)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    scheduler_kind: SchedulerKind,
    total_steps: int,
    warmup_steps: int,
    lr: float,
    lr_min: float,
    wsd_warmup_frac: float = 0.02,
    wsd_decay_frac: float = 0.20,
    wsd_decay_type: str = "cosine",
) -> torch.optim.lr_scheduler.LambdaLR:
    """Exact WSD (`cosine` / `1-sqrt`) or cosine LR schedule with `min_ratio = lr_min / lr`."""
    tot = max(int(total_steps), 1)
    min_ratio = max(0.0, min(1.0, float(lr_min) / max(float(lr), 1.0e-12)))

    if scheduler_kind is SchedulerKind.WSD:
        w_steps = max(1, round(float(wsd_warmup_frac) * tot))
        d_steps = max(1, round(float(wsd_decay_frac) * tot))
        if w_steps + d_steps > tot:
            w_steps = max(1, tot // 10)
            d_steps = max(1, tot - w_steps)
        s_end = tot - d_steps

        def _wsd_mult(step: int) -> float:
            if step < w_steps:
                return float(step + 1) / float(max(w_steps, 1))
            if step < s_end:
                return 1.0
            prog = min(1.0, max(0.0, float(step - s_end) / float(max(d_steps, 1))))
            decay_v = 1.0 - math.sqrt(prog) if wsd_decay_type == "1-sqrt" else 0.5 * (1.0 + math.cos(math.pi * prog))
            return min_ratio + (1.0 - min_ratio) * decay_v

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_wsd_mult)

    w_cos = max(int(warmup_steps), 0)

    def _cos_mult(step: int) -> float:
        if w_cos > 0 and step < w_cos:
            return float(step + 1) / float(w_cos)
        denom = max(tot - w_cos, 1)
        prog = min(1.0, max(0.0, float(step - w_cos) / float(denom)))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_cos_mult)
