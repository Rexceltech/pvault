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
        weight = 1.0 - self.effective_decay()
        raw = unwrap_model(model)
        by_device: dict[torch.device, tuple[list[Tensor], list[Tensor]]] = {}
        for name, param in raw.named_parameters():
            shadow = self.shadow.get(name)
            if shadow is None:
                continue
            p_f = (
                param
                if (param.dtype == torch.float32 and param.device == shadow.device)
                else param.to(device=shadow.device, dtype=torch.float32)
            )
            bucket = by_device.get(shadow.device)
            if bucket is None:
                by_device[shadow.device] = ([shadow], [p_f])
            else:
                bucket[0].append(shadow)
                bucket[1].append(p_f)
        for shadows, params_f in by_device.values():
            torch._foreach_lerp_(shadows, params_f, weight)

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
    """Batched 5-step Newton-Schulz polar orthogonalization (`a=3.4445, b=-4.7750, c=2.0315`) via 3D `torch.bmm`."""
    if g.ndim < 2:
        raise ValueError(f"zeropower_via_newtonschulz5_batched requires >= 2D tensor, got shape {tuple(g.shape)}")
    n_steps = int(steps)
    if n_steps < 0:
        raise ValueError(f"Newton-Schulz steps must be >= 0, got {n_steps}")
    if g.numel() == 0:
        return g.clone()
    orig_shape = g.shape
    work_dtype = torch.bfloat16 if g.is_cuda else torch.float32
    x_in = g if g.dtype == work_dtype else g.to(dtype=work_dtype)
    x = x_in.unsqueeze(0) if g.ndim == 2 else (x_in if g.ndim == 3 else x_in.reshape(-1, orig_shape[-2], orig_shape[-1]))
    transposed = int(x.shape[1]) > int(x.shape[2])
    if transposed:
        x = x.transpose(1, 2)
    norms_f32 = (x if x.dtype == torch.float32 else x.to(torch.float32)).norm(dim=(-2, -1), keepdim=True)
    norms = norms_f32 if norms_f32.dtype == work_dtype else norms_f32.to(dtype=work_dtype)
    x = x / (norms + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(n_steps):
        a_mat = torch.bmm(x, x.transpose(1, 2))
        b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
        x = a * x + torch.bmm(b_mat, x)
    if transposed:
        x = x.transpose(1, 2)
    if g.ndim == 2:
        x = x.squeeze(0)
    elif g.ndim > 3:
        x = x.reshape(orig_shape)
    out: Tensor = x if x.dtype == g.dtype else x.to(dtype=g.dtype)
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

    def _step_muon_group(self, group: dict[str, Any], *, lr: float, wd: float) -> None:
        beta = float(group["momentum"])
        ns_steps = int(group["ns_steps"])
        by_dev: dict[torch.device, tuple[list[Tensor], list[Tensor], list[Tensor]]] = {}
        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            if p.ndim != 2:
                raise ValueError(f"Muon parameter must be 2D, got shape {tuple(p.shape)}")
            g_f = grad if grad.dtype == torch.float32 else grad.to(torch.float32)
            st = self.state[p]
            buf: Tensor | None = st.get("momentum_buffer")
            if buf is None:
                buf = torch.zeros_like(p, dtype=torch.float32)
                st["momentum_buffer"] = buf
            elif buf.dtype != torch.float32 or buf.device != p.device:
                buf = buf.to(device=p.device, dtype=torch.float32)
                st["momentum_buffer"] = buf
            dev_b = by_dev.get(p.device)
            if dev_b is None:
                by_dev[p.device] = ([p], [g_f], [buf])
            else:
                dev_b[0].append(p)
                dev_b[1].append(g_f)
                dev_b[2].append(buf)

        for dev, (ps_dev, gs_dev, bufs_dev) in by_dev.items():
            torch._foreach_mul_(bufs_dev, beta)
            torch._foreach_add_(bufs_dev, gs_dev)
            nesterovs_dev = torch._foreach_add(gs_dev, bufs_dev, alpha=beta)
            if wd > 0.0:
                wd_by_dtype: dict[torch.dtype, list[Tensor]] = {}
                for p in ps_dev:
                    wd_by_dtype.setdefault(p.dtype, []).append(p)
                wd_scale = 1.0 - lr * wd
                for ps_dt in wd_by_dtype.values():
                    torch._foreach_mul_(ps_dt, wd_scale)
            by_shape: dict[tuple[int, int, torch.dtype, torch.device], tuple[list[Tensor], list[Tensor]]] = {}
            for p, nest in zip(ps_dev, nesterovs_dev, strict=True):
                key = (int(p.shape[0]), int(p.shape[1]), p.dtype, dev)
                sb = by_shape.get(key)
                if sb is None:
                    by_shape[key] = ([p], [nest])
                else:
                    sb[0].append(p)
                    sb[1].append(nest)
            for (m_dim, n_dim, p_dtype, _d), (ps_b, nests_b) in by_shape.items():
                stacked = torch.stack(nests_b, dim=0)
                orth = zeropower_via_newtonschulz5_batched(stacked, steps=ns_steps)
                if orth.dtype != p_dtype:
                    orth = orth.to(dtype=p_dtype)
                rms_scale = math.sqrt(max(1.0, float(m_dim) / float(n_dim)))
                torch._foreach_add_(ps_b, orth.unbind(0), alpha=-lr * rms_scale)

    def _step_adamw_group(self, group: dict[str, Any], *, lr: float, wd: float) -> None:
        beta1_raw, beta2_raw = group["betas"]
        beta1 = float(beta1_raw)
        beta2 = float(beta2_raw)
        eps = float(group["eps"])
        buckets: dict[
            tuple[torch.device, torch.dtype, int],
            tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]],
        ] = {}
        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            g_f = grad if grad.dtype == torch.float32 else grad.to(torch.float32)
            st = self.state[p]
            if "step" not in st:
                st["step"] = 0
                st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
            step_i = int(st["step"]) + 1
            st["step"] = step_i
            exp_avg: Tensor = st["exp_avg"]
            exp_avg_sq: Tensor = st["exp_avg_sq"]
            if exp_avg.dtype != torch.float32 or exp_avg.device != p.device:
                exp_avg = exp_avg.to(device=p.device, dtype=torch.float32)
                st["exp_avg"] = exp_avg
            if exp_avg_sq.dtype != torch.float32 or exp_avg_sq.device != p.device:
                exp_avg_sq = exp_avg_sq.to(device=p.device, dtype=torch.float32)
                st["exp_avg_sq"] = exp_avg_sq
            key = (p.device, p.dtype, step_i)
            bkt = buckets.get(key)
            if bkt is None:
                buckets[key] = ([p], [g_f], [exp_avg], [exp_avg_sq])
            else:
                bkt[0].append(p)
                bkt[1].append(g_f)
                bkt[2].append(exp_avg)
                bkt[3].append(exp_avg_sq)

        for (_dev, p_dtype, step_i), (ps, gs, exp_avgs, exp_avg_sqs) in buckets.items():
            torch._foreach_mul_(exp_avgs, beta1)
            torch._foreach_add_(exp_avgs, gs, alpha=1.0 - beta1)
            torch._foreach_mul_(exp_avg_sqs, beta2)
            torch._foreach_addcmul_(exp_avg_sqs, gs, gs, value=1.0 - beta2)
            bc1 = 1.0 - (beta1 ** step_i)
            bc2 = 1.0 - (beta2 ** step_i)
            if wd > 0.0:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            denoms = torch._foreach_sqrt(exp_avg_sqs)
            torch._foreach_div_(denoms, math.sqrt(bc2))
            torch._foreach_add_(denoms, eps)
            if p_dtype == torch.float32:
                torch._foreach_addcdiv_(ps, exp_avgs, denoms, value=-lr / bc1)
            else:
                updates = torch._foreach_div(exp_avgs, denoms)
                torch._foreach_div_(updates, bc1)
                torch._foreach_add_(ps, [u.to(dtype=p_dtype) for u in updates], alpha=-lr)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            if group["use_muon"]:
                self._step_muon_group(group, lr=lr, wd=wd)
            else:
                self._step_adamw_group(group, lr=lr, wd=wd)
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
