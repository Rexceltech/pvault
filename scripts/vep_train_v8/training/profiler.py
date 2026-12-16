# SPDX-License-Identifier: AGPL-3.0-or-later
"""Single-window Epoch-1 `torch.profiler` harness with crash-atomic trace, summary, and flame-graph export."""

from __future__ import annotations

import gzip
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

from .optim import atomic_write_bytes, fsync_parent_dir


def compute_profile_schedule(profile_steps: int, steps_in_epoch: int) -> tuple[int, int, int]:
    """Returns `(wait, warmup, active)` for single-window Epoch-1 profiling (`wait=12` clears `torch.compile`)."""
    n_act = max(min(int(profile_steps), 6), 1)
    total = max(int(steps_in_epoch), 1)
    if total >= 14 + n_act:
        return (12, 2, n_act)
    if total >= 4 + n_act:
        return (2, 2, n_act)
    if total >= 2 + n_act:
        rem = total - n_act
        warmup = min(2, max(1, rem // 2))
        return (rem - warmup, warmup, n_act)
    if total >= 2:
        return (0, 1, max(1, min(n_act, total - 1)))
    return (0, 0, 1)


def atomic_export_profiler_stacks(prof: Any, target_path: Path, metric: str) -> bool:
    """Atomically writes Brendan Gregg collapsed flame-graph stacks via `prof.export_stacks`."""
    tmp_path = target_path.parent / f".tmp_{target_path.name}.{os.getpid()}"
    try:
        prof.export_stacks(str(tmp_path), metric)
        if not tmp_path.is_file():
            tmp_path.write_text("", encoding="utf-8")
        with tmp_path.open("rb+") as fh:
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
        fsync_parent_dir(target_path)
        return True
    except Exception as err:
        tmp_path.unlink(missing_ok=True)
        print(f"[vep_train_v8.profiler] WARNING: export_stacks({metric!r}) skipped: {type(err).__name__}: {err}", file=sys.stderr, flush=True)
        return False


def export_profiler_artifacts(prof: Any, out_dir: Path, device: torch.device) -> None:
    """Atomically writes `profile_trace.json.gz`, `profile_summary.txt`, and `profile_flame_{cpu,cuda}.stacks`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    tmp_json = out_dir / f".tmp_profile_trace.json.{pid}"
    tmp_gz = out_dir / f".tmp_profile_trace.json.gz.{pid}"
    trace_gz = out_dir / "profile_trace.json.gz"
    try:
        prof.export_chrome_trace(str(tmp_json))
        with tmp_json.open("rb") as src_fh, tmp_gz.open("wb") as raw_gz_fh:
            with gzip.GzipFile(filename="profile_trace.json", mode="wb", fileobj=raw_gz_fh, compresslevel=6) as gz_fh:
                shutil.copyfileobj(src_fh, gz_fh, length=1 << 20)
            raw_gz_fh.flush()
            os.fsync(raw_gz_fh.fileno())
        os.replace(tmp_gz, trace_gz)
        fsync_parent_dir(trace_gz)
    except BaseException:
        tmp_gz.unlink(missing_ok=True)
        raise
    finally:
        tmp_json.unlink(missing_ok=True)

    avgs = prof.key_averages()
    sections: list[str] = []
    if device.type == "cuda":
        sections.append("=== Top-25 Operators by self_cuda_time_total ===")
        sections.append(str(avgs.table(sort_by="self_cuda_time_total", row_limit=25)))
    sections.append("=== Top-25 Operators by self_cpu_time_total ===")
    sections.append(str(avgs.table(sort_by="self_cpu_time_total", row_limit=25)))
    sections.append("=== Top-25 Operators by cpu_time_total ===")
    sections.append(str(avgs.table(sort_by="cpu_time_total", row_limit=25)))
    atomic_write_bytes(out_dir / "profile_summary.txt", ("\n\n".join(sections) + "\n").encode("utf-8"))

    atomic_export_profiler_stacks(prof, out_dir / "profile_flame_cpu.stacks", "self_cpu_time_total")
    if device.type == "cuda":
        atomic_export_profiler_stacks(prof, out_dir / "profile_flame_cuda.stacks", "self_cuda_time_total")


class EpochOneProfiler:
    """Manages a single-window Epoch-1 `torch.profiler.profile` with 0% steady-state overhead once closed."""

    def __init__(self, *, out_dir: Path, device: torch.device, profile_steps: int, steps_in_epoch: int) -> None:
        self._out_dir = out_dir
        self._device = device
        self._trace_written = False
        self._done = False
        self._prof: Any = None
        if profile_steps <= 0:
            return
        p_wait, p_warmup, p_active = compute_profile_schedule(profile_steps, steps_in_epoch)
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)

        def _on_ready(prof: Any) -> None:
            if self._trace_written:
                return
            self._trace_written = True
            export_profiler_artifacts(prof, self._out_dir, self._device)
            self._done = True

        kwargs: dict[str, Any] = {
            "activities": activities,
            "schedule": torch.profiler.schedule(wait=p_wait, warmup=p_warmup, active=p_active, repeat=1),
            "on_trace_ready": _on_ready,
            "record_shapes": True,
            "profile_memory": False,
            "with_stack": True,
        }
        exp_cfg_cls = getattr(getattr(torch._C, "_profiler", None), "_ExperimentalConfig", None)
        if exp_cfg_cls is not None:
            kwargs["experimental_config"] = exp_cfg_cls(verbose=True)
        self._prof = torch.profiler.profile(**kwargs)
        self._prof.__enter__()

    @property
    def active(self) -> bool:
        return self._prof is not None

    def step(self) -> None:
        if self._prof is None:
            return
        self._prof.step()
        if self._done:
            self._prof.__exit__(None, None, None)
            self._prof = None

    def finish(self, *, loop_ok: bool) -> None:
        if self._prof is None:
            return
        prof_ref = self._prof
        self._prof = None
        try:
            prof_ref.__exit__(None, None, None)
            if loop_ok and not self._trace_written:
                self._trace_written = True
                export_profiler_artifacts(prof_ref, self._out_dir, self._device)
        except Exception as err:
            if loop_ok:
                raise
            print(f"[vep_train_v8.profiler] Skipping teardown after error: {err}", flush=True)
