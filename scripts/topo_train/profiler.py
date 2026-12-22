# SPDX-License-Identifier: AGPL-3.0-or-later
"""Single-window Epoch-1 `torch.profiler` harness for `topo_train` with atomic trace & flame-graph export."""

from __future__ import annotations

import gzip
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch


def _fsync_parent_dir(target_path: Path) -> None:
    try:
        dir_fd = os.open(str(target_path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".tmp_{target_path.name}.{os.getpid()}"
    try:
        with tmp_path.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
        _fsync_parent_dir(target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def compute_profile_schedule(profile_steps: int, steps_in_epoch: int) -> tuple[int, int, int]:
    """Returns `(wait, warmup, active)` for single-window Epoch-1 profiling."""
    n_act = max(min(int(profile_steps), 10), 1)
    total = max(int(steps_in_epoch), 1)
    if total >= 6 + n_act:
        return (4, 2, n_act)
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
        _fsync_parent_dir(target_path)
        return True
    except Exception as err:
        tmp_path.unlink(missing_ok=True)
        print(
            f"[topo_train.profiler] WARNING: export_stacks({metric!r}) skipped: "
            f"{type(err).__name__}: {err}",
            file=sys.stderr,
            flush=True,
        )
        return False


def export_profiler_artifacts(prof: Any, out_dir: Path, *, with_stack: bool = False) -> None:
    """Atomically writes `profile_trace.json.gz`, `profile_summary.txt`, and optional `profile_flame_cpu.stacks`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    tmp_json = out_dir / f".tmp_profile_trace.json.{pid}"
    tmp_gz = out_dir / f".tmp_profile_trace.json.gz.{pid}"
    trace_gz = out_dir / "profile_trace.json.gz"
    try:
        prof.export_chrome_trace(str(tmp_json))
        with tmp_json.open("rb") as src_fh, tmp_gz.open("wb") as raw_gz_fh:
            with gzip.GzipFile(
                filename="profile_trace.json", mode="wb", fileobj=raw_gz_fh, compresslevel=6
            ) as gz_fh:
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
    sections = [
        "=== Top-30 Operators by self_cpu_time_total ===",
        str(avgs.table(sort_by="self_cpu_time_total", row_limit=30)),
        "=== Top-30 Operators by cpu_time_total ===",
        str(avgs.table(sort_by="cpu_time_total", row_limit=30)),
    ]
    _atomic_write_bytes(
        out_dir / "profile_summary.txt",
        ("\n\n".join(sections) + "\n").encode("utf-8"),
    )
    if with_stack:
        atomic_export_profiler_stacks(prof, out_dir / "profile_flame_cpu.stacks", "self_cpu_time_total")


class EpochOneProfiler:
    """Manages a single-window Epoch-1 `torch.profiler.profile` with 0% steady-state overhead once closed."""

    def __init__(
        self,
        *,
        out_dir: Path,
        profile_steps: int,
        steps_in_epoch: int,
        with_stack: bool = False,
    ) -> None:
        self._out_dir = out_dir
        self._with_stack = with_stack
        self._trace_written = False
        self._done = False
        self._prof: Any = None
        if profile_steps <= 0:
            return
        p_wait, p_warmup, p_active = compute_profile_schedule(profile_steps, steps_in_epoch)

        def _on_ready(prof: Any) -> None:
            if self._trace_written:
                return
            self._trace_written = True
            export_profiler_artifacts(prof, self._out_dir, with_stack=self._with_stack)
            self._done = True

        kwargs: dict[str, Any] = {
            "activities": [torch.profiler.ProfilerActivity.CPU],
            "schedule": torch.profiler.schedule(
                wait=p_wait, warmup=p_warmup, active=p_active, repeat=1
            ),
            "on_trace_ready": _on_ready,
            "record_shapes": True,
            "profile_memory": False,
            "with_stack": with_stack,
        }
        if with_stack:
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
                export_profiler_artifacts(prof_ref, self._out_dir, with_stack=self._with_stack)
        except Exception as err:
            if loop_ok:
                raise
            print(f"[topo_train.profiler] Skipping teardown after error: {err}", flush=True)
