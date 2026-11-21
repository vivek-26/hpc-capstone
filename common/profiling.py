"""Profiling helpers: NVTX ranges, torch.profiler, CUDA memory snapshots, nsys capture range.

All of these are opt-in per run: timing numbers always come
from runs with the profiler off.

Each profiler output is summarised on the pod right after it is written, so a small JSON comes
back with ``scripts/pull_from_pod.sh`` while the bulky raw file stays in ``profiles/raw/``:
  * torch.profiler trace   -> ``profiles/<run>_rank<r>.profile.json``     (common/profile_analysis.py)
  * CUDA memory snapshot   -> ``profiles/<run>_rank<r>.memtimeline.json`` (common/snapshot_analysis.py)
                              + ``profiles/raw/<run>_rank<r>.memviz.html`` (offline interactive viewer)
"""

from __future__ import annotations

import contextlib
import pickle
import traceback
from pathlib import Path
from typing import Any

import torch


@contextlib.contextmanager
def nvtx(name: str, record: bool = True):
    """A named range visible to both profilers: an NVTX range (Nsight Systems) and, when
    ``record`` is set, a ``record_function`` range (torch.profiler; common/profile_analysis.py
    uses these to split GPU time into data / forward / backward / optimizer)."""
    rf = torch.profiler.record_function(name) if record else contextlib.nullcontext()
    with rf:
        if torch.cuda.is_available():
            torch.cuda.nvtx.range_push(name)
            try:
                yield
            finally:
                torch.cuda.nvtx.range_pop()
        else:
            yield


class TorchProfiler:
    """torch.profiler with the lecture's schedule: wait 1, warmup 2, active 3 (Week 5g p.17)."""

    def __init__(self, enabled: bool, out_dir: Path, name: str, rank: int, device: torch.device,
                 meta: dict[str, Any] | None = None):
        self.enabled = enabled
        self.prof = None
        self.out_dir = out_dir
        self.name = name
        self.rank = rank
        self.meta = dict(meta or {})
        self.summary_path: Path | None = None
        if not enabled:
            return
        from torch.profiler import ProfilerActivity, profile, schedule

        acts = [ProfilerActivity.CPU]
        if device.type == "cuda":
            acts.append(ProfilerActivity.CUDA)
            self.meta.setdefault("gpu_name", torch.cuda.get_device_name(device))
        (out_dir / "raw").mkdir(parents=True, exist_ok=True)
        self.trace_path = out_dir / "raw" / f"{name}_rank{rank}.trace.json"
        self.prof = profile(
            activities=acts,
            schedule=schedule(wait=1, warmup=2, active=3, repeat=1),
            on_trace_ready=self._on_ready,
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        )

    @property
    def steps_needed(self) -> int:
        return 6 if self.enabled else 0

    def _on_ready(self, prof) -> None:
        prof.export_chrome_trace(str(self.trace_path))
        sort = "cuda_time_total" if torch.cuda.is_available() else "cpu_time_total"
        table = prof.key_averages().table(sort_by=sort, row_limit=25)
        (self.out_dir / f"{self.name}_rank{self.rank}_ops.txt").write_text(table)
        try:
            from . import profile_analysis

            self.summary_path = profile_analysis.summarize_file(
                self.trace_path, self.out_dir / f"{self.name}_rank{self.rank}.profile.json", meta=self.meta)
            print(f"[profile] summary -> {self.summary_path}")
        except Exception:  # noqa: BLE001 - analysis must never fail the run; the raw trace is kept
            traceback.print_exc()

    def __enter__(self):
        if self.prof:
            self.prof.__enter__()
        return self

    def __exit__(self, *exc):
        if self.prof:
            self.prof.__exit__(*exc)

    def step(self) -> None:
        if self.prof:
            self.prof.step()


class MemorySnapshot:
    """CUDA caching-allocator history; summarised to a timeline JSON + an offline HTML viewer
    (the pickle can still be opened at https://pytorch.org/memory_viz)."""

    def __init__(self, enabled: bool, out_dir: Path, name: str, rank: int, device: torch.device | None = None):
        self.enabled = enabled and torch.cuda.is_available()
        self.out_dir = out_dir
        self.stem = f"{name}_rank{rank}"
        self.path = out_dir / "raw" / f"{self.stem}.snapshot.pickle"
        self.device_index = device.index if device is not None and device.index is not None else 0
        self.done = False

    def start(self) -> None:
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            torch.cuda.memory._record_memory_history(max_entries=200_000)

    def stop(self) -> str | None:
        if not self.enabled or self.done:
            return None
        snap = torch.cuda.memory._snapshot()
        torch.cuda.memory._record_memory_history(enabled=None)
        with open(self.path, "wb") as f:
            pickle.dump(snap, f)
        self.done = True
        try:
            from . import snapshot_analysis

            snapshot_analysis.write_outputs(snap, self.device_index, self.out_dir / f"{self.stem}.memtimeline.json",
                                            self.path.with_name(f"{self.stem}.memviz.html"))
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        return str(self.path)


class NsysRange:
    """Limit an ``nsys profile --capture-range=cudaProfilerApi`` capture to the measured steps."""

    def __init__(self, enabled: bool):
        self.enabled = enabled and torch.cuda.is_available()
        self.active = False

    def start(self) -> None:
        if self.enabled and not self.active:
            torch.cuda.cudart().cudaProfilerStart()
            self.active = True

    def stop(self) -> None:
        if self.active:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            self.active = False
