"""Host (CPU) memory of a run: what CPU offload costs in RAM (added for E7).

With FSDP2's ``CPUOffloadPolicy`` the sharded FP32 weights, gradients and Adam state live in pinned
host memory (16 B/param under BF16 AMP), so for E7's largest models host RAM, not GPU
memory, is the limit. The result JSONs only counted the CPU *tensors* (``model_state_bytes``); this
module measures what the processes actually hold:

* ``rss_peak_bytes``: the process's peak resident set (``getrusage``; pinned pages are resident).
  Recorded per rank, so the analysis can sum it over the GPUs of a run.
* ``HostMemorySampler``: the container's memory use (cgroup ``memory.current`` / v1
  ``memory.usage_in_bytes``), sampled in a background thread on local rank 0 from before the model
  is built until the run ends. ``delta`` = peak - baseline is the run's footprint on the pod (all
  ranks, pinned buffers, Python, CUDA host allocations), on top of whatever the pod already held
  (page cache of the dataset, earlier results). The cgroup limit is the pod's RAM (Runpod enforces
  ``RUNPOD_MEM_GB`` there).
* ``cgroup_oom_kills``: the cgroup's OOM-kill counter. If host RAM runs out the kernel SIGKILLs a
  process and nothing is written; common/sweep.py compares the counter before and after a run and
  records ``status: host_oom`` instead of an unexplained ``failed``.

No torch import: common/sweep.py uses this module too. Every reader returns None where the file does
not exist (macOS, a non-cgroup host), so local CPU runs and tests work unchanged.
"""

from __future__ import annotations

import os
import resource
import sys
import threading
import time
from pathlib import Path
from typing import Any

GB = 1e9
CGROUP = Path("/sys/fs/cgroup")
_V2_CURRENT = CGROUP / "memory.current"
_V2_MAX = CGROUP / "memory.max"
_V2_EVENTS = CGROUP / "memory.events"
_V1_USAGE = CGROUP / "memory" / "memory.usage_in_bytes"
_V1_LIMIT = CGROUP / "memory" / "memory.limit_in_bytes"
_V1_OOM = CGROUP / "memory" / "memory.oom_control"
_V1_NO_LIMIT = 1 << 60  # cgroup v1 reports "no limit" as a huge number (~9.2e18)


def _read(path: Path) -> str | None:
    try:
        return path.read_text()
    except OSError:
        return None


def rss_peak_bytes() -> int | None:
    """Peak resident set of this process (Linux reports KiB, macOS bytes)."""
    try:
        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (OSError, ValueError):
        return None
    return int(v) if sys.platform == "darwin" else int(v) * 1024


def cgroup_usage_bytes() -> int | None:
    for path in (_V2_CURRENT, _V1_USAGE):
        text = _read(path)
        if text and text.strip().isdigit():
            return int(text.strip())
    return None


def cgroup_limit_bytes() -> int | None:
    text = _read(_V2_MAX)
    if text is not None:
        text = text.strip()
        return int(text) if text.isdigit() else None  # "max": no limit
    text = _read(_V1_LIMIT)
    if text and text.strip().isdigit():
        v = int(text.strip())
        return None if v >= _V1_NO_LIMIT else v
    return None


def parse_oom_kills(text: str | None) -> int | None:
    """``oom_kill N`` from cgroup v2 ``memory.events`` or v1 ``memory.oom_control``."""
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "oom_kill" and parts[1].isdigit():
            return int(parts[1])
    return None


def cgroup_oom_kills() -> int | None:
    for path in (_V2_EVENTS, _V1_OOM):
        n = parse_oom_kills(_read(path))
        if n is not None:
            return n
    return None


class HostMemorySampler:
    """Container memory use sampled every ``interval_s`` in a daemon thread (cheap: one small read)."""

    def __init__(self, enabled: bool, interval_s: float = 0.5):
        self.enabled = enabled and cgroup_usage_bytes() is not None
        self.interval_s = interval_s
        self.baseline: int | None = None
        self.peak: int | None = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        v = cgroup_usage_bytes()
        if v is not None:
            self.peak = v if self.peak is None else max(self.peak, v)
            self.samples += 1

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def start(self) -> None:
        if not self.enabled:
            return
        self.baseline = cgroup_usage_bytes()
        self._sample()
        self._thread = threading.Thread(target=self._loop, name="hostmem", daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)
            self._thread = None
        self._sample()
        limit = cgroup_limit_bytes()
        return {
            "baseline_gb": self.baseline / GB if self.baseline is not None else None,
            "peak_gb": self.peak / GB if self.peak is not None else None,
            "delta_gb": (self.peak - self.baseline) / GB if None not in (self.peak, self.baseline) else None,
            "limit_gb": limit / GB if limit else None,
            "samples": self.samples,
            "interval_s": self.interval_s,
        }


def summary(sampler: HostMemorySampler | None) -> dict[str, Any]:
    """What a result JSON records: this rank's peak RSS, and (local rank 0) the container sampler."""
    rss = rss_peak_bytes()
    out: dict[str, Any] = {"rss_peak_gb": rss / GB if rss is not None else None, "pid": os.getpid(),
                           "time": time.time()}
    if sampler is not None:
        out["cgroup"] = sampler.stop()
    return out
