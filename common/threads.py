"""Detect how many CPU threads this pod may really use.

Runpod containers see every host CPU (128 on pod 1, 80 on pod 2), but the kernel enforces a
smaller allocation. The pod's thread count is the *smallest* of:

1. the cgroup CPU quota (cgroup v2 ``cpu.max`` or cgroup v1 ``cpu.cfs_quota_us / period``),
2. ``RUNPOD_CPU_COUNT`` (set by Runpod in every pod),
3. the CPU affinity mask (``os.sched_getaffinity``),

rounded down. On pod 2: quota 13.6, RUNPOD_CPU_COUNT 16, affinity 80 -> 13 threads.

Usage on a pod (setup.sh does this)::

    python -m common.threads --export >> /root/hpc_env.sh
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class CpuAllocation:
    threads: int
    cgroup_quota: float | None
    cgroup_source: str | None
    runpod_cpu_count: int | None
    affinity: int


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except (FileNotFoundError, PermissionError, OSError):
        return None


def cgroup_cpu_quota() -> tuple[float | None, str | None]:
    """Return (cpus, source) from the cgroup CPU quota, or (None, None) if unlimited."""
    v2 = _read("/sys/fs/cgroup/cpu.max")
    if v2:
        quota, period = v2.split()[:2]
        if quota != "max":
            return float(quota) / float(period), "cgroup v2 cpu.max"
        return None, None
    for base in ("/sys/fs/cgroup/cpu,cpuacct", "/sys/fs/cgroup/cpu"):
        quota = _read(f"{base}/cpu.cfs_quota_us")
        period = _read(f"{base}/cpu.cfs_period_us")
        if quota is not None and period is not None:
            q, p = int(quota), int(period)
            if q > 0 and p > 0:
                return q / p, f"cgroup v1 {base}"
            return None, None
    return None, None


def detect() -> CpuAllocation:
    quota, source = cgroup_cpu_quota()
    env = os.environ.get("RUNPOD_CPU_COUNT")
    runpod = int(env) if env and env.isdigit() else None
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS has no sched_getaffinity
        affinity = os.cpu_count() or 1
    candidates = [c for c in (quota, runpod, affinity) if c]
    threads = max(1, math.floor(min(candidates)))
    return CpuAllocation(threads, quota, source, runpod, affinity)


def threads_per_process(local_world_size: int = 1) -> int:
    """Threads each process on this node should use (at least 1)."""
    override = os.environ.get("HPC_CPU_THREADS")
    total = int(override) if override else detect().threads
    return max(1, total // max(1, local_world_size))


def apply(local_world_size: int = 1, requested: int | None = None) -> int:
    """Set torch's intra-op thread count for this process; returns the value used."""
    import torch

    n = requested or threads_per_process(local_world_size)
    torch.set_num_threads(n)
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", action="store_true", help="print shell export lines")
    args = parser.parse_args()
    alloc = detect()
    if args.export:
        print(f"export HPC_CPU_THREADS={alloc.threads}")
        print(f"export OMP_NUM_THREADS={alloc.threads}")
        print(f"export MKL_NUM_THREADS={alloc.threads}")
    else:
        for k, v in asdict(alloc).items():
            print(f"{k:18s} {v}")


if __name__ == "__main__":
    main()
