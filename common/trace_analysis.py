"""Exposed-communication analysis of torch.profiler Chrome traces.

Exposed communication = time when an NCCL kernel is running and **no** compute kernel is
running (lecture 22 / Week 5g p.93). Target for a healthy DP/FSDP job: <= 5-10% of step time.

    python -m common.trace_analysis E5_sharding_scaling/profiles/raw/fsdp_full_rank0.trace.json
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def _load(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def _union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _length(intervals: list[tuple[float, float]]) -> float:
    return sum(e - s for s, e in intervals)


def _intersect(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> list[tuple[float, float]]:
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def analyze(path: str | Path) -> dict:
    trace = _load(Path(path))
    events = trace["traceEvents"] if isinstance(trace, dict) else trace
    return analyze_events(events, str(path))


def analyze_events(events: list[dict], path: str = "") -> dict:
    kernels = [e for e in events if str(e.get("cat", "")).lower() == "kernel" and "dur" in e]
    comm = [(e["ts"], e["ts"] + e["dur"]) for e in kernels if "nccl" in e.get("name", "").lower()]
    comp = [(e["ts"], e["ts"] + e["dur"]) for e in kernels if "nccl" not in e.get("name", "").lower()]
    comm_u, comp_u = _union(comm), _union(comp)
    overlap = _length(_intersect(comm_u, comp_u))
    # torch.profiler marks every step twice: on the CPU (cat "user_annotation") and on the GPU
    # timeline ("gpu_user_annotation"). Count one set (the GPU's when present); counting both
    # halved every per-step time and inflated the idle time (fixed after E5's session).
    marks = [e for e in events if str(e.get("name", "")).startswith("ProfilerStep#") and "dur" in e]
    gpu_marks = [e for e in marks if e.get("cat") == "gpu_user_annotation"]
    steps = gpu_marks or [e for e in marks if e.get("cat") != "gpu_user_annotation"]
    window = sum(e["dur"] for e in steps) if steps else (
        (max(e for _, e in comm_u + comp_u) - min(s for s, _ in comm_u + comp_u)) if comm_u + comp_u else 0)
    busy = _length(_union(comm_u + comp_u))
    comm_t, comp_t = _length(comm_u), _length(comp_u)
    exposed = comm_t - overlap
    n = max(1, len(steps))
    return {
        "trace": path,
        "profiled_steps": len(steps),
        "step_ms": window / n / 1e3,
        "compute_ms_per_step": comp_t / n / 1e3,
        "comm_ms_per_step": comm_t / n / 1e3,
        "overlapped_comm_ms_per_step": overlap / n / 1e3,
        "exposed_comm_ms_per_step": exposed / n / 1e3,
        "exposed_comm_frac_of_step": exposed / window if window else None,
        "comm_overlap_frac": overlap / comm_t if comm_t else None,
        "gpu_idle_ms_per_step": (window - busy) / n / 1e3 if window else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="+")
    args = parser.parse_args()
    for t in args.traces:
        r = analyze(t)
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
