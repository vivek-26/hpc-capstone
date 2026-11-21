"""Summarise a torch.profiler Chrome trace into small, plottable numbers.

Runs automatically on the pod right after a profiled run (``TorchProfiler`` in
common/profiling.py), so the bulky trace can stay in ``profiles/raw/`` (gitignored) while a small
``profiles/<run>_rank<r>.profile.json`` comes back with ``scripts/pull_from_pod.sh``. It can be
re-run anywhere:

    python -m common.profile_analysis E2_checkpointing/profiles/raw/prof_full_rank0.trace.json

What it extracts, per profiled step (averaged over the profiler's active steps):

* **GPU time by kernel category** (GEMM, attention, norm, softmax/loss, elementwise, reduction,
  copy/cast, optimizer, memcpy, memset, NCCL, other) and **by training phase** (data, forward,
  backward, optimizer). Phases come from the ``record_function`` ranges common/train.py opens;
  a kernel belongs to the phase that was open on the CPU when it was *launched*.
* **GPU busy vs idle** inside the step windows, and the **data-loading check**: time
  spent in the ``data`` range and how much of it the GPU sat idle.
* **Exposed communication** (common/trace_analysis.py) when NCCL kernels are present.
* **An operator-level roofline**, the replacement for Nsight Compute, which is blocked on Runpod.
  Each aten operator's GPU time is the sum of the kernels it launched; its FLOPs and
  bytes are derived analytically from the input shapes the profiler recorded
  (``record_shapes=True``). Arithmetic intensity = FLOPs / bytes; achieved FLOP/s and GB/s are
  compared with the pod's calibrated ceilings (common/calibrate.py) and the datasheet.

Byte counts are *compulsory* traffic (every input read once, every output written once). Real
kernels can move more (re-reads that miss L2), so achieved bandwidth here is a lower bound.
Attention is counted as causal self-attention: forward 2·B·H·S²·D FLOPs, backward 2.5× forward
(FlashAttention-2 paper). That matches the kernels SDPA runs for ``attention: sdpa`` (common/model.py
calls SDPA with ``is_causal=True``, so FlashAttention and the causal memory-efficient kernel skip
masked tiles). With ``attention: sdpa_masked`` (Hugging Face's default explicit mask) the kernel
computes every tile, so attention FLOPs and achieved TFLOP/s are understated 2× in that mode.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import trace_analysis

PHASES = ["data", "forward", "backward", "optimizer"]
CATEGORIES = ["gemm", "attention", "norm", "softmax/loss", "elementwise", "reduction", "copy/cast", "optimizer",
              "memcpy", "memset", "nccl", "other"]

# Kernel-name patterns, checked in order (first match wins). Attention before GEMM: FlashAttention
# kernel names contain "cutlass".
KERNEL_PATTERNS = [
    ("nccl", ("nccl",)),
    ("attention", ("flash", "fmha", "attention", "mem_eff", "cudnn_sdpa")),
    ("gemm", ("gemm", "cutlass", "xmma", "cublas", "s16816", "h16816", "s1688", "h1688", "wgmma", "gemv",
              "sm80_", "sm86_", "sm89_", "sm90_", "ampere_", "volta_", "turing_", "ada_")),
    ("optimizer", ("adam", "koptimizer", "optimizer")),
    ("norm", ("layer_norm", "layernorm", "rms_norm", "rmsnorm", "norm_kernel")),
    ("softmax/loss", ("softmax", "cross_entropy", "nll_loss", "logsumexp")),
    ("reduction", ("reduce_kernel", "reduce")),
    ("copy/cast", ("copy_kernel", "cast", "copy", "fill")),
    ("elementwise", ("elementwise", "vectorized", "unrolled", "pointwise", "gelu", "triton", "multi_tensor_apply",
                     "index", "embedding")),
]
# Operator-name patterns, used when a kernel name is not recognised and for CPU-only traces.
OP_PATTERNS = [
    ("nccl", ("nccl", "c10d::", "all_reduce", "allreduce", "all_gather", "reduce_scatter")),
    ("attention", ("attention",)),
    ("gemm", ("aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm", "aten::matmul", "aten::linear",
              "aten::_scaled_mm", "aten::addmv", "aten::mv")),
    ("optimizer", ("adam", "optimizer")),
    ("norm", ("norm",)),
    ("softmax/loss", ("softmax", "cross_entropy", "nll_loss", "logsumexp")),
    ("reduction", ("aten::sum", "aten::mean", "aten::max", "aten::min", "aten::norm", "aten::_foreach_norm")),
    ("copy/cast", ("aten::copy_", "aten::_to_copy", "aten::to", "aten::clone", "aten::fill_", "aten::zero_",
                   "aten::contiguous")),
]
ITEMSIZE = {"float": 4, "double": 8, "c10::Half": 2, "c10::BFloat16": 2, "long int": 8, "int": 4,
            "short int": 2, "signed char": 1, "unsigned char": 1, "bool": 1, "c10::Float8_e4m3fn": 1,
            "c10::Float8_e5m2": 1}
DTYPE_KEY = {"float": "fp32", "c10::Half": "fp16", "c10::BFloat16": "bf16"}

CPU_OP = {"cpu_op", "operator"}
RUNTIME = {"cuda_runtime", "runtime", "cuda_driver"}
KERNEL = {"kernel"}
MEMCPY = {"gpu_memcpy", "memcpy"}
MEMSET = {"gpu_memset", "memset"}
ANNOTATION = {"user_annotation"}
MAX_OPS = 60


# ----------------------------------------------------------------------------------------------
# classification
# ----------------------------------------------------------------------------------------------
def _match(name: str, patterns) -> str | None:
    low = name.lower()
    for cat, keys in patterns:
        if any(k in low for k in keys):
            return cat
    return None


def kernel_category(kernel_name: str, op_name: str | None = None) -> str:
    cat = _match(kernel_name, KERNEL_PATTERNS)
    if cat is None and op_name:
        cat = _match(op_name, OP_PATTERNS)
    return cat or "other"


def op_category(op_name: str) -> str:
    return _match(op_name, OP_PATTERNS) or "elementwise"


# ----------------------------------------------------------------------------------------------
# analytical FLOPs and bytes from recorded shapes
# ----------------------------------------------------------------------------------------------
def _is_shape(d: Any) -> bool:
    return isinstance(d, list) and len(d) > 0 and all(isinstance(x, int) for x in d)


def _prod(xs) -> int:
    out = 1
    for x in xs:
        out *= x
    return out


def tensor_args(dims: list, types: list) -> list[tuple[list[int], int, str]]:
    """(shape, itemsize, type) for every tensor input, tensor lists flattened."""
    out = []
    for i, d in enumerate(dims or []):
        t = types[i] if types and i < len(types) else ""
        if _is_shape(d):
            out.append((d, ITEMSIZE.get(t, 4), t))
        elif isinstance(d, list) and d and all(_is_shape(x) for x in d):  # TensorList
            out.extend((x, ITEMSIZE.get(t, 4), t) for x in d)
    return out


def op_cost(name: str, dims: list, types: list) -> dict[str, Any] | None:
    """FLOPs, compulsory bytes and dtype of one operator call, or None if shapes are missing."""
    ts = tensor_args(dims, types)
    if not ts:
        return None
    first_type = ts[0][2]
    dtype = DTYPE_KEY.get(first_type, first_type or "unknown")
    isz = ts[0][1]
    in_bytes = sum(_prod(s) * sz for s, sz, _ in ts)
    low = name.lower()

    def gemm(a: list[int], b: list[int], batch: int = 1) -> dict[str, Any] | None:
        if len(a) < 2 or len(b) < 2:
            return None
        m, k, n = a[-2], a[-1], b[-1]
        return {"flops": 2.0 * batch * m * k * n, "bytes": in_bytes + batch * m * n * isz, "dtype": dtype,
                "kind": "gemm"}

    shapes = [s for s, _, _ in ts]
    if name == "aten::mm" and len(shapes) >= 2:
        return gemm(shapes[0], shapes[1])
    if name in ("aten::addmm",) and len(shapes) >= 3:
        return gemm(shapes[1], shapes[2])
    if name == "aten::bmm" and len(shapes) >= 2 and len(shapes[0]) == 3:
        return gemm(shapes[0], shapes[1], shapes[0][0])
    if name == "aten::baddbmm" and len(shapes) >= 3 and len(shapes[1]) == 3:
        return gemm(shapes[1], shapes[2], shapes[1][0])
    if name == "aten::linear" and len(shapes) >= 2:
        x, w = shapes[0], shapes[1]
        rows = _prod(x[:-1])
        return {"flops": 2.0 * rows * x[-1] * w[0], "bytes": in_bytes + rows * w[0] * isz, "dtype": dtype,
                "kind": "gemm"}
    if "attention" in low and len(shapes[0]) == 4:
        q = shapes[0]
        seq = max(q[1], q[2])  # [B,H,S,D] or [B,S,H,D]; self-attention, so S_q == S_k
        fwd = 2.0 * _prod(q) * seq  # causal: half of 4·B·H·S²·D
        if "backward" in low:
            return {"flops": 2.5 * fwd, "bytes": in_bytes + 3 * _prod(q) * isz, "dtype": dtype, "kind": "attention"}
        return {"flops": fwd, "bytes": in_bytes + _prod(q) * isz, "dtype": dtype, "kind": "attention"}
    # Everything else: treat as memory-bound, ~1 FLOP per output element; output ~ largest input.
    largest = max(_prod(s) * sz for s, sz, _ in ts)
    out_elems = max(_prod(s) for s in shapes)
    return {"flops": float(out_elems), "bytes": in_bytes + largest, "dtype": dtype, "kind": "memory"}


def _shape_sig(dims: list) -> str:
    parts = []
    for d in dims or []:
        if _is_shape(d):
            parts.append("x".join(map(str, d)))
        elif isinstance(d, list) and d and all(_is_shape(x) for x in d):
            parts.append(f"list[{len(d)}]")
    return ", ".join(parts)


# ----------------------------------------------------------------------------------------------
# interval helpers
# ----------------------------------------------------------------------------------------------
def _union(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return trace_analysis._union(iv)


def _length(iv: list[tuple[float, float]]) -> float:
    return sum(e - s for s, e in iv)


def _intersect(a, b):
    return trace_analysis._intersect(a, b)


class _Phases:
    """Look up which phase range (data / forward / backward / optimizer) contains a CPU time."""

    def __init__(self, ranges: list[tuple[float, float, str]]):
        self.ranges = sorted(ranges)
        self.starts = [r[0] for r in self.ranges]

    def at(self, t: float) -> str:
        i = bisect.bisect_right(self.starts, t) - 1
        # walk back over a few ranges in case of nesting (innermost = latest start containing t)
        for j in range(i, max(-1, i - 4), -1):
            s, e, name = self.ranges[j]
            if s <= t <= e:
                return name
        return "other"


# ----------------------------------------------------------------------------------------------
# main analysis
# ----------------------------------------------------------------------------------------------
def _innermost_ops(ops: list[dict], runtimes: list[dict]) -> tuple[dict[int, int], dict[int, float]]:
    """Map runtime-event index -> innermost cpu-op index on the same thread; also each op's
    total child-op duration (so self time = dur - children)."""
    by_thread: dict[tuple, list[tuple]] = defaultdict(list)
    for i, o in enumerate(ops):
        by_thread[(o.get("pid"), o.get("tid"))].append((o["ts"], 0, -o.get("dur", 0), i))
    for j, r in enumerate(runtimes):
        by_thread[(r.get("pid"), r.get("tid"))].append((r["ts"], 1, 0, j))
    launch_op: dict[int, int] = {}
    child_us: dict[int, float] = defaultdict(float)
    for items in by_thread.values():
        items.sort()
        stack: list[int] = []
        for ts, kind, _negdur, idx in items:
            while stack and ops[stack[-1]]["ts"] + ops[stack[-1]].get("dur", 0) <= ts:
                stack.pop()
            if kind == 0:
                if stack:
                    child_us[stack[-1]] += ops[idx].get("dur", 0)
                stack.append(idx)
            elif stack:
                launch_op[idx] = stack[-1]
    return launch_op, child_us


def summarize_events(events: list[dict], meta: dict | None = None) -> dict[str, Any]:
    meta = dict(meta or {})
    ops, runtimes, device, annots = [], [], [], []
    for e in events:
        if e.get("ph") not in (None, "X") or "ts" not in e:
            continue
        c = str(e.get("cat", "")).lower()
        if c in CPU_OP:
            ops.append(e)
        elif c in RUNTIME:
            runtimes.append(e)
        elif c in KERNEL or c in MEMCPY or c in MEMSET:
            if "dur" in e:
                device.append(e)
        elif c in ANNOTATION:
            annots.append(e)

    steps = [a for a in annots if str(a.get("name", "")).startswith("ProfilerStep#")]
    n_steps = max(1, len(steps))
    step_windows = _union([(a["ts"], a["ts"] + a.get("dur", 0)) for a in steps])
    window_us = _length(step_windows)
    phase_ranges = [(a["ts"], a["ts"] + a.get("dur", 0), a["name"]) for a in annots if a.get("name") in PHASES]
    phases = _Phases(phase_ranges)

    launch_op, child_us = _innermost_ops(ops, runtimes)
    rt_by_corr = {}
    for j, r in enumerate(runtimes):
        corr = (r.get("args") or {}).get("correlation")
        if corr is not None:
            rt_by_corr[corr] = j

    gpu_mode = bool(device)
    if not gpu_mode:  # CPU-only trace (local tests): each operator's self time stands in for kernels
        device = []
        for i, o in enumerate(ops):
            self_us = o.get("dur", 0) - child_us.get(i, 0.0)
            if self_us > 0:
                device.append(dict(o, dur=self_us, _op_idx=i))

    by_cat: dict[str, float] = defaultdict(float)
    by_phase_cat: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    kernels: dict[str, dict[str, Any]] = {}
    groups: dict[tuple, dict[str, Any]] = {}
    cost_cache: dict[int, dict | None] = {}
    busy_iv: list[tuple[float, float]] = []
    attributed = 0.0
    total = 0.0

    for e in device:
        dur = float(e.get("dur", 0))
        c = str(e.get("cat", "")).lower()
        if gpu_mode:
            corr = (e.get("args") or {}).get("correlation")
            rt = rt_by_corr.get(corr)
            launch_ts = runtimes[rt]["ts"] if rt is not None else e["ts"]
            op_idx = launch_op.get(rt) if rt is not None else None
            busy_iv.append((e["ts"], e["ts"] + dur))
        else:
            launch_ts = e["ts"]
            op_idx = e["_op_idx"]
        op_name = ops[op_idx]["name"] if op_idx is not None else None
        if c in MEMCPY:
            cat = "memcpy"
        elif c in MEMSET:
            cat = "memset"
        elif gpu_mode:
            cat = kernel_category(e.get("name", ""), op_name)
        else:
            cat = op_category(op_name or "")
        phase = phases.at(launch_ts)
        total += dur
        by_cat[cat] += dur
        by_phase_cat[phase][cat] += dur

        kname = str(e.get("name", ""))[:160]
        k = kernels.setdefault(kname, {"name": kname, "category": cat, "us": 0.0, "count": 0})
        k["us"] += dur
        k["count"] += 1

        if op_idx is None:
            continue
        attributed += dur
        op = ops[op_idx]
        args = op.get("args") or {}
        if op_idx not in cost_cache:
            cost_cache[op_idx] = op_cost(op["name"], args.get("Input Dims"), args.get("Input type"))
        cost = cost_cache[op_idx]
        key = (op["name"], _shape_sig(args.get("Input Dims")), cost["dtype"] if cost else "unknown")
        g = groups.setdefault(key, {"op": key[0], "shapes": key[1], "dtype": key[2], "cats": defaultdict(float),
                                    "kind": cost["kind"] if cost else None, "us": 0.0, "calls": set(),
                                    "flops": 0.0, "bytes": 0.0, "phases": defaultdict(float)})
        g["us"] += dur
        g["cats"][cat] += dur  # an op's category = where most of its kernel time goes (cuBLAS adds memsets)
        g["phases"][phase] += dur
        if op_idx not in g["calls"]:
            g["calls"].add(op_idx)
            if cost:
                g["flops"] += cost["flops"]
                g["bytes"] += cost["bytes"]

    per = 1e3 * n_steps  # us total -> ms per step
    out: dict[str, Any] = {
        "mode": "gpu" if gpu_mode else "cpu",
        "profiled_steps": len(steps),
        "step_ms": window_us / per if window_us else None,
        "device_time_ms_per_step": total / per,
        "categories_ms": {c: by_cat[c] / per for c in CATEGORIES if by_cat.get(c)},
        "phases_ms": {p: sum(v.values()) / per for p, v in by_phase_cat.items()},
        "phase_categories_ms": {p: {c: v / per for c, v in cats.items()} for p, cats in by_phase_cat.items()},
        "attributed_frac": attributed / total if total else None,
    }

    # GPU busy / idle inside the step windows, and the data-loading check
    data_iv = _union([(s, e) for s, e, n in phase_ranges if n == "data"])
    if gpu_mode and step_windows:
        busy = _intersect(_union(busy_iv), step_windows)
        busy_us = _length(busy)
        out["gpu_busy_ms_per_step"] = busy_us / per
        out["gpu_idle_ms_per_step"] = (window_us - busy_us) / per
        out["gpu_idle_frac"] = (window_us - busy_us) / window_us
        data_us = _length(data_iv)
        idle_in_data = data_us - _length(_intersect(data_iv, _union(busy_iv)))
        out["data"] = {"ms_per_step": data_us / per, "frac_of_step": data_us / window_us,
                       "gpu_idle_during_data_ms_per_step": idle_in_data / per,
                       "gpu_idle_during_data_frac_of_step": idle_in_data / window_us,
                       "memcpy_ms_per_step": by_phase_cat.get("data", {}).get("memcpy", 0.0) / per}
    elif data_iv:
        data_us = _length(data_iv)
        out["data"] = {"ms_per_step": data_us / per,
                       "frac_of_step": data_us / window_us if window_us else None}

    if any(_match(str(e.get("name", "")), [("nccl", ("nccl",))]) for e in device if gpu_mode):
        out["comm"] = trace_analysis.analyze_events(events)

    # top kernels
    out["top_kernels"] = [
        {"name": k["name"], "category": k["category"], "ms_per_step": k["us"] / per,
         "calls_per_step": k["count"] / n_steps, "frac": k["us"] / total if total else None}
        for k in sorted(kernels.values(), key=lambda k: -k["us"])[:25]
    ]

    # operator roofline table
    rows = []
    cum = 0.0
    for g in sorted(groups.values(), key=lambda g: -g["us"]):
        if len(rows) >= MAX_OPS or (attributed and cum / attributed > 0.98):
            break
        cum += g["us"]
        secs = g["us"] / 1e6
        calls = len(g["calls"])
        row = {"op": g["op"], "shapes": g["shapes"], "dtype": g["dtype"],
               "category": max(g["cats"], key=g["cats"].get) if g["cats"] else "other",
               "kind": g["kind"], "calls_per_step": calls / n_steps, "ms_per_step": g["us"] / per,
               "frac_of_device_time": g["us"] / total if total else None,
               "main_phase": max(g["phases"], key=g["phases"].get) if g["phases"] else None,
               "flops_per_call": g["flops"] / calls if calls and g["flops"] else None,
               "bytes_per_call": g["bytes"] / calls if calls and g["bytes"] else None}
        if g["flops"] and g["bytes"] and secs > 0:
            row["intensity"] = g["flops"] / g["bytes"]
            row["achieved_tflops"] = g["flops"] / secs / 1e12
            row["achieved_gbps"] = g["bytes"] / secs / 1e9
        rows.append(row)
    out["ops"] = rows
    out["ops_coverage_frac"] = cum / total if total else None
    out["meta"] = meta
    return out


# ----------------------------------------------------------------------------------------------
# ceilings and file entry points
# ----------------------------------------------------------------------------------------------
def ceilings(gpu_name: str | None, calibration_path: str | None = None) -> dict[str, Any]:
    """Compute and bandwidth ceilings for the roofline: this pod's calibration + the datasheet."""
    from . import metrics

    out: dict[str, Any] = {"gpu": gpu_name}
    path = calibration_path or os.environ.get("HPC_CALIBRATION")
    if path and Path(path).exists():
        cal = json.loads(Path(path).read_text())
        out["calibrated"] = {
            "matmul_tflops": cal.get("matmul_tflops"),
            "hbm_gbps": min((d.get("hbm_copy_gbps") for d in cal.get("devices", []) if d.get("hbm_copy_gbps")),
                            default=None),
            "source": str(path), "pod_id": cal.get("pod_id"),
        }
    if gpu_name:
        for family, table in metrics.DATASHEET_TFLOPS.items():
            if family in gpu_name:
                out["datasheet"] = {"matmul_tflops": table, "hbm_gbps": metrics.DATASHEET_HBM_GBPS.get(family)}
    return out


def _load_events(path: Path) -> list[dict]:
    trace = trace_analysis._load(path)
    return trace["traceEvents"] if isinstance(trace, dict) else trace


def default_out(trace_path: Path) -> Path:
    name = re.sub(r"\.trace\.json(\.gz)?$", "", trace_path.name)
    folder = trace_path.parent.parent if trace_path.parent.name == "raw" else trace_path.parent
    return folder / f"{name}.profile.json"


def summarize_file(trace_path: str | Path, out_path: str | Path | None = None, meta: dict | None = None,
                   calibration: str | None = None) -> Path:
    trace_path = Path(trace_path)
    summary = summarize_events(_load_events(trace_path), meta)
    summary["trace"] = trace_path.name
    summary["ceilings"] = ceilings((meta or {}).get("gpu_name"), calibration)
    out = Path(out_path) if out_path else default_out(trace_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, default=lambda o: None if isinstance(o, float) and
                              math.isnan(o) else str(o)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="+")
    parser.add_argument("--calibration", help="calibration.json of the pod that produced the trace")
    parser.add_argument("--gpu-name", help="GPU name for datasheet ceilings (e.g. 'NVIDIA GeForce RTX 4090')")
    args = parser.parse_args()
    for t in args.traces:
        out = summarize_file(t, meta={"gpu_name": args.gpu_name} if args.gpu_name else None,
                             calibration=args.calibration)
        s = json.loads(out.read_text())
        print(f"{t} -> {out}")
        print(f"  step {s['step_ms'] or float('nan'):.1f} ms, device time {s['device_time_ms_per_step']:.1f} ms/step, "
              f"GPU idle {100 * (s.get('gpu_idle_frac') or 0):.1f}%")
        for c, v in sorted(s["categories_ms"].items(), key=lambda kv: -kv[1]):
            print(f"  {c:<14} {v:8.2f} ms/step")


if __name__ == "__main__":
    main()
