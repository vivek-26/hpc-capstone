"""Optimizer-step microbenchmark (E4 follow-up): time of one AdamW step on Pythia-1B-sized
parameters (1.01e9 elements in 1B's tensor shapes) for each optimizer implementation and
parameter dtype, and the bandwidth it implies.

    python scripts/bench_optimizer.py [--out results.json]

Why: E4's profile showed fused AdamW at 36.5 ms on BF16 parameters vs 37.9 ms on FP32, although
a memory-bound update moves half the bytes (14 vs 28 B/param). This separates the kernel from
the training loop.
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

sys.path.insert(0, ".")
from common.model import build_meta, layers  # noqa: E402


def shapes() -> list[tuple[int, ...]]:
    m = build_meta("pythia-1b", "sdpa", torch.float32)
    return [tuple(p.shape) for p in m.parameters()]


def bench(kind: str, dtype: torch.dtype, shp, steps: int = 10) -> dict:
    params = [torch.nn.Parameter(torch.randn(s, device="cuda", dtype=dtype) * 0.02) for s in shp]
    for p in params:
        p.grad = torch.randn_like(p) * 1e-3
    kw = dict(lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    if kind == "8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(params, **kw)
    else:
        opt = torch.optim.AdamW(params, fused=kind == "fused", foreach=kind == "foreach", **kw)
    for _ in range(3):
        opt.step()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start.record()
    for _ in range(steps):
        opt.step()
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / steps
    n = sum(p.numel() for p in params)
    b = 2 if dtype == torch.bfloat16 else 4
    state_b = 1 if kind == "8bit" else b
    traffic = n * (3 * b + 4 * state_b)  # read p, g, m, v; write p, m, v (compulsory traffic)
    out = {"kind": kind, "dtype": str(dtype).replace("torch.", ""), "params": n, "ms": ms,
           "elements_per_s": n / ms * 1e3, "bytes_per_param": traffic / n, "gb_per_s": traffic / ms / 1e6,
           "step_temp_gb": (torch.cuda.max_memory_allocated() - base) / 1e9}
    del opt, params
    torch.cuda.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args()
    shp = shapes()
    rows = []
    for kind in ("foreach", "fused", "8bit"):
        for dtype in (torch.float32, torch.bfloat16):
            r = bench(kind, dtype, shp)
            rows.append(r)
            print(f"{kind:8s} {r['dtype']:9s} {r['ms']:7.1f} ms  {r['elements_per_s'] / 1e9:5.1f} G params/s  "
                  f"{r['bytes_per_param']:4.0f} B/param -> {r['gb_per_s']:5.0f} GB/s  step temporary {r['step_temp_gb']:.2f} GB")
    if args.out:
        json.dump({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "rows": rows},
                  open(args.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
