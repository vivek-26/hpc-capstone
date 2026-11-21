"""Pass/fail summary of the GPU smoke test (smoke/run.sh). Exit code 1 if any check fails."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _load(rel: str) -> dict | None:
    p = ROOT / rel
    return json.loads(p.read_text()) if p.exists() else None


def main() -> int:
    checks: list[tuple[str, bool, str]] = []
    r = _load("results/smoke_timing.json") or {}
    tel = (r.get("gpu_telemetry") or {}).get("measure") or {}
    median = (r.get("timing") or {}).get("median_s", 0)
    mfu = (r.get("flops") or {}).get("mfu_calibrated") or 0
    checks.append(("timing run ok", r.get("status") == "ok", f"median {median:.3f}s, MFU(cal) {mfu:.2f}"))
    pod = (r.get("env") or {}).get("pod_id")
    checks.append(("pod id recorded", bool(pod), str(pod)))
    data = os.environ.get("HPC_DATA")
    checks.append(("real dataset used", bool(data), str(data)))
    clock = (tel.get("sm_clock_mhz") or {}).get("median")
    temp = (tel.get("temperature_c") or {}).get("max")
    detail = f"{tel.get('n')} samples, SM {clock} MHz, max {temp} C, throttle {tel.get('throttle_reasons')}"
    checks.append(("telemetry sampled", bool(tel.get("n")), detail))
    s = _load("profiles/smoke_profile_rank0.profile.json") or {}
    idle, attributed = 100 * (s.get("gpu_idle_frac") or 0), 100 * (s.get("attributed_frac") or 0)
    detail = f"GPU idle {idle:.0f}%, kernel time attributed {attributed:.0f}%"
    checks.append(("profiler summary (GPU mode)", s.get("mode") == "gpu", detail))
    checks.append(("kernels attributed to ops >= 95%", attributed >= 95, ""))
    # Pythia-160M at micro-batch 1 launches ~1,300 tiny kernels per step, so even a healthy host
    # leaves the GPU idle a good part of the (profiled) step: 59% on pod 4 (8.4 us/launch). Pod 3's
    # slow CPU (38 us/launch) left it 93% idle (first GPU session). 80% separates the two.
    checks.append(("GPU not CPU-starved (idle < 80%)", bool(s) and idle < 80, f"GPU idle {idle:.0f}% of the step"))
    # attention: sdpa calls SDPA with is_causal=True, so BF16 runs should use FlashAttention
    # (pod 3, before the fix, ran PyTorch's memory-efficient kernel "fmha_cutlass..." instead)
    attn = [k["name"] for k in s.get("top_kernels", []) if k.get("category") == "attention"]
    flash = any("flash" in n.lower() for n in attn)
    checks.append(("attention runs FlashAttention", flash, (attn[0][:70] if attn else "no attention kernel seen")))
    m = _load("profiles/smoke_snapshot_rank0.memtimeline.json") or {}
    peak = ((_load("results/smoke_snapshot.json") or {}).get("memory") or {}).get("peak_allocated_gb")
    detail = f"snapshot peak {m.get('peak_bytes', 0) / 1e9:.3f} GB vs max_memory_allocated {peak} GB"
    checks.append(("memory snapshot summary", bool(m.get("peak_bytes")), detail))
    csvs = sorted(p.name for p in (ROOT / "profiles" / "nsys").glob("smoke_nsys_*.csv"))
    checks.append(("nsys stats CSVs", len(csvs) == 4, ", ".join(csvs)))
    width = max(len(c[0]) for c in checks)
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<{width}}  {detail}")
    bad = [c for c in checks if not c[1]]
    print("smoke test:", "all checks passed" if not bad else f"{len(bad)} check(s) failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
