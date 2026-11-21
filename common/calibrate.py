"""Per-pod calibration and acceptance check.

Hardware ceilings differ between instances. On two 1x RTX 4090 Secure Cloud pods the GPU
numbers agreed within ~4%, but pinned CPU->GPU bandwidth was 24 GB/s on one and 3.1 GB/s on the
other (PCIe Gen 4 x16 vs Gen 3 x4). A third pod (AMD EPYC 7B13 host) had a normal
GPU but a CPU ~10x slower than usual: 38 us of CPU time per tiny GPU op launch (normal 5-12 us)
and 660 ns per step of a plain Python loop (normal ~40-80 ns), which made Pythia-160M/410M
training CPU-bound (GPU idle 93% on 160M; 410M and 1B took the same step time). So every pod is
calibrated at the start of every session, and a pod that cannot serve the session's experiments
is rejected. The CPU-speed check applies to *every* session, because every experiment reports
throughput; set HPC_ALLOW_SLOW_CPU=1 only for a memory-only session.

    python -m common.calibrate                         # measure, save, print
    python -m common.calibrate --require offload --min-ram-gb 45
    python -m common.calibrate --require multigpu
    python -m common.calibrate --require multigpu,offload --min-ram-gb 45   # E5: both (comma list)
    python -m common.calibrate --require multigpu,nvlink,offload --min-ram-gb 45   # E6 (A100 SXM)

``nvlink`` (added for E6) rejects a pod unless ``nvidia-smi topo -m`` shows an NVLink
(``NV#``) path between every pair of GPUs: the point of E6 is the interconnect, and a PCIe-only
A100 pod would pass every other check.

Compute ceiling: the best of several GEMM shapes, square and transformer-shaped
(``GEMM_SHAPES``), per dtype. Each shape's TFLOP/s is kept in ``matmul_shapes_tflops``; the old
single 8192^3 number in ``matmul_tflops_square8192``.

Writes ``hardware/<pod-type>/<pod-id>/calibration.json``; ``metrics.calibrated_peak`` reads
it (via $HPC_CALIBRATION) so MFU is reported against this pod's own measured ceiling.
Exit code 2 means the pod failed the acceptance check: terminate it and redeploy.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch

from . import env as env_lib
from . import threads

REPO_ROOT = Path(__file__).resolve().parent.parent
MIN_H2D_GBPS = 20.0  # PCIe Gen 4 x16 class (pod 1 measured 24 GB/s; pod 2's Gen 3 x4 link 3.1 GB/s)
# CPU-speed limits, each ~3x from both a normal server and the slow host above (38 us, 660 ns).
MAX_LAUNCH_US = 20.0    # CPU time per tiny eager GPU op (dispatch + cudaLaunchKernel)
MAX_PYTHON_NS = 200.0   # per iteration of a module-level `s += i` loop (same as `python -c`)
PY_LOOP = "s = 0\nfor i in range(n):\n    s += i\n"


def cpu_speed(device: torch.device | None = None) -> dict:
    """How fast the host CPU drives the GPU. Training a small model in eager PyTorch launches
    ~1,000+ kernels per step, so slow single-thread CPU speed shows up directly as GPU idle time."""
    best = float("inf")
    for _ in range(3):
        t = time.perf_counter()
        exec(PY_LOOP, {"n": 1_000_000})  # noqa: S102 - fixed benchmark code
        best = min(best, time.perf_counter() - t)
    out: dict = {"python_loop_ns_per_iter": best * 1e3}  # seconds per 1e6 iterations -> ns per iteration
    mhz = []
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("cpu MHz"):
                mhz.append(float(line.split(":")[1]))
    except OSError:
        pass
    if mhz:
        mhz.sort()
        out["cpu_mhz_median"] = mhz[len(mhz) // 2]
        out["cpu_mhz_min"], out["cpu_mhz_max"] = mhz[0], mhz[-1]
    for line in (Path("/proc/cpuinfo").read_text().splitlines() if Path("/proc/cpuinfo").exists() else []):
        if line.startswith("model name"):
            out["cpu_model"] = line.split(":", 1)[1].strip()
            break
    if device is not None and device.type == "cuda":
        x = torch.zeros(1024, device=device)
        for _ in range(2000):
            x.add_(1)
        torch.cuda.synchronize(device)
        n = 5000  # stays below the launch-queue depth, so this is CPU time, not GPU time
        t = time.perf_counter()
        for _ in range(n):
            x.add_(1)
        cpu_s = time.perf_counter() - t
        torch.cuda.synchronize(device)
        out["launch_us"] = cpu_s / n * 1e6
        out["launch_incl_sync_us"] = (time.perf_counter() - t) / n * 1e6
    return out


def _events():
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


# GEMM shapes (M, K, N) for the compute ceiling. One large square matmul alone under-states what
# the model's own GEMMs reach: on pod 4 (E0, FP32) a single 8192^3 matmul gave 54.2 TFLOP/s while
# training GEMMs ran at up to 60.9, because the big square GEMM draws more power and clocks lower
# under the board's power cap. So the ceiling is the best of square GEMMs and transformer-shaped
# ones: M = tokens per micro-batch (2048 / 8192), K / N = hidden and 4x hidden of Pythia-1B/1.4B.
GEMM_SHAPES = [(8192, 8192, 8192), (4096, 4096, 4096), (2048, 2048, 8192), (2048, 8192, 2048),
               (8192, 2048, 8192), (8192, 8192, 2048)]
MATMUL_SECONDS = 0.4  # timed window per shape, after warm-up


def matmul_tflops(device: torch.device, dtype: torch.dtype, tf32: bool = False, m: int = 8192,
                  k: int | None = None, n: int | None = None) -> float:
    k = k or m
    n = n or m
    torch.backends.cuda.matmul.allow_tf32 = tf32
    a = torch.randn(m, k, device=device, dtype=dtype)
    b = torch.randn(k, n, device=device, dtype=dtype)
    for _ in range(5):
        a @ b
    torch.cuda.synchronize(device)
    s, e = _events()
    s.record()
    for _ in range(5):
        a @ b
    e.record()
    torch.cuda.synchronize(device)
    iters = max(5, int(MATMUL_SECONDS / (s.elapsed_time(e) / 1e3 / 5)))
    s.record()
    for _ in range(iters):
        a @ b
    e.record()
    torch.cuda.synchronize(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    del a, b
    return 2.0 * m * k * n * iters / (s.elapsed_time(e) / 1e3) / 1e12


def matmul_sweep(device: torch.device, dtype: torch.dtype, tf32: bool = False) -> dict[str, float]:
    return {f"{m}x{k}x{n}": matmul_tflops(device, dtype, tf32, m, k, n) for m, k, n in GEMM_SHAPES}


def hbm_copy_gbps(device: torch.device, nbytes: int = 2_000_000_000, iters: int = 20) -> float:
    x = torch.empty(nbytes // 4, device=device)
    y = torch.empty_like(x)
    y.copy_(x)
    torch.cuda.synchronize(device)
    s, e = _events()
    s.record()
    for _ in range(iters):
        y.copy_(x)
    e.record()
    torch.cuda.synchronize(device)
    return 2 * nbytes * iters / (s.elapsed_time(e) / 1e3) / 1e9  # read + write


def host_transfer_gbps(device: torch.device, nbytes: int = 1_000_000_000, iters: int = 10) -> dict:
    h = torch.empty(nbytes, dtype=torch.uint8).pin_memory()
    d = torch.empty(nbytes, dtype=torch.uint8, device=device)
    out = {}
    for name, (dst, src) in {"h2d": (d, h), "d2h": (h, d)}.items():
        dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize(device)
        t = time.perf_counter()
        for _ in range(iters):
            dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize(device)
        out[name] = nbytes * iters / (time.perf_counter() - t) / 1e9
    return out


def smi_under_load(device: torch.device) -> dict:
    """Clocks / power / PCIe link while the GPU is busy (the link idles at Gen 1)."""
    a = torch.randn(8192, 8192, device=device, dtype=torch.bfloat16)
    for _ in range(300):  # enqueue ~3 s of work, query while it runs
        a @ a
    time.sleep(1.0)
    fields = ("clocks.sm,clocks.max.sm,temperature.gpu,power.draw,power.limit,"
              "pcie.link.gen.current,pcie.link.gen.max,pcie.link.gen.gpumax,"
              "pcie.link.width.current,pcie.link.width.max,driver_version")
    q = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits",
                        f"--id={device.index}"], check=False, capture_output=True, text=True).stdout.strip()
    torch.cuda.synchronize(device)
    vals = [v.strip() for v in q.split(",")]
    return dict(zip(fields.split(","), vals)) if len(vals) == len(fields.split(",")) else {"raw": q}


def ceilings_from_shapes(shapes: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """The ceiling used for MFU and the roofline is the best shape per dtype (see GEMM_SHAPES);
    the single 8192^3 number (the original method) is kept for comparison."""
    return {"matmul_tflops": {dt: max(v.values()) for dt, v in shapes.items()},
            "matmul_tflops_square8192": {dt: v.get("8192x8192x8192") for dt, v in shapes.items()}}


def calibrate_device(idx: int) -> dict:
    device = torch.device("cuda", idx)
    torch.cuda.set_device(device)
    res = {
        "name": torch.cuda.get_device_name(device),
        "matmul_shapes_tflops": {
            "bf16": matmul_sweep(device, torch.bfloat16),
            "fp16": matmul_sweep(device, torch.float16),
            "fp32": matmul_sweep(device, torch.float32),
            "tf32": matmul_sweep(device, torch.float32, tf32=True),
        },
        "hbm_copy_gbps": hbm_copy_gbps(device),
        "host_gbps": host_transfer_gbps(device),
        "under_load": smi_under_load(device),
    }
    res.update(ceilings_from_shapes(res["matmul_shapes_tflops"]))
    torch.cuda.empty_cache()
    return res


def gpu_links(topo: str) -> dict[str, str]:
    """GPU-pair link types from ``nvidia-smi topo -m``: {"0-1": "NV12", "0-2": "SYS", ...}.
    NV# = a bonded set of # NVLinks; SYS / NODE / PHB / PXB / PIX = a PCIe path."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", topo)
    rows = {}
    for line in text.splitlines():
        cells = line.split()
        if cells and re.fullmatch(r"GPU\d+", cells[0]):
            rows[int(cells[0][3:])] = cells[1:]
    n = len(rows)
    links = {}
    for i, cells in rows.items():
        for j in range(n):
            if j > i and j < len(cells):
                links[f"{i}-{j}"] = cells[j]
    return links


def topology() -> dict:
    q = subprocess.run(["nvidia-smi", "topo", "-m"], check=False, capture_output=True, text=True)
    return {"topo_m": q.stdout, "gpu_links": gpu_links(q.stdout)}


REQUIREMENTS = ("none", "offload", "multigpu", "nvlink")


def requirements(require: str) -> set[str]:
    """``--require`` value -> set of requirements. A comma list combines them (E5 needs both a
    multi-GPU pod and RAM for CPU offload: ``multigpu,offload``); ``none`` adds nothing."""
    reqs = {r.strip() for r in require.split(",") if r.strip()}
    unknown = reqs - set(REQUIREMENTS)
    if unknown:
        raise ValueError(f"unknown requirement(s) {sorted(unknown)}; expected {REQUIREMENTS}")
    return reqs - {"none"}


def acceptance(cal: dict, require: str, min_ram_gb: float) -> list[str]:
    problems: list[str] = []
    cpu = cal.get("cpu") or {}
    if os.environ.get("HPC_ALLOW_SLOW_CPU") != "1":
        if (cpu.get("launch_us") or 0) > MAX_LAUNCH_US:
            problems.append(f"CPU: {cpu['launch_us']:.1f} us per GPU op launch > {MAX_LAUNCH_US} us "
                            f"(slow host CPU; step times would measure the CPU, not the GPU)")
        if (cpu.get("python_loop_ns_per_iter") or 0) > MAX_PYTHON_NS:
            problems.append(f"CPU: Python loop {cpu['python_loop_ns_per_iter']:.0f} ns/iter > {MAX_PYTHON_NS} ns")
    reqs = requirements(require)
    if not reqs:
        return problems
    for d in cal["devices"]:
        h2d = d["host_gbps"]["h2d"]
        if h2d < MIN_H2D_GBPS:
            problems.append(f"GPU{d['index']}: pinned H2D {h2d:.1f} GB/s < {MIN_H2D_GBPS} GB/s")
        if "multigpu" in reqs:
            load = d["under_load"]
            gen, width = load.get("pcie.link.gen.current"), load.get("pcie.link.width.current")
            if gen and width and (int(gen) < 4 or int(width) < 16):
                problems.append(f"GPU{d['index']}: PCIe Gen {gen} x{width} (need Gen 4 x16)")
    if reqs & {"multigpu", "nvlink"} and len(cal["devices"]) < 2:
        problems.append(f"only {len(cal['devices'])} GPU visible (multigpu session)")
    if "nvlink" in reqs and len(cal["devices"]) >= 2:
        links = (cal.get("topology") or {}).get("gpu_links") or {}
        n = len(cal["devices"])
        missing = [f"{i}-{j}" for i in range(n) for j in range(i + 1, n)
                   if not str(links.get(f"{i}-{j}", "")).startswith("NV")]
        if missing:
            problems.append("no NVLink between GPU pair(s) "
                            + ", ".join(f"{m} ({links.get(m, '?')})" for m in missing)
                            + " (nvidia-smi topo -m)")
    if "offload" in reqs and min_ram_gb:
        ram = cal.get("runpod_mem_gb")
        if ram is not None and float(ram) < min_ram_gb:
            problems.append(f"pod RAM {ram} GB < {min_ram_gb} GB needed for offload")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--require", default="none",
                        help="none | offload | multigpu | nvlink, or a comma list (e.g. multigpu,nvlink,offload)")
    parser.add_argument("--min-ram-gb", type=float, default=0.0)
    parser.add_argument("--out", help="output file (default hardware/<pod-type>/<pod-id>/calibration.json)")
    args = parser.parse_args()
    requirements(args.require)  # fail fast on a typo, before a minute of calibration
    if not torch.cuda.is_available():
        print("no CUDA device; nothing to calibrate")
        return 0

    alloc = threads.detect()
    cal = {
        "pod_id": os.environ.get("RUNPOD_POD_ID", "local"),
        "pod_type": env_lib.pod_type(),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "image": os.environ.get("HPC_IMAGE"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "nccl": ".".join(map(str, torch.cuda.nccl.version())),
        "runpod_cpu_count": os.environ.get("RUNPOD_CPU_COUNT"),
        "runpod_mem_gb": os.environ.get("RUNPOD_MEM_GB"),
        "cpu_threads_detected": alloc.threads,
        "cgroup_quota": alloc.cgroup_quota,
        "cgroup_source": alloc.cgroup_source,
        "devices": [],
    }
    cal["cpu"] = cpu_speed(torch.device("cuda", 0))
    c = cal["cpu"]
    print(f"CPU {c.get('cpu_model', '?')}: {c.get('launch_us', float('nan')):.1f} us per GPU op launch "
          f"(limit {MAX_LAUNCH_US}), Python loop {c['python_loop_ns_per_iter']:.0f} ns/iter (limit {MAX_PYTHON_NS}), "
          f"clock median {c.get('cpu_mhz_median', float('nan')):.0f} MHz")
    for i in range(torch.cuda.device_count()):
        d = calibrate_device(i)
        d["index"] = i
        cal["devices"].append(d)
        print(f"GPU{i} {d['name']}: bf16 {d['matmul_tflops']['bf16']:.1f} TFLOP/s, "
              f"HBM {d['hbm_copy_gbps']:.0f} GB/s, H2D {d['host_gbps']['h2d']:.1f} GB/s, "
              f"PCIe Gen {d['under_load'].get('pcie.link.gen.current')} x{d['under_load'].get('pcie.link.width.current')}")
    if len(cal["devices"]) > 1:
        cal["topology"] = topology()
        print("GPU links (nvidia-smi topo -m): "
              + ", ".join(f"{k} {v}" for k, v in cal["topology"]["gpu_links"].items()))
    # Conservative pod-level ceiling = slowest GPU (used for MFU).
    cal["matmul_tflops"] = {k: min(d["matmul_tflops"][k] for d in cal["devices"])
                            for k in cal["devices"][0]["matmul_tflops"]}
    problems = acceptance(cal, args.require, args.min_ram_gb)
    cal["acceptance"] = {"require": args.require, "passed": not problems, "problems": problems}

    out = Path(args.out) if args.out else REPO_ROOT / "hardware" / cal["pod_type"] / cal["pod_id"] / "calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cal, indent=1))
    print(f"calibration -> {out}")
    if problems:
        print("ACCEPTANCE FAILED (" + args.require + "): " + "; ".join(problems))
        print("Terminate this pod and redeploy.")
        return 2
    print(f"acceptance ({args.require}): passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
