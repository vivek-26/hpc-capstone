"""Run every configuration of an experiment, each in a fresh process (so cached memory never leaks between runs).

    python -m common.sweep E2_checkpointing/configs/sweep.yaml
    python -m common.sweep E2_checkpointing/configs/sweep.yaml --dry-run
    python -m common.sweep E2_checkpointing/configs/sweep.yaml --only 'full*' --set measure_steps=50
    python -m common.sweep E5_sharding_scaling/configs/memory.yaml --nproc 2

Experiment YAML format::

    experiment: E2_checkpointing          # folder name; results go to <folder>/results
    description: ...
    base: {model: pythia-1b, precision: bf16_amp}   # RunConfig fields shared by all runs
    variants:                             # one entry per variant (name is required)
      - {name: none, checkpointing: none}
      - {name: full, checkpointing: full, grid: {micro_batch: [1, 2, 4, 6]}}  # own grid (optional)
      - {name: full_xs, checkpointing: full, alloc_conf: "expandable_segments:True"}
      - {name: big, parallel: fsdp_full, nproc_in: [4]}   # only when the sweep runs with --nproc 4
    grid: {micro_batch: [1, 2, 4]}        # optional: cartesian product applied to every variant
                                          #   that has no `grid` of its own
    repeats: 1                            # optional: repeat each run (suffix _r1, _r2, ...)
    nproc: 1                              # optional: processes per run (torchrun if > 1)
    nsys: false                           # optional: wrap runs in `nsys profile` (+ `nsys stats` CSVs)
    out_subdir: profiling                 # optional: results go to <folder>/results/<subdir> instead, so
                                          #   evidence runs (profiling / nsys / validation) never mix
                                          #   with the timing results that analyze.py tables read
    run_timeout_s: 900                    # optional: kill a run that takes longer
    search:                               # optional: largest value that fits (binary search)
                                          #   probes run `probe_steps` steps (default 4)
      param: micro_batch                  #   field to search
      values: [1, 2, 4, 8, 16, 32]        #   ordered, smallest first; assumed monotonic
      then_benchmark: true                #   run a full measurement at the largest fitting value

``nproc_in`` (a variant key, not a RunConfig field) keeps a variant only when the sweep's process count
is in the list, so one YAML can give each GPU count its own model ladder (E7: the largest model that
fits grows with p).

Every run writes ``<experiment>/results/[<out_subdir>/]<name>.json``. nsys runs also write
``profiles/nsys/<name>_<report>.csv`` (kernel, CUDA API, memcpy and NVTX summaries from
``nsys stats``) so the bulky ``.nsys-rep`` can stay in ``profiles/raw/``. Runs whose result already exists with
status ok/oom are skipped, so an interrupted sweep resumes where it stopped (cheap on a pod).
Runs that crash or time out get a stub JSON with ``status: failed|timeout|oom`` (OOM in a
multi-process run is detected from the log). A run the kernel killed because the pod ran out of
*host* RAM (CPU offload, E7) is ``host_oom``: the container's OOM-kill counter (cgroup
``memory.events``, common/hostmem.py) went up while it ran.
"""

from __future__ import annotations

import argparse
import fnmatch
import itertools
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from . import hostmem
from .config import RunConfig, parse_overrides

REPO_ROOT = Path(__file__).resolve().parent.parent
DONE = ("ok", "oom", "host_oom")
NSYS_REPORTS = ("cuda_gpu_kern_sum", "cuda_api_sum", "cuda_gpu_mem_time_sum", "nvtx_sum")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _fmt(v: Any) -> str:
    return str(v).replace("pythia-", "").replace("/", "-").replace(".", "p")


def expand(spec: dict, overrides: dict, exp_dir: Path, nproc: int = 1) -> list[dict]:
    """Expand an experiment spec into a list of run descriptions."""
    base = dict(spec.get("base", {}))
    variants = spec.get("variants") or [{"name": "run"}]
    spec_grid = spec.get("grid") or {}
    repeats = int(spec.get("repeats", 1))
    rel = exp_dir.relative_to(REPO_ROOT)
    results_rel = rel / "results" / spec["out_subdir"] if spec.get("out_subdir") else rel / "results"
    runs = []
    for var in variants:
        var = dict(var)
        vname = var.pop("name")
        grid = var.pop("grid", None) or spec_grid  # a variant's own grid replaces the spec's
        only = var.pop("nproc_in", None)
        if only is not None:
            if not isinstance(only, list) or not all(isinstance(n, int) and n >= 1 for n in only):
                raise ValueError(f"variant {vname}: nproc_in must be a list of process counts, got {only!r}")
            if nproc not in only:
                continue
        keys = list(grid)
        combos = list(itertools.product(*(grid[k] for k in keys))) if keys else [()]
        for combo in combos:
            g = dict(zip(keys, combo))
            suffix = "".join(f"_{k.replace('micro_batch', 'mb').replace('_', '')}{_fmt(v)}"
                             for k, v in g.items())
            for r in range(repeats):
                cfg = {**base, **var, **g, **overrides}
                world = nproc if cfg.get("parallel", "none") != "none" else 1
                name = vname + suffix + (f"_p{world}" if world > 1 or cfg.get("parallel", "none") != "none"
                                         else "") + (f"_r{r + 1}" if repeats > 1 else "")
                cfg.update(experiment=spec.get("experiment", exp_dir.name), name=name,
                           out_dir=str(results_rel), profile_dir=str(rel / "profiles"))
                cfg.setdefault("tags", {})
                cfg["tags"] = {**cfg["tags"], "variant": vname, "nproc": world,
                               **{f"grid_{k}": v for k, v in g.items()}}
                RunConfig.from_dict(cfg).validate()
                runs.append(cfg)
    return runs


def child_env(cfg: dict) -> dict[str, str]:
    """Environment of a run's process. Allocator variables are removed: a run's allocator settings
    come only from its config (``alloc_conf``, applied and verified by common/train.py), so a shell
    that exports one cannot change a sweep's measurements unnoticed."""
    env = dict(os.environ)
    env.pop("PYTORCH_ALLOC_CONF", None)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    return env


class Runner:
    def __init__(self, spec: dict, exp_dir: Path, nproc: int | None, force: bool, dry: bool):
        self.spec = spec
        self.exp_dir = exp_dir
        self.nproc = nproc or int(spec.get("nproc", 1))
        self.nsys = bool(spec.get("nsys", False))
        self.timeout = int(spec.get("run_timeout_s", 900))
        self.force = force
        self.dry = dry
        self.log_dir = exp_dir / "results" / "logs"
        self.statuses: list[tuple[str, str]] = []

    def result_path(self, cfg: dict) -> Path:
        return REPO_ROOT / cfg["out_dir"] / f"{cfg['name']}.json"

    def command(self, cfg: dict, cfg_path: Path) -> list[str]:
        distributed = cfg.get("parallel", "none") != "none"
        if distributed:
            cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes", "1",
                   "--nproc_per_node", str(self.nproc), "--master_addr", "127.0.0.1",
                   "--master_port", str(_free_port()), "-m", "common.train", "--config", str(cfg_path)]
        else:
            cmd = [sys.executable, "-m", "common.train", "--config", str(cfg_path)]
        if self.nsys:
            out = REPO_ROOT / cfg["profile_dir"] / "raw" / cfg["name"]
            out.parent.mkdir(parents=True, exist_ok=True)
            cmd = ["nsys", "profile", "-t", "cuda,nvtx,osrt,cublas", "--capture-range=cudaProfilerApi",
                   "--capture-range-end=stop", "--force-overwrite", "true", "-o", str(out)] + cmd
        return cmd

    def run_one(self, cfg: dict) -> str:
        path = self.result_path(cfg)
        if not self.force and path.exists():
            status = json.loads(path.read_text()).get("status")
            if status in DONE:
                print(f"  skip  {cfg['name']} (already {status})")
                self.statuses.append((cfg["name"], status))
                return status
        if self.nsys:
            cfg = {**cfg, "nsys_capture": True}
        if self.dry:
            print(f"  plan  {cfg['name']}: " + ", ".join(
                f"{k}={v}" for k, v in cfg.items() if k not in ("out_dir", "profile_dir", "tags", "experiment", "name")))
            return "planned"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = self.log_dir / f"{cfg['name']}.config.json"
        cfg_path.write_text(json.dumps(cfg, indent=1))
        log_path = self.log_dir / f"{cfg['name']}.log"
        env = child_env(cfg)
        if sys.platform == "darwin":  # local CPU runs: keep gloo on loopback (avoids rendezvous hangs)
            env.setdefault("GLOO_SOCKET_IFNAME", "lo0")
        t0 = time.time()
        kills_before = hostmem.cgroup_oom_kills()
        print(f"  run   {cfg['name']} ...", end="", flush=True)
        try:
            with open(log_path, "w") as log:
                proc = subprocess.run(self.command(cfg, cfg_path), check=False, stdout=log, stderr=subprocess.STDOUT,
                                      cwd=REPO_ROOT, env=env, timeout=self.timeout)
            code = proc.returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            code, timed_out = -1, True
        kills_after = hostmem.cgroup_oom_kills()
        host_oom = kills_before is not None and kills_after is not None and kills_after > kills_before
        status = self._status(path, log_path, code, timed_out, cfg, t0, host_oom)
        print(f" {status} ({time.time() - t0:.0f}s)")
        if self.nsys and status == "ok":
            self.nsys_stats(cfg)
        self.statuses.append((cfg["name"], status))
        return status

    def nsys_stats(self, cfg: dict) -> None:
        """Summarise the .nsys-rep into small CSVs (kernels, CUDA API, memcpy, NVTX ranges)."""
        rep = REPO_ROOT / cfg["profile_dir"] / "raw" / f"{cfg['name']}.nsys-rep"
        if not rep.exists():
            print(f"  ! no {rep.name}; nsys stats skipped")
            return
        prefix = REPO_ROOT / cfg["profile_dir"] / "nsys" / cfg["name"]
        prefix.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["nsys", "stats", "--report", ",".join(NSYS_REPORTS), "--format", "csv", "--force-export=true",
               "--force-overwrite=true", "--output", str(prefix), str(rep)]
        with open(self.log_dir / f"{cfg['name']}.nsys_stats.log", "w") as log:
            code = subprocess.run(cmd, check=False, stdout=log, stderr=subprocess.STDOUT, cwd=REPO_ROOT).returncode
        made = sorted(p.name for p in prefix.parent.glob(f"{cfg['name']}_*.csv"))
        print(f"  nsys stats -> {len(made)} csv file(s)" + ("" if code == 0 else f" (exit {code}, see log)"))

    def _status(self, path: Path, log_path: Path, code: int, timed_out: bool, cfg: dict, started: float,
                host_oom: bool = False) -> str:
        # A result written by *this* run is newer than the run's start. (Comparing with the log's
        # mtime is wrong: nsys keeps writing to the log for seconds after training has finished.)
        if path.exists() and path.stat().st_mtime >= started - 1:
            return json.loads(path.read_text()).get("status", "unknown")
        log = log_path.read_text(errors="replace") if log_path.exists() else ""
        if "OutOfMemoryError" in log or "CUDA out of memory" in log or "CUBLAS_STATUS_ALLOC_FAILED" in log:
            status = "oom"
        elif host_oom:  # the kernel killed a process of this run: the pod ran out of host RAM
            status = "host_oom"
        elif timed_out:
            status = "timeout"
        else:
            status = "failed"
        stub = {"config": cfg, "status": status, "returncode": code,
                "log": str(log_path.relative_to(REPO_ROOT))}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(stub, indent=1))
        return status

    def search(self, cfg: dict, search: dict) -> None:
        """Binary search for the largest value of ``param`` that fits (probe runs: ``probe_steps``)."""
        param, values = search["param"], list(search["values"])
        probes_dir = str(Path(cfg["out_dir"]) / "probes")
        summary_path = REPO_ROOT / cfg["out_dir"] / f"{cfg['name']}__search.json"
        lo, hi = 0, len(values) - 1
        best = None
        tried: dict[str, str] = {}
        while lo <= hi:
            mid = (lo + hi) // 2
            v = values[mid]
            probe = {**cfg, param: v, "probe": True, "out_dir": probes_dir,
                     "name": f"{cfg['name']}__probe_{param}{_fmt(v)}"}
            status = self.run_one(probe)
            tried[str(v)] = status
            if status == "ok":
                best, lo = v, mid + 1
            elif status in ("oom", "planned"):
                hi = mid - 1
            else:
                print(f"  ! probe failed ({status}); stopping search for {cfg['name']}")
                break
        if self.dry:
            return
        summary = {"name": cfg["name"], "param": param, "values": values, "max_fit": best,
                   "probes": tried, "config": cfg}
        summary_path.write_text(json.dumps(summary, indent=1))
        print(f"  => {cfg['name']}: largest {param} that fits = {best}")
        if best is not None and search.get("then_benchmark", False):
            self.run_one({**cfg, param: best, "name": f"{cfg['name']}__max"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="experiment YAML (e.g. E2_checkpointing/configs/sweep.yaml)")
    parser.add_argument("--only", nargs="*", help="run only names matching these globs")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override for every run")
    parser.add_argument("--nproc", type=int, help="processes per run (overrides the YAML)")
    parser.add_argument("--force", action="store_true", help="re-run even if a result exists")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg_path = Path(args.config).resolve()
    spec = yaml.safe_load(cfg_path.read_text())
    exp_dir = cfg_path.parent.parent
    overrides = parse_overrides(args.set)
    nproc = args.nproc or int(spec.get("nproc", 1))
    runs = expand(spec, overrides, exp_dir, nproc)
    if args.only:
        runs = [r for r in runs if any(fnmatch.fnmatch(r["name"], pat) for pat in args.only)]
    runner = Runner(spec, exp_dir, nproc, args.force, args.dry_run)
    print(f"[sweep] {cfg_path.relative_to(REPO_ROOT)}: {len(runs)} run(s), nproc={runner.nproc}")
    for cfg in runs:
        if spec.get("search"):
            runner.search(cfg, spec["search"])
        else:
            runner.run_one(cfg)
    bad = [(n, s) for n, s in runner.statuses if s not in DONE + ("planned",)]
    print(f"[sweep] done: {len(runner.statuses)} run(s); problems: {bad or 'none'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
