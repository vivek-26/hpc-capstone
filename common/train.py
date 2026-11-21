"""Run one training configuration and write one result JSON.

    python -m common.train --config run.json
    python -m common.train --set model=tiny data=synthetic device=cpu measure_steps=5
    torchrun --nproc_per_node 2 -m common.train --config run.json      # parallel != none

Measurement protocol:
* ``warmup_steps`` steps are run and discarded, then ``measure_steps`` steps are timed with a
  device synchronisation at each step boundary; the result reports median and IQR.
* Peak memory is tracked for the whole run, and per phase (forward / backward / optimizer) on
  the first measured step. With gradient accumulation the second micro-batch's forward and
  backward are tracked too (``forward_accum`` / ``backward_accum``): it runs on top of the first
  micro-batch's gradients, which the first micro-batch never sees (common/memory_model.py), and every later
  micro-batch repeats it.
* Model-state bytes (weights, grads, optimizer state) are counted directly from the tensors,
  per device, so they can be compared with the analytical memory model.
* Single-process out-of-memory errors are caught and reported as ``status: oom``.
* Host memory (``host_memory``): each rank's peak RSS, and on local rank 0 the container's memory
  use sampled from before the build to the end (common/hostmem.py): what CPU offload costs in RAM.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from . import env as env_lib
from . import hostmem, memory_model, metrics, parallel, precision, profiling, telemetry, threads
from .config import RunConfig, parse_overrides
from .data import TokenBatches
from .model import count_params

REPO_ROOT = Path(__file__).resolve().parent.parent


def _is_oom(err: BaseException) -> bool:
    if isinstance(err, torch.OutOfMemoryError):
        return True
    msg = str(err)
    return "out of memory" in msg.lower() or "CUBLAS_STATUS_ALLOC_FAILED" in msg


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _percentile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def resolve_grad_accum(cfg: RunConfig, world: int) -> int:
    if cfg.global_batch_seqs is None:
        return cfg.grad_accum
    per_step = cfg.micro_batch * world
    if cfg.global_batch_seqs % per_step:
        raise ValueError(f"global_batch_seqs={cfg.global_batch_seqs} not divisible by "
                         f"micro_batch*world={per_step}")
    return cfg.global_batch_seqs // per_step


def apply_alloc_conf(cfg: RunConfig) -> None:
    """Apply ``cfg.alloc_conf`` (e.g. ``expandable_segments:True``) to the CUDA caching allocator.

    Done through ``torch.cuda.memory._set_allocator_settings`` before the first CUDA allocation,
    not through the environment: on PyTorch 2.9.1 ``PYTORCH_ALLOC_CONF=expandable_segments:True``
    is silently ignored by the CUDA allocator (segments stay non-expandable; found in E3),
    although PyTorch's own deprecation warning recommends that name over PYTORCH_CUDA_ALLOC_CONF.
    ``allocator_state`` checks afterwards that the setting really took effect.
    """
    if not cfg.alloc_conf or not torch.cuda.is_available():
        return
    if torch.cuda.is_initialized():
        print(f"[train] WARNING: CUDA already initialised; alloc_conf={cfg.alloc_conf!r} applies to new "
              "segments only", file=sys.stderr)
    torch.cuda.memory._set_allocator_settings(cfg.alloc_conf)


def allocator_state(cfg: RunConfig, device: torch.device) -> dict[str, Any]:
    """Allocator settings actually in force (read from the live segments), and a hard check that a
    requested ``expandable_segments:True`` took effect, so a no-op setting can never pass silently."""
    if device.type != "cuda":
        return {"alloc_conf": cfg.alloc_conf}
    segs = torch.cuda.memory_snapshot()
    expandable = any(seg.get("is_expandable") for seg in segs)
    wanted = "expandable_segments:true" in (cfg.alloc_conf or "").replace(" ", "").lower()
    if wanted and not expandable:
        raise RuntimeError(f"alloc_conf={cfg.alloc_conf!r} requested but no CUDA segment is expandable")
    return {"alloc_conf": cfg.alloc_conf, "expandable_segments": expandable, "segments": len(segs)}


def memory_fraction_for(cfg: RunConfig, total_bytes: int) -> float | None:
    """Per-process cap as a fraction of the device: ``memory_cap_gb`` (GB of allocator memory, E6:
    the RTX 4090's reach on an 80 GB A100) or ``memory_fraction`` as given."""
    if cfg.memory_cap_gb is not None:
        frac = cfg.memory_cap_gb * 1e9 / total_bytes
        if frac >= 1.0:
            return None  # the device is no larger than the cap: nothing to cap
        return frac
    return cfg.memory_fraction


def apply_memory_cap(cfg: RunConfig, device: torch.device) -> dict[str, Any] | None:
    """Cap the caching allocator (torch.cuda.set_per_process_memory_fraction). The CUDA context and
    NCCL buffers are outside the allocator and not counted by the cap (E5: 0.64-0.66 GB)."""
    if device.type != "cuda" or (cfg.memory_fraction is None and cfg.memory_cap_gb is None):
        return None
    total = torch.cuda.get_device_properties(device).total_memory
    frac = memory_fraction_for(cfg, total)
    if frac is None:
        return {"fraction": None, "cap_gb": None, "device_total_gb": total / 1e9}
    torch.cuda.set_per_process_memory_fraction(frac, device)
    return {"fraction": frac, "cap_gb": frac * total / 1e9, "device_total_gb": total / 1e9}


def run(cfg: RunConfig) -> dict[str, Any]:
    cfg.validate()
    apply_alloc_conf(cfg)
    info, device = parallel.init_distributed(cfg)
    n_threads = threads.apply(info.local_world_size, cfg.num_threads)
    torch.manual_seed(cfg.seed)
    precision.configure_matmul(cfg)
    memory_cap = apply_memory_cap(cfg, device)

    grad_accum = resolve_grad_accum(cfg, info.world_size)
    cfg.grad_accum = grad_accum
    out_dir, prof_dir = _resolve(cfg.out_dir), _resolve(cfg.profile_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prof_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {"config": cfg.to_dict(), "status": "ok"}
    if memory_cap:
        result["memory_cap"] = memory_cap
    snapshot = profiling.MemorySnapshot(cfg.memory_snapshot, prof_dir, cfg.name, info.rank, device)
    snapshot.start()
    tracker = metrics.MemoryTracker(device)
    # nvidia-smi clocks / temperature / power during the run (GPU heating check); not for probes
    gpu_tel = telemetry.GpuTelemetry(cfg.telemetry and not cfg.probe, device,
                                     out_dir / "logs" / f"{cfg.name}.rank{info.rank}.smi.csv",
                                     cfg.telemetry_interval_ms)
    gpu_tel.start()
    # Host RAM (CPU offload keeps weights, gradients and Adam state in pinned host memory; E7):
    # container memory sampled on local rank 0 from before the build, peak RSS on every rank.
    host_mem = hostmem.HostMemorySampler(info.local_rank == 0)
    host_mem.start()

    step = -1
    where = "build"  # phase in progress, reported if it runs out of memory (E7: which branch set the wall)
    losses: list[float] = []
    grad_norms: list[float] = []
    step_times: list[float] = []
    state_bytes: dict[str, Any] = {}
    try:
        t_build = time.perf_counter()
        model, optimizer, ckpt = parallel.build(cfg, info, device)
        _sync(device)
        result["build_s"] = time.perf_counter() - t_build
        result["allocated_after_init_gb"] = tracker.allocated() / metrics.GB
        result["allocator"] = allocator_state(cfg, device)
        base = parallel.unwrap(model)
        data = TokenBatches(cfg.data, cfg.seq_len, cfg.micro_batch, grad_accum, info.world_size,
                            info.rank, cfg.seed, base.config.vocab_size, device)
        scaler = precision.grad_scaler(cfg, device)
        prof = profiling.TorchProfiler(
            cfg.torch_profile, prof_dir, cfg.name, info.rank, device,
            meta={"name": cfg.name, "rank": info.rank, "world_size": info.world_size, "model": cfg.model,
                  "precision": cfg.precision, "allow_tf32": cfg.allow_tf32, "checkpointing": cfg.checkpointing,
                  "parallel": cfg.parallel, "optimizer": cfg.optimizer, "seq_len": cfg.seq_len,
                  "micro_batch": cfg.micro_batch, "grad_accum": grad_accum})
        nsys = profiling.NsysRange(cfg.nsys_capture)

        warmup = 0 if cfg.probe else cfg.warmup_steps
        measure = cfg.probe_steps if cfg.probe else cfg.measure_steps
        total = max(warmup + measure, prof.steps_needed,
                    cfg.snapshot_steps if cfg.memory_snapshot else 0)
        model.train()
        with prof:
            for step in range(total):
                measuring = step >= warmup
                if step == warmup:
                    nsys.start()
                    gpu_tel.mark("measure_start")
                phase = cfg.phase_memory and not cfg.probe and step == warmup
                _sync(device)
                t0 = time.perf_counter()
                with profiling.nvtx("step", record=False):
                    loss_sum = torch.zeros((), device=device)
                    for micro in range(grad_accum):
                        where = "data"
                        with profiling.nvtx("data"):
                            x = data.get(step, micro)
                        last = micro == grad_accum - 1
                        # micro 0: no gradients yet; micro 1: on top of micro 0's gradients
                        track = phase and micro < 2
                        sfx = "" if micro == 0 else "_accum"
                        with parallel.grad_sync(model, cfg, last):
                            if track:
                                tracker.begin("forward" + sfx)
                            where = "forward"
                            with profiling.nvtx("forward"), precision.autocast(cfg, device):
                                loss = model(input_ids=x, labels=x).loss / grad_accum
                            if track:
                                tracker.end()
                                tracker.begin("backward" + sfx)
                            where = "backward"
                            with profiling.nvtx("backward"):
                                (scaler.scale(loss) if scaler else loss).backward()
                            if track:
                                tracker.end()
                        loss_sum += loss.detach().float()
                    if cfg.record_grad_norm:
                        where = "grad_norm"
                        if scaler:
                            scaler.unscale_(optimizer)
                        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
                        if hasattr(gn, "full_tensor"):
                            gn = gn.full_tensor()
                        grad_norms.append(float(gn))
                    if phase:
                        state_bytes = metrics.model_state_bytes(base, optimizer)
                        tracker.begin("optimizer")
                    where = "optimizer"
                    with profiling.nvtx("optimizer"):
                        if scaler:
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    if phase:
                        tracker.end()
                _sync(device)
                dt = time.perf_counter() - t0
                if info.world_size > 1:
                    dist.all_reduce(loss_sum)
                    loss_sum /= info.world_size
                losses.append(float(loss_sum))
                if measuring:
                    step_times.append(dt)
                prof.step()
                if cfg.memory_snapshot and step + 1 == cfg.snapshot_steps:
                    result["snapshot"] = snapshot.stop()
            nsys.stop()
            gpu_tel.mark("measure_end")
        if not state_bytes:
            state_bytes = metrics.model_state_bytes(base, optimizer)
    except BaseException as err:
        if _is_oom(err):
            # One line per rank in the log, so a multi-process OOM (no result JSON: the exception is
            # re-raised and torchrun stops the job) still says where it happened (E7 analyze.py).
            print(f"[train] rank {info.rank}: out of memory in {where} at step {step}", file=sys.stderr, flush=True)
        if _is_oom(err) and info.world_size == 1:
            result["status"] = "oom"
            result["oom_step"] = step
            result["oom_phase"] = where
            result["error"] = str(err).splitlines()[0][:500]
        else:
            traceback.print_exc()
            raise
    finally:
        snapshot.stop()
        result["gpu_telemetry"] = gpu_tel.stop()
        result["host_memory"] = hostmem.summary(host_mem)

    # ------------------------------------------------------------------ summarise
    result["losses"] = losses
    result["grad_norms"] = grad_norms
    result["step_times_s"] = step_times
    result["grad_accum"] = grad_accum
    result["world_size"] = info.world_size
    result["tokens_per_step"] = cfg.micro_batch * grad_accum * info.world_size * cfg.seq_len
    result["memory"] = tracker.summary()
    result["model_state_bytes"] = state_bytes
    pc = count_params(cfg.model)
    result["params"] = pc.__dict__ | {"non_embedding": pc.non_embedding}
    result["checkpointing"] = locals().get("ckpt", {})
    result["cpu_threads"] = n_threads
    result["prediction"] = memory_model.predict(cfg, info.world_size, pc).as_dict()

    if step_times:
        med = statistics.median(step_times)
        q1, q3 = _percentile(step_times, 0.25), _percentile(step_times, 0.75)
        mean = statistics.fmean(step_times)
        std = statistics.pstdev(step_times) if len(step_times) > 1 else 0.0
        tok_s = result["tokens_per_step"] / med
        key = metrics.precision_key(cfg.precision, cfg.allow_tf32)
        mf = metrics.model_flops_per_token(pc, cfg.seq_len)
        ck = result["checkpointing"] or {}
        hf = metrics.hardware_flops_per_token(pc, cfg.seq_len, ck.get("checkpointed_layers", 0),
                                              ck.get("checkpointed_attention", 0))
        gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
        peaks = {"datasheet": metrics.datasheet_peak(gpu, key), "calibrated": metrics.calibrated_peak(key)}
        result["timing"] = {
            "median_s": med, "iqr_s": q3 - q1, "p25_s": q1, "p75_s": q3, "mean_s": mean, "std_s": std,
            "cv": std / mean if mean else None, "n": len(step_times),
        }
        result["throughput"] = {"tokens_per_s": tok_s, "tokens_per_s_per_gpu": tok_s / info.world_size}
        result["flops"] = {"model_per_token": mf, "hardware_per_token": hf, "peak_key": key,
                           "peak_tflops": peaks}
        for which, peak in peaks.items():
            if peak:
                denom = peak * 1e12 * info.world_size
                result["flops"][f"mfu_{which}"] = mf * tok_s / denom
                result["flops"][f"hfu_{which}"] = hf * tok_s / denom

    # Per-rank memory (FSDP/ZeRO shard sizes differ only by padding, DDP should be equal).
    if info.world_size > 1 and dist.is_initialized():
        gathered: list[Any] = [None] * info.world_size
        dist.all_gather_object(gathered, {"memory": result["memory"], "state": state_bytes,
                                          "host_rss_peak_gb": result["host_memory"].get("rss_peak_gb")})
        result["per_rank"] = gathered

    result["env"] = env_lib.collect(info.local_rank)
    if info.is_main:
        path = out_dir / f"{cfg.name}.json"
        path.write_text(json.dumps(result, indent=1, default=str))
        print(f"[train] {cfg.name}: status={result['status']} -> {path}")
        if step_times:
            print(f"[train] median step {result['timing']['median_s']:.4f}s  "
                  f"tokens/s {result['throughput']['tokens_per_s']:.0f}  "
                  f"peak alloc {result['memory'].get('peak_allocated_gb', float('nan')):.2f} GB")
    parallel.shutdown()
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="RunConfig JSON written by common/sweep.py")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args(argv)
    base = json.loads(Path(args.config).read_text()) if args.config else {}
    base.update(parse_overrides(args.set))
    cfg = RunConfig.from_dict(base)
    result = run(cfg)
    return 0 if result["status"] in ("ok", "oom") else 1


if __name__ == "__main__":
    sys.exit(main())
