"""Run configuration.

A *run* is one training configuration executed in one fresh process (or one torchrun job).
Experiment YAML files (E*/configs/*.yaml) describe a *sweep* of runs; see common/sweep.py.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PRECISIONS = ("fp32", "fp16_amp", "bf16_amp", "bf16_master", "bf16_pure")
CHECKPOINTING = ("none", "full", "every_k", "attn")
PARALLEL = ("none", "ddp", "zero1", "fsdp_grad_op", "fsdp_full", "fsdp_offload")
OPTIMIZERS = ("adamw", "adamw8bit")
ATTENTION = ("sdpa", "sdpa_masked", "eager")


@dataclass
class RunConfig:
    # ---- identity -------------------------------------------------------------------------
    experiment: str = "scratch"
    name: str = "run"
    out_dir: str = "scratch/results"      # result JSON goes here (relative to repo root)
    profile_dir: str = "scratch/profiles"  # traces / snapshots go here
    tags: dict[str, Any] = field(default_factory=dict)  # free-form labels copied into results

    # ---- model ------------------------------------------------------------------------------
    model: str = "pythia-160m"   # pythia-70m ... pythia-12b, or "tiny" (local tests)
    attention: str = "sdpa"      # sdpa (causal, FlashAttention-eligible) | sdpa_masked (HF default) | eager
    seq_len: int = 2048

    # ---- batch ------------------------------------------------------------------------------
    micro_batch: int = 1          # sequences per GPU per micro-step
    grad_accum: int = 1           # micro-steps per optimizer step
    global_batch_seqs: int | None = None  # if set, grad_accum = global / (micro_batch * world)

    # ---- memory techniques -------------------------------------------------------------------
    precision: str = "bf16_amp"
    allow_tf32: bool = False      # only meaningful for precision=fp32
    checkpointing: str = "none"   # none | full | every_k | attn
    ckpt_every: int = 2           # for every_k: checkpoint layers with index % ckpt_every == 0
    optimizer: str = "adamw"      # adamw | adamw8bit
    fused_adam: bool = False
    parallel: str = "none"        # none | ddp | zero1 | fsdp_grad_op | fsdp_full | fsdp_offload
    fsdp_reduce_every_micro: bool = False  # FSDP + accumulation: reduce-scatter after every micro-batch
    #   (sharded gradients accumulate; more communication) instead of only after the last one (the
    #   default, like DDP's no_sync: FSDP2 then keeps *unsharded* gradients in the reduce dtype,
    #   FP32 under bf16_amp, between micro-batches; common/memory_model.py)
    memory_fraction: float | None = None  # cap per-process GPU memory (e.g. 24/80 on an A100)
    memory_cap_gb: float | None = None  # same cap in GB (1e9 B) of caching-allocator memory; the
    #   fraction is computed from the device's total at run time. E6 uses 24.6: what an RTX 4090's
    #   allocator can reach (25.25 GB total minus the 0.64-0.66 GB of CUDA context + NCCL that E5
    #   measured outside the allocator). memory_fraction 0.3 of an A100-80GB would allow 25.5 GB.
    alloc_conf: str | None = None  # CUDA caching-allocator settings, e.g. "expandable_segments:True"
    #   (E2: near-limit runs OOMed from fragmentation). Applied by common/train.py with torch.cuda.memory._set_allocator_settings
    #   before CUDA starts, and verified from the live segments (PYTORCH_ALLOC_CONF is ignored for
    #   expandable_segments on torch 2.9.1; found in E3).

    # ---- optimisation ------------------------------------------------------------------------
    lr: float = 3e-4
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8

    # ---- run length (short steady-state runs) -----------------------------------------------------
    warmup_steps: int = 10
    measure_steps: int = 30
    probe: bool = False           # OOM-search probe: probe_steps steps, report ok / oom only
    probe_steps: int = 4          # was 2 until E2: a 2-step probe reaches peak *allocated* memory
    #   but not the worst fragmentation (E2: every4 @ mb 3 passed, then OOMed at step 3)

    # ---- instrumentation -----------------------------------------------------------------------
    record_grad_norm: bool = False      # adds a reduction per step; use for correctness runs
    phase_memory: bool = True           # per-phase peaks (fwd / bwd / opt) on the first measured step
    torch_profile: bool = False         # torch.profiler: wait 1, warmup 2, active 3
    memory_snapshot: bool = False       # CUDA memory snapshot over the first steps
    snapshot_steps: int = 3
    nsys_capture: bool = False          # cudaProfilerStart/Stop around the measured window
    telemetry: bool = True              # nvidia-smi clocks / temperature / power sampled during the run
    telemetry_interval_ms: int = 500

    # ---- data -------------------------------------------------------------------------------
    data: str = "auto"            # path to .bin memmap, "synthetic", or "auto" ($HPC_DATA or synthetic)
    seed: int = 1234

    # ---- system -------------------------------------------------------------------------------
    device: str = "auto"          # auto | cuda | cpu
    num_threads: int | None = None  # None: detect from the pod allocation (common/threads.py)
    dist_timeout_s: int = 300

    # ------------------------------------------------------------------------------------------
    def validate(self) -> None:
        def check(value: str, allowed: tuple[str, ...], what: str) -> None:
            if value not in allowed:
                raise ValueError(f"{what}={value!r}; expected one of {allowed}")

        check(self.precision, PRECISIONS, "precision")
        check(self.checkpointing, CHECKPOINTING, "checkpointing")
        check(self.parallel, PARALLEL, "parallel")
        check(self.optimizer, OPTIMIZERS, "optimizer")
        check(self.attention, ATTENTION, "attention")
        if self.parallel.startswith("fsdp"):
            if self.precision not in ("fp32", "bf16_amp", "bf16_pure"):
                raise ValueError("FSDP runs support precision fp32, bf16_amp (MixedPrecisionPolicy) "
                                 "or bf16_pure")
            if self.optimizer != "adamw":
                raise ValueError("FSDP runs support optimizer=adamw only")
        if self.fsdp_reduce_every_micro and not self.parallel.startswith("fsdp"):
            raise ValueError("fsdp_reduce_every_micro needs parallel=fsdp_*")
        if self.precision == "bf16_master" and self.parallel != "none":
            raise ValueError("bf16_master is implemented for single-GPU runs only")
        if self.optimizer == "adamw8bit" and self.parallel not in ("none", "ddp"):
            raise ValueError("adamw8bit is supported with parallel=none or ddp only")
        if self.memory_fraction is not None and self.memory_cap_gb is not None:
            raise ValueError("set memory_fraction or memory_cap_gb, not both")
        if self.memory_cap_gb is not None and self.memory_cap_gb <= 0:
            raise ValueError("memory_cap_gb must be > 0")
        if self.probe_steps < 1:
            raise ValueError("probe_steps must be >= 1")
        if self.micro_batch < 1 or self.grad_accum < 1:
            raise ValueError("micro_batch and grad_accum must be >= 1")

    @property
    def is_distributed(self) -> bool:
        return self.parallel != "none"

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["betas"] = list(self.betas)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunConfig:
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        d = dict(d)
        if "betas" in d:
            d["betas"] = tuple(d["betas"])
        return cls(**d)

    @classmethod
    def from_json(cls, path: str | Path) -> RunConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))


def parse_overrides(pairs: list[str] | None) -> dict[str, Any]:
    """Parse ``key=value`` strings; values are parsed as YAML (so 4 -> int, true -> bool)."""
    import yaml

    out: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"override {pair!r} is not key=value")
        key, raw = pair.split("=", 1)
        out[key.strip()] = yaml.safe_load(raw)
    return out
