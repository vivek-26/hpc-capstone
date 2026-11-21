"""Memory accounting, FLOP counting and MFU / HFU."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .model import ParamCounts

GB = 1e9

# Dense peak TFLOP/s from vendor datasheets, at the precision you train in (never the sparse
# number). RTX 4090: FP16/BF16 tensor with FP32 accumulate. Cite these in the report.
DATASHEET_TFLOPS = {
    "RTX 4090": {"bf16": 165.2, "fp16": 165.2, "tf32": 82.6, "fp32": 82.6},
    "A100": {"bf16": 312.0, "fp16": 312.0, "tf32": 156.0, "fp32": 19.5},
    "H100": {"bf16": 989.0, "fp16": 989.0, "tf32": 494.0, "fp32": 67.0},
}
# Datasheet memory bandwidth (GB/s): RTX 4090 GDDR6X, A100 80GB SXM HBM2e, H100 SXM HBM3.
# The roofline uses the calibrated copy bandwidth (common/calibrate.py) first; these are references.
DATASHEET_HBM_GBPS = {"RTX 4090": 1008.0, "A100": 2039.0, "H100": 3350.0}


def precision_key(prec: str, allow_tf32: bool) -> str:
    if prec == "fp32":
        return "tf32" if allow_tf32 else "fp32"
    return "fp16" if prec == "fp16_amp" else "bf16"


def datasheet_peak(gpu_name: str | None, key: str) -> float | None:
    if not gpu_name:
        return None
    for family, table in DATASHEET_TFLOPS.items():
        if family in gpu_name:
            return table[key]
    return None


def calibrated_peak(key: str) -> float | None:
    """Achieved matmul TFLOP/s measured on *this* pod by common/calibrate.py."""
    path = os.environ.get("HPC_CALIBRATION")
    if not path or not Path(path).exists():
        return None
    data = json.loads(Path(path).read_text())
    return data.get("matmul_tflops", {}).get(key)


# ----------------------------------------------------------------------------------------------
# FLOPs
# ----------------------------------------------------------------------------------------------
def model_flops_per_token(pc: ParamCounts, seq_len: int) -> float:
    """Training FLOPs per token: 6N for the matmul parameters + 12·L·h·s for attention scores
    (PaLM, Chowdhery et al. 2022, appendix B). The input-embedding lookup does no matmul."""
    return 6.0 * pc.non_embedding + 12.0 * pc.n_layers * pc.hidden * seq_len


def hardware_flops_per_token(pc: ParamCounts, seq_len: int, ckpt_layers: int, ckpt_attn: int) -> float:
    """Model FLOPs plus the forward work that activation checkpointing actually recomputes.

    The textbook figure is one extra forward per checkpointed layer, 2·(layer params) + 4·h·s,
    so full checkpointing moves 6N -> ~8N (lecture). PyTorch's non-reentrant checkpoint stops
    recomputing early, though: it reruns the region only until the last tensor that backward
    needs has been rebuilt, so an op whose *output* nothing saved is skipped. In a GPT-NeoX block
    (parallel residual) that is the final GEMM of each branch that is not followed by more
    recomputed work: E2's profiles (Pythia-1B) show the MLP down-projection
    (``dense_4h_to_h``) never recomputed under ``full``/``every_k``, and under ``attn`` only the
    QKV projection and attention itself are recomputed (not the output projection ``dense``).
    Executed extra FLOPs per token:
      full / every_k layer: 2·(layer params − dense_4h_to_h params) + 4·h·s
      attention only:       2·(query_key_value params) + 4·h·s
    """
    h, i = pc.hidden, pc.intermediate
    mlp_out = i * h + h                 # dense_4h_to_h weight + bias (not recomputed)
    qkv = 3 * h * h + 3 * h             # query_key_value weight + bias
    scores = 4.0 * h * seq_len
    extra = ckpt_layers * (2.0 * (pc.per_layer - mlp_out) + scores)
    extra += ckpt_attn * (2.0 * qkv + scores)
    return model_flops_per_token(pc, seq_len) + extra


# ----------------------------------------------------------------------------------------------
# Memory accounting
# ----------------------------------------------------------------------------------------------
def _local(t: torch.Tensor) -> torch.Tensor:
    from torch.distributed.tensor import DTensor

    return t.to_local() if isinstance(t, DTensor) else t


def tensor_bytes_by_device(tensors) -> dict[str, int]:
    # Count each tensor's own elements. Deduplicating by storage would be wrong: DDP
    # (gradient_as_bucket_view) and FSDP keep many gradients as views into one shared buffer.
    out: dict[str, int] = {}
    seen: set[int] = set()
    keep: list[torch.Tensor] = []  # keep originals alive so id() values stay unique
    for t in tensors:
        if t is None or not isinstance(t, torch.Tensor):
            continue
        if id(t) in seen:
            continue
        seen.add(id(t))
        keep.append(t)
        t = _local(t)
        dev = t.device.type
        out[dev] = out.get(dev, 0) + t.numel() * t.element_size()
    return out


def optimizer_state_tensors(optimizer) -> list[torch.Tensor]:
    inner = getattr(optimizer, "optim", None)  # ZeroRedundancyOptimizer keeps the local shard here
    opt = inner if inner is not None else optimizer
    tensors: list[torch.Tensor] = []
    for state in opt.state.values():
        for v in state.values():
            if isinstance(v, torch.Tensor):
                tensors.append(v)
    if hasattr(optimizer, "extra_state_tensors"):  # FP32 master weights
        tensors.extend(optimizer.extra_state_tensors())
    return tensors


def model_state_bytes(model: nn.Module, optimizer) -> dict[str, Any]:
    params = tensor_bytes_by_device(model.parameters())
    grads = tensor_bytes_by_device(p.grad for p in model.parameters())
    opt = tensor_bytes_by_device(optimizer_state_tensors(optimizer))
    return {"params": params, "grads": grads, "optimizer": opt}


@dataclass
class MemoryTracker:
    """Peak allocated memory, overall and per phase (forward / backward / optimizer)."""

    device: torch.device
    enabled: bool = field(init=False)
    run_peak: int = 0
    phases: dict[str, dict[str, int]] = field(default_factory=dict)
    _current: str | None = None

    def __post_init__(self) -> None:
        self.enabled = self.device.type == "cuda"

    def allocated(self) -> int:
        return torch.cuda.memory_allocated(self.device) if self.enabled else 0

    def _fold_peak(self) -> None:
        if self.enabled:
            self.run_peak = max(self.run_peak, torch.cuda.max_memory_allocated(self.device))

    def begin(self, phase: str) -> None:
        if not self.enabled:
            return
        self._fold_peak()
        torch.cuda.reset_peak_memory_stats(self.device)
        self.phases[phase] = {"start": self.allocated()}
        self._current = phase

    def end(self) -> None:
        if not self.enabled or self._current is None:
            return
        p = self.phases[self._current]
        p["end"] = self.allocated()
        p["peak"] = torch.cuda.max_memory_allocated(self.device)
        self._fold_peak()
        self._current = None

    def summary(self) -> dict[str, Any]:
        if not self.enabled:
            return {}
        self._fold_peak()
        free, total = torch.cuda.mem_get_info(self.device)
        return {
            "peak_allocated_gb": self.run_peak / GB,
            "peak_reserved_gb": torch.cuda.max_memory_reserved(self.device) / GB,
            # Device-level view (includes CUDA context, NCCL buffers and allocator cache):
            "device_used_gb": (total - free) / GB,
            "device_total_gb": total / GB,
            "phases_gb": {k: {kk: vv / GB for kk, vv in v.items()} for k, v in self.phases.items()},
        }
