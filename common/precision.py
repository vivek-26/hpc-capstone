"""Precision modes, autocast, gradient scaling and optimizers.

Precision modes (bytes per parameter for weights / grads / optimizer state, before sharding):

=============  ==================================================  ===========================
mode           what it does                                        model state (B/param)
=============  ==================================================  ===========================
fp32           everything FP32 (TF32 matmuls only if allow_tf32)   4 + 4 + 8 = 16
fp16_amp       FP32 weights, autocast FP16 compute, GradScaler     4 + 4 + 8 = 16 (+2 cast cache)
bf16_amp       FP32 weights, autocast BF16 compute                 4 + 4 + 8 = 16 (+2 cast cache)
bf16_master    BF16 weights/grads + FP32 master copy + FP32 Adam   2 + 2 + 4 + 8 = 16
               (the lecture's "mixed-precision Adam" table)        (+4 transient FP32 grads)
bf16_pure      BF16 weights, grads and Adam state                  2 + 2 + 4 = 8
=============  ==================================================  ===========================

Note the key insight for the report: AMP does **not** shrink model state; it shrinks
activations and buys Tensor Core throughput. Only bf16_pure (numerically risky), 8-bit Adam
or sharding reduce model state.

Under FSDP, ``bf16_amp`` uses ``MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)``
(FP32 sharded master weights, BF16 all-gathers) *and* autocast, so per-op precision rules match
the single-GPU ``bf16_amp`` runs.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable

import torch

from .config import RunConfig


def param_dtype(cfg: RunConfig) -> torch.dtype:
    return torch.bfloat16 if cfg.precision in ("bf16_master", "bf16_pure") else torch.float32


def compute_dtype(cfg: RunConfig) -> torch.dtype:
    return {
        "fp32": torch.float32,
        "fp16_amp": torch.float16,
        "bf16_amp": torch.bfloat16,
        "bf16_master": torch.bfloat16,
        "bf16_pure": torch.bfloat16,
    }[cfg.precision]


def autocast(cfg: RunConfig, device: torch.device):
    if cfg.precision in ("fp16_amp", "bf16_amp"):
        return torch.autocast(device_type=device.type, dtype=compute_dtype(cfg))
    return contextlib.nullcontext()


def grad_scaler(cfg: RunConfig, device: torch.device):
    if cfg.precision == "fp16_amp":
        return torch.amp.GradScaler(device.type)
    return None


def configure_matmul(cfg: RunConfig) -> None:
    allow = cfg.allow_tf32 if cfg.precision == "fp32" else True
    torch.backends.cuda.matmul.allow_tf32 = allow
    torch.backends.cudnn.allow_tf32 = allow


# ----------------------------------------------------------------------------------------------
# Optimizers
# ----------------------------------------------------------------------------------------------
def optimizer_factory(cfg: RunConfig, device: torch.device) -> tuple[type, dict]:
    """(optimizer class, kwargs) so ZeroRedundancyOptimizer can construct it too."""
    kwargs = {"lr": cfg.lr, "betas": tuple(cfg.betas), "eps": cfg.eps, "weight_decay": cfg.weight_decay}
    if cfg.optimizer == "adamw8bit":
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit, kwargs
    if cfg.fused_adam and device.type == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW, kwargs


class MasterWeightsOptimizer:
    """BF16 model weights with an FP32 master copy updated by an inner optimizer.

    Gradients are converted to FP32 one parameter at a time (and the BF16 grad freed), so at
    the optimizer step the footprint is 2 (bf16 W) + 4 (fp32 master) + 4 (fp32 grads)
    + 8 (Adam) = 18 B/param, falling back to 16 between steps. Fused implementations
    (apex, DeepSpeed) avoid the transient FP32 gradient; we report it rather than hide it.
    """

    def __init__(self, params: Iterable[torch.nn.Parameter], make: Callable[[list], torch.optim.Optimizer]):
        self.model_params = [p for p in params if p.requires_grad]
        self.master = [p.detach().float().clone().requires_grad_(True) for p in self.model_params]
        self.inner = make(self.master)

    @property
    def state(self):
        return self.inner.state

    @property
    def param_groups(self):
        return self.inner.param_groups

    @torch.no_grad()
    def step(self) -> None:
        for p, m in zip(self.model_params, self.master):
            if p.grad is None:
                m.grad = None
                continue
            m.grad = p.grad.float()
            p.grad = None
        self.inner.step()
        for p, m in zip(self.model_params, self.master):
            p.copy_(m)
            m.grad = None

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.model_params:
            p.grad = None

    def extra_state_tensors(self) -> list[torch.Tensor]:
        return list(self.master)
