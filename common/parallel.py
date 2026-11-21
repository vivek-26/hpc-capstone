"""Distributed setup and the sharding ladder.

=============  ==========================================================  ========================
parallel       implementation                                              ZeRO equivalent
=============  ==========================================================  ========================
none           single process                                              -
ddp            DistributedDataParallel (gradient_as_bucket_view=True)       replicated (baseline)
zero1          DDP + torch.distributed.optim.ZeroRedundancyOptimizer       ZeRO-1 (optimizer state)
fsdp_grad_op   FSDP2 fully_shard(reshard_after_forward=False)               ~ZeRO-2 (params stay
                                                                           unsharded fwd->bwd)
fsdp_full      FSDP2 fully_shard(reshard_after_forward=True)                ZeRO-3
fsdp_offload   FSDP2 fully_shard + CPUOffloadPolicy(pin_memory=True)        ZeRO-3 + offload
=============  ==========================================================  ========================

``fsdp_offload`` runs with a process group that has a CPU backend as well
(``cuda:nccl,cpu:gloo``, as torchtitan does): with CPU offload the sharded gradients live on the
CPU, and the gradient-norm reduction (``record_grad_norm``, the correctness runs) is a collective
on CPU tensors, which an NCCL-only group cannot run.

FSDP has no fused AdamW here (``fused`` is dropped): every FSDP run uses foreach AdamW, whose
step temporary is sharded (/N) like the optimizer state. The ``ddp_fused`` rows in E5 separate
that temporary from the saving due to sharding itself.

``gradient_as_bucket_view=True`` stops DDP from keeping a second copy of every gradient in its
communication buckets (otherwise DDP costs +4 B/param on top of the model state).
"""

from __future__ import annotations

import contextlib
import datetime
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn

from . import model as model_lib
from . import precision
from .config import RunConfig


@dataclass
class DistInfo:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    local_world_size: int = 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def pick_device(cfg: RunConfig, local_rank: int) -> torch.device:
    if cfg.device == "cpu" or (cfg.device == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


def backend_for(cfg: RunConfig, device: torch.device) -> str:
    """Process-group backend. CPU offload adds gloo for CPU tensors (see module docstring)."""
    if device.type != "cuda":
        return "gloo"
    return "cuda:nccl,cpu:gloo" if cfg.parallel == "fsdp_offload" else "nccl"


def init_distributed(cfg: RunConfig) -> tuple[DistInfo, torch.device]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    info = DistInfo(
        rank=int(os.environ.get("RANK", "0")),
        world_size=world,
        local_rank=int(os.environ.get("LOCAL_RANK", "0")),
        local_world_size=int(os.environ.get("LOCAL_WORLD_SIZE", str(world))),
    )
    device = pick_device(cfg, info.local_rank)
    if cfg.is_distributed:
        backend = backend_for(cfg, device)
        kwargs = {}
        if device.type == "cuda":
            kwargs["device_id"] = device
        dist.init_process_group(
            backend=backend, timeout=datetime.timedelta(seconds=cfg.dist_timeout_s), **kwargs
        )
    elif world > 1:
        raise ValueError("launched with torchrun but parallel=none")
    return info, device


def shutdown() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model


def build(cfg: RunConfig, info: DistInfo, device: torch.device):
    """Build model + optimizer for the configured parallel mode.

    Returns (model, optimizer, extra) where extra carries checkpointing info and flags.
    """
    model = model_lib.build_meta(cfg.model, cfg.attention, precision.param_dtype(cfg))
    extra = model_lib.apply_checkpointing(model, cfg.checkpointing, cfg.ckpt_every)
    opt_cls, opt_kwargs = precision.optimizer_factory(cfg, device)

    if cfg.parallel.startswith("fsdp"):
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import (
            CPUOffloadPolicy,
            MixedPrecisionPolicy,
            OffloadPolicy,
            fully_shard,
        )

        mesh = init_device_mesh(device.type, (info.world_size,))
        if cfg.precision == "bf16_amp":
            mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        else:
            mp = MixedPrecisionPolicy()
        offload = cfg.parallel == "fsdp_offload"
        off_policy = CPUOffloadPolicy(pin_memory=device.type == "cuda") if offload else OffloadPolicy()
        reshard = cfg.parallel != "fsdp_grad_op"
        for block in model_lib.layers(model):
            fully_shard(block, mesh=mesh, reshard_after_forward=reshard, mp_policy=mp,
                        offload_policy=off_policy)
        fully_shard(model, mesh=mesh, reshard_after_forward=reshard, mp_policy=mp,
                    offload_policy=off_policy)
        param_device = torch.device("cpu") if offload else device
        model_lib.materialize(model, param_device, device, cfg.seed)
        opt_kwargs.pop("fused", None)
        optimizer = opt_cls(model.parameters(), **opt_kwargs)
        return model, optimizer, extra

    model_lib.materialize(model, device, device, cfg.seed)

    if cfg.parallel in ("ddp", "zero1"):
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            gradient_as_bucket_view=True,
        )
    if cfg.parallel == "zero1":
        from torch.distributed.optim import ZeroRedundancyOptimizer

        optimizer = ZeroRedundancyOptimizer(model.parameters(), optimizer_class=opt_cls, **opt_kwargs)
    elif cfg.precision == "bf16_master":
        optimizer = precision.MasterWeightsOptimizer(
            model.parameters(), lambda ps: opt_cls(ps, **opt_kwargs)
        )
    else:
        optimizer = opt_cls(model.parameters(), **opt_kwargs)
    return model, optimizer, extra


def grad_sync(model: nn.Module, cfg: RunConfig, last_micro: bool):
    """Skip gradient communication on all but the last micro-batch (lecture Week 5g p.86).

    FSDP with ``fsdp_reduce_every_micro`` reduce-scatters after every micro-batch instead: more
    communication, but gradients stay sharded between micro-batches (see common/memory_model.py)."""
    if cfg.parallel in ("ddp", "zero1") and not last_micro:
        return model.no_sync()
    if cfg.parallel.startswith("fsdp"):
        model.set_requires_gradient_sync(last_micro or cfg.fsdp_reduce_every_micro)
    return contextlib.nullcontext()
