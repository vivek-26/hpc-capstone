"""Alpha-beta communication model for E5/E6 (lecture: MPI collectives).

Every collective of ``n`` bytes is modelled as ``t(n) = alpha + beta * n`` (alpha: latency, 1/beta:
algorithm bandwidth), fitted per collective and GPU count on this pod's ``common/comm_bench.py``
measurements (``hardware/<pod-type>/<pod-id>/comm_p<p>.json``). ``n`` follows comm_bench (and
nccl-tests): the full tensor for all_reduce, the gathered *output* for all_gather, the *input* for
reduce_scatter.

What each sharding mode sends per optimizer step (this project's implementation, BF16 AMP:
FP32 parameters / gradients, BF16 compute):

=============  ==========================================================================
ddp            all_reduce of the FP32 gradients (4 B/param), once per step (no_sync on earlier
               micro-batches), in DDP's ~25 MB buckets
zero1          the same all_reduce + every rank broadcasts its updated FP32 parameter shard
               after the step (ZeroRedundancyOptimizer, one broadcast per parameter); modelled
               as an all_gather of 4 B/param (same bytes on the bus, (p-1)/p of the buffer)
fsdp_full      per micro-batch: all_gather of the BF16 parameters in forward (every block + the
               root) and again in backward (blocks only: the root is not resharded after
               forward); reduce_scatter of FP32 gradients (4 B/param) on every micro-batch that
               synchronises: the last one, or all of them with ``fsdp_reduce_every_micro``
fsdp_grad_op   as fsdp_full without the backward all_gather (parameters stay unsharded fwd->bwd)
fsdp_offload   as fsdp_full; the CPU<->GPU copies of the sharded state are not modelled (PCIe,
               not NCCL)
=============  ==========================================================================

So without accumulation FSDP puts about the *same* bytes on the bus as DDP here (at most
2 + 2 + 4 = 8 B/param vs an all-reduce of 4 B/param, which moves 2x its buffer; on Pythia-1B 0.95x,
because the root's embeddings, 20% of the parameters, are not gathered again in backward): the
textbook "1.5x DDP" assumes one dtype throughout, and our gathers are BF16. With k accumulation
steps FSDP repeats its gathers on every micro-batch (up to 4k + 4 B/param vs DDP's 8): 2.3x DDP
on Pythia-1B at k = 4.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import ParamCounts

DDP_BUCKET_BYTES = 25 * 1024**2  # DistributedDataParallel bucket_cap_mb default
OPS = ("all_reduce", "all_gather", "reduce_scatter")
# all_reduce moves 2(p-1)/p of its buffer per rank, all_gather / reduce_scatter (p-1)/p
BUS_FACTOR = {"all_reduce": lambda p: 2 * (p - 1) / p, "all_gather": lambda p: (p - 1) / p,
              "reduce_scatter": lambda p: (p - 1) / p}


@dataclass
class AlphaBeta:
    op: str
    world: int
    alpha_s: float      # latency per call
    beta_s_per_b: float  # seconds per byte of buffer (1 / algorithm bandwidth)

    @property
    def algbw_gbps(self) -> float:
        return 1e-9 / self.beta_s_per_b if self.beta_s_per_b > 0 else float("inf")

    @property
    def busbw_gbps(self) -> float:
        return self.algbw_gbps * BUS_FACTOR[self.op](self.world)

    def time_s(self, nbytes: float, calls: int = 1) -> float:
        return calls * self.alpha_s + self.beta_s_per_b * nbytes


def fit(rows: list[dict], op: str, world: int) -> AlphaBeta | None:
    """Least-squares fit of t = alpha + beta*n over every message size, weighted by 1/t so small
    messages (alpha) and large ones (beta) count equally (relative error)."""
    pts = [(r["bytes"], r["time_us"] * 1e-6) for r in rows if r["op"] == op and r["time_us"] > 0]
    if len(pts) < 2:
        return None
    n, t = np.array(pts, dtype=float).T
    w = 1.0 / t
    beta, alpha = (float(v) for v in np.polyfit(n, t, 1, w=w))
    if alpha <= 0:  # negative intercept: take the smallest message's time as the latency
        alpha = float(t.min())
    return AlphaBeta(op, world, alpha, max(beta, 0.0))


def load_fits(path: str | Path) -> dict[str, AlphaBeta]:
    data = json.loads(Path(path).read_text())
    world = int(data["world"])
    out = {}
    for op in OPS:
        f = fit(data["rows"], op, world)
        if f:
            out[op] = f
    return out


def collectives(parallel: str, pc: ParamCounts, k: int, precision: str = "bf16_amp",
                reduce_every_micro: bool = False) -> list[tuple[str, float, int]]:
    """(op, total bytes, number of calls) per optimizer step for one rank."""
    P = float(pc.total)
    grad_b = 4.0 if precision in ("fp32", "bf16_amp", "fp16_amp") else 2.0
    gather_b = 4.0 if precision == "fp32" else 2.0
    layers = pc.n_layers * float(pc.per_layer)
    root = P - layers
    if parallel in ("ddp", "zero1"):
        buckets = max(1, math.ceil(grad_b * P / DDP_BUCKET_BYTES))
        out = [("all_reduce", grad_b * P, buckets)]
        if parallel == "zero1":
            # one broadcast per parameter tensor: 12 per GPT-NeoX block (2 LayerNorms, QKV, dense,
            # 2 MLP GEMMs: weight + bias each) + 4 root tensors (embed_in, final LN, embed_out)
            out.append(("all_gather", 4.0 * P, pc.n_layers * 12 + 4))
        return out
    if parallel.startswith("fsdp"):
        syncs = k if reduce_every_micro else 1
        out = [("all_gather", k * gather_b * (layers + root), k * (pc.n_layers + 1))]
        if parallel != "fsdp_grad_op":
            out.append(("all_gather", k * gather_b * layers, k * pc.n_layers))
        out.append(("reduce_scatter", syncs * grad_b * P, syncs * (pc.n_layers + 1)))
        return out
    return []


def predict_s(fits: dict[str, AlphaBeta], colls: list[tuple[str, float, int]]) -> float | None:
    """Communication time per step if nothing overlapped (sum of every collective)."""
    total = 0.0
    for op, nbytes, calls in colls:
        f = fits.get(op)
        if f is None:
            return None
        total += f.time_s(nbytes, calls)
    return total


def bus_bytes(colls: list[tuple[str, float, int]], world: int) -> float:
    """Bytes each rank actually sends per step (buffer bytes x the collective's bus factor)."""
    return sum(BUS_FACTOR[op](world) * nbytes for op, nbytes, _ in colls) if world > 1 else 0.0
