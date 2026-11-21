"""Collective bandwidth benchmark through torch.distributed (the same NCCL that training uses).

    torchrun --nproc_per_node 2 -m common.comm_bench --out hardware/2xRTX4090/<pod-id>/comm.json

Measures all_reduce, all_gather and reduce_scatter across message sizes and reports, like
nccl-tests, the *algorithm bandwidth* (bytes / time) and the *bus bandwidth*:

* all_reduce:            busbw = algbw * 2(p-1)/p
* all_gather / reduce_scatter: busbw = algbw * (p-1)/p

Small messages give the latency term (alpha) and large ones the bandwidth term (beta) of the
alpha-beta model (lectures: MPI collectives, Week 5g). These feed the E5/E6 predictions of
DDP (all-reduce) vs FSDP (all-gather + reduce-scatter) communication time.

Using torch.distributed rather than a separately built nccl-tests binary guarantees the
benchmark exercises the exact NCCL version bundled with PyTorch (2.27.5 on our image).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist


def bench(op: str, nbytes: int, world: int, device: torch.device, iters: int, warmup: int = 5) -> float:
    numel = max(world, nbytes // 2) // world * world  # bf16 elements, divisible by world
    if op == "all_reduce":
        x = torch.ones(numel, dtype=torch.bfloat16, device=device)
        fn = lambda: dist.all_reduce(x)
    elif op == "all_gather":
        x = torch.ones(numel // world, dtype=torch.bfloat16, device=device)
        out = torch.empty(numel, dtype=torch.bfloat16, device=device)
        fn = lambda: dist.all_gather_into_tensor(out, x)
    else:
        x = torch.ones(numel, dtype=torch.bfloat16, device=device)
        out = torch.empty(numel // world, dtype=torch.bfloat16, device=device)
        fn = lambda: dist.reduce_scatter_tensor(out, x)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    dist.barrier()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize(device)
    return (time.perf_counter() - t) / iters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-bytes", type=int, default=8 * 1024)
    parser.add_argument("--max-bytes", type=int, default=1024**3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    local = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    factors = {"all_reduce": 2 * (world - 1) / world, "all_gather": (world - 1) / world,
               "reduce_scatter": (world - 1) / world}
    rows = []
    size = args.min_bytes
    while size <= args.max_bytes:
        for op, factor in factors.items():
            iters = args.iters if size >= 1 << 20 else args.iters * 5
            t = bench(op, size, world, device, iters)
            algbw = size / t / 1e9
            rows.append({"op": op, "bytes": size, "time_us": t * 1e6, "algbw_gbps": algbw,
                         "busbw_gbps": algbw * factor})
            if rank == 0:
                print(f"{op:15s} {size:>12d} B  {t * 1e6:10.1f} us  algbw {algbw:7.2f}  "
                      f"busbw {algbw * factor:7.2f} GB/s")
        size *= 4
    if rank == 0:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"world": world, "nccl": ".".join(map(str, torch.cuda.nccl.version())),
                                   "gpu": torch.cuda.get_device_name(device), "rows": rows}, indent=1))
        print(f"-> {out}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
