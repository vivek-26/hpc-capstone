"""Deterministic training batches.

Data is deliberately *not* a variable in this project: a pre-tokenized
``uint16`` memmap on the pod's local disk, read with random fixed-length windows.

Determinism matters for the correctness checks. Every sequence in the
*global* batch of optimizer step ``t`` has a global index ``j``, and its window offset depends
only on ``(seed, t, j)``. A rank's micro-batches are contiguous slices of the global batch, so:

* 4 micro-batches of 1 (grad accumulation) see exactly the same sequences as 1 batch of 4;
* 2 ranks x 2 sequences see exactly the same sequences as 1 rank x 4 sequences.

That makes gradient accumulation, DDP and FSDP directly comparable, step for step.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

SYNTHETIC = "synthetic"


def resolve_path(data: str) -> str:
    if data == "auto":
        return os.environ.get("HPC_DATA", SYNTHETIC)
    return data


class TokenBatches:
    def __init__(
        self,
        data: str,
        seq_len: int,
        micro_batch: int,
        grad_accum: int,
        world_size: int,
        rank: int,
        seed: int,
        vocab_size: int,
        device: torch.device,
    ):
        self.path = resolve_path(data)
        self.seq_len = seq_len
        self.micro_batch = micro_batch
        self.grad_accum = grad_accum
        self.world_size = world_size
        self.rank = rank
        self.seed = seed
        self.vocab_size = vocab_size
        self.device = device
        if self.path == SYNTHETIC:
            self.tokens = None
            self.n_tokens = 0
        else:
            if not Path(self.path).exists():
                raise FileNotFoundError(
                    f"token file {self.path} not found; run common/prepare_data.py or use data=synthetic"
                )
            self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
            self.n_tokens = len(self.tokens)
            if self.n_tokens <= seq_len + 1:
                raise ValueError("token file shorter than one sequence")
        pin = device.type == "cuda"
        self._host = torch.empty((micro_batch, seq_len), dtype=torch.long, pin_memory=pin)

    @property
    def global_batch_seqs(self) -> int:
        return self.micro_batch * self.grad_accum * self.world_size

    @property
    def tokens_per_step(self) -> int:
        return self.global_batch_seqs * self.seq_len

    def _sequence(self, step: int, j: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, step, j])
        if self.tokens is None:
            return rng.integers(0, self.vocab_size, size=self.seq_len, dtype=np.int64)
        start = int(rng.integers(0, self.n_tokens - self.seq_len - 1))
        return np.asarray(self.tokens[start : start + self.seq_len], dtype=np.int64)

    def global_indices(self, micro: int) -> list[int]:
        """Global sequence indices of this rank's micro-batch ``micro``."""
        base = self.rank * self.micro_batch * self.grad_accum + micro * self.micro_batch
        return list(range(base, base + self.micro_batch))

    def get(self, step: int, micro: int) -> torch.Tensor:
        """Input ids for (optimizer step, micro-step) on this rank, already on the device."""
        rows = [self._sequence(step, j) for j in self.global_indices(micro)]
        self._host.copy_(torch.from_numpy(np.stack(rows)))
        return self._host.to(self.device, non_blocking=True)
