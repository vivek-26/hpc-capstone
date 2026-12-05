#import "../template.typ": *

= Approaches Attempted <sec:approaches>

The techniques studied are mixed precision @micikevicius2018mixed, activation checkpointing
@chen2016sublinear @korthikanti2022reducing, gradient accumulation, fused and 8-bit
@dettmers2022eightbit AdamW, ZeRO @rajbhandari2020zero and FSDP @zhao2023fsdp sharding, and CPU
offload @ren2021zerooffload. Experiments E1–E3 each add one technique to the baseline, E4 combines them
on one GPU, and E5–E7 add sharding across GPUs (@tab:experiments). Every technique is a configuration
switch of the same harness, so any two runs differ only in the switches they set.

#figure(
  caption: caption-for([The eight experiments. Runs counts the measured configurations (profiles and searches excluded).], [The eight experiments]),
  table(
    columns: (auto, 1fr, 1.3fr, auto),
    table.header[exp.][technique][question][hardware],
    [E0], [none (FP32 + AdamW)], [Where does memory go, and where is the wall?], [1× RTX 4090],
    [E1], [mixed precision (5 modes)], [Memory and speed of each precision; numerical drift], [1× RTX 4090],
    [E2], [activation checkpointing (4 policies)], [Memory saved against recompute cost; largest micro-batch], [1× RTX 4090],
    [E3], [gradient accumulation], [What accumulation costs in memory and gains in speed at a fixed global batch], [1× RTX 4090],
    [E4], [combinations, fused and 8-bit AdamW], [Largest model on one GPU; memory–throughput frontier], [1× RTX 4090],
    [E5], [DDP, ZeRO-1, FSDP, CPU offload], [Memory per GPU against the formulas; strong and weak scaling], [4× RTX 4090, PCIe],
    [E6], [E5 repeated on NVLink], [What the interconnect changes], [4× A100, NVLink],
    [E7], [everything combined], [Largest model on 1, 2 and 4 GPUs], [4× A100, NVLink],
  ),
) <tab:experiments>

@tab:state-bytes summarises how each technique changes the bytes stored per parameter, which is the
first-order effect the memory model starts from.

#figure(
  caption: caption-for([Model state in bytes per parameter by precision mode and optimizer (one GPU), and per GPU by
    sharding mode at $p$ GPUs (`common/precision.py`, `common/parallel.py`). The foreach AdamW step adds a
    temporary on top (4 B/param on FP32 parameters). ZeRO-1 is $8 + 8 \/ p$ here because AMP keeps FP32 weights
    and gradients; the ZeRO paper's #box[$4 + 12 \/ p$] assumes 16-bit weights and gradients.], [Model state per parameter by technique]),
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, right),
    table.header[configuration][stored per parameter][bytes / param],
    [FP32, AMP (FP16 or BF16)], [FP32 weights 4 + FP32 gradients 4 + Adam moments 8], [16],
    [BF16 + FP32 master], [BF16 weights 2 + BF16 gradients 2 + FP32 master 4 + Adam 8], [16],
    [pure BF16], [BF16 weights 2 + BF16 gradients 2 + BF16 Adam 4], [8],
    [8-bit AdamW], [Adam moments in 8 bits with block scales (2.03 instead of 8)], [≈ 10 (FP32)],
    [DDP], [everything replicated on every GPU], [16],
    [ZeRO-1], [Adam state sharded; FP32 weights and gradients replicated], [$8 + 8 \/ p$],
    [FSDP full (ZeRO-3)], [weights, gradients and optimizer state sharded], [$16 \/ p$],
    [FSDP + CPU offload], [sharded state kept in host memory; GPU holds working copies], [≈ 0 (on the GPU)],
  ),
) <tab:state-bytes>

== Mixed precision (E1) <sec:a-precision>

*Technique.* Five precision modes (`common/precision.py`): FP32, FP32 with TF32 matrix multiplies,
FP16 automatic mixed precision (AMP) with loss scaling, BF16 AMP, BF16 weights with an FP32 master copy
(the "mixed-precision Adam" arrangement taught in the course @course-week2), and pure BF16, where weights,
gradients and Adam state are all BF16. AMP keeps FP32 weights and casts to 16 bits per operation with
`torch.autocast`; FP16 needs a gradient scaler because of its narrow range, BF16 does not.

*Prediction.* AMP does not shrink model state (still 16 B/param); it shrinks activations and uses Tensor
Cores. End-to-end speed-up below 2× because LayerNorm, softmax, the optimizer and kernel launches are
memory-bound or latency-bound. Pure BF16 halves model state but may drift numerically. Pythia-410M and
1B, micro-batch 1; correctness on Pythia-160M over 200 steps, and drift over 1,000 steps.

== Activation checkpointing (E2) <sec:a-checkpointing>

*Technique.* Activations of checkpointed blocks are not stored during the forward pass and are recomputed
during backward. Four policies, implemented with PyTorch's non-reentrant `checkpoint_wrapper`
(`common/model.py`): none; attention only (`attn`); every second or fourth block (`every2`, `every4`);
and every block (`full`). Pythia-1B, BF16 AMP, micro-batch 1 to 6, with a search for the largest
micro-batch that fits.

*Prediction* (`E2_checkpointing/README.md` §2). At micro-batch 1–2 checkpointing saves nothing at the
peak, because the optimizer step (16.2 GB of state plus the 4.05 GB AdamW temporary) is higher than the
forward/backward peak it lowers. It pays off from micro-batch 3, where full checkpointing keeps the peak
8 GB lower at micro-batch 4. The largest micro-batch rises from 2 (none) to 3 (selective) and 6 (full),
where the logits (1.44 GB per sequence, which checkpointing cannot remove) become the limit. Full
checkpointing adds about one forward pass: 25–33% slower per token.

== Gradient accumulation (E3) <sec:a-accumulation>

*Technique.* A fixed global batch of 24 sequences is reached by $k$ micro-batches of $b$ sequences
($k b = 24$, $b in {1, 2, 3, 4, 6}$), summing gradients between optimizer steps. Pythia-1B, BF16 AMP,
with no checkpointing and with full checkpointing. A control set without accumulation (global batch =
micro-batch) runs on the same pod.

*Prediction.* Accumulation keeps the FP32 gradient (4 B/param, 4.05 GB on 1B) alive under every
micro-batch after the first, so the largest micro-batch *drops* (full checkpointing 6 → 4, none 2 → 1).
For speed, a step-time model $T = k dot t_"fb" (b) + (k - 1) dot t_"add" + t_"opt"$ predicted that no
checkpointing at micro-batch 1 would be fastest, because most of E2's gain from a larger micro-batch was
the optimizer step being amortised, which accumulation also does.

== Combining techniques on one GPU (E4) <sec:a-composition>

*Technique.* Twelve combinations of precision (FP32, AMP, BF16 + master, pure BF16), checkpointing (none,
full) and AdamW implementation: foreach (default), fused (one kernel per parameter group, no full-size
temporary) and 8-bit AdamW from bitsandbytes @dettmers2022eightbit. Each combination runs on the Pythia
ladder (1B, 1.4B, 2.8B, 6.9B) up to and including its first predicted out-of-memory size, so every
boundary is measured on both sides by full runs. Throughput is measured at a realistic global batch of
24 by accumulation, and numerical quality over 500 steps on Pythia-160M. Every run uses the allocator's
`expandable_segments` setting so that out-of-memory boundaries reflect memory, not fragmentation
(@sec:challenges).

*Prediction.* The largest model rises from 1B to 2.8B (pure BF16 with fused or 8-bit AdamW); with FP32
master weights, to 1.4B through fused AdamW alone; 6.9B fits nothing. Fused AdamW: +30% throughput without
accumulation, but only +1.5% with it.

== Sharding across GPUs (E5) <sec:a-sharding>

*Technique* (`common/parallel.py`). Data parallelism with DDP (gradients bucketed and all-reduced during
backward); ZeRO-1 (DDP with PyTorch's `ZeroRedundancyOptimizer`, optimizer state sharded); FSDP2 in two
modes, `grad-op` (parameters stay gathered from forward to backward, close to ZeRO-2) and `full`
(parameters re-sharded after forward, ZeRO-3); and FSDP full with CPU offload of the sharded state. FSDP
gathers parameters in BF16 and reduce-scatters gradients in FP32. Run at $p = 1, 2, 4$ on four RTX 4090s.

*Design of the scaling study* (following the course's checklist @course-week5). Pythia-1B, BF16 AMP, full
checkpointing, micro-batch 1 per GPU. *Strong scaling:* global batch fixed at 8 sequences ($k = 8 \/ p$).
*Weak scaling:* 4 micro-batches per GPU ($k = 4$), so the global batch grows with $p$. Three repeats of
every point, median reported. Collective bandwidth and latency are measured on the pod first
(`common/comm_bench.py`) and fitted with the α-β model $T = alpha + n \/ beta$ taught in the course
@course-week4 @course-week5, which then predicts each mode's communication time per step
(`common/comm_model.py`).

*Prediction.* Model state per GPU follows @tab:state-bytes: DDP cannot train 1.4B on 24 GB; every sharded
mode can. On host-routed PCIe, 1B training would be communication-bound, with strong-scaling efficiency
at $p = 4$ of 0.37–0.64 for DDP and 0.32–0.46 for FSDP full, computed with an assumed bandwidth
of 12 GB/s before the pod was measured.

== Interconnect: PCIe against NVLink (E6) <sec:a-interconnect>

*Technique.* No new technique: E6 re-runs E5's 104 configurations, run for run, on four A100 SXM GPUs
connected by NVLink, with each process capped at an RTX 4090's 24.6 GB of allocator memory
(@sec:hw-variation). A test checks that every E6 configuration equals its E5 counterpart apart from the
cap. Memory should therefore match E5 exactly, and any change in speed comes from the interconnect and
the GPU.

*Prediction.* Strong-scaling efficiency at $p = 4$ rises from E5's 0.03–0.06 to about 0.8–1.0; the mode
ranking flips (FSDP at least as fast as DDP, because it shards the AdamW step that DDP repeats on every
GPU); exposed communication about 3–10% of the step.

== Largest trainable model (E7) <sec:a-maxmodel>

*Technique.* Everything combined on the A100 pod under the same 24.6 GB cap: each sharding mode at
$p = 4$, FSDP full at $p = 1, 2, 4$ in BF16 AMP and in pure BF16, and CPU offload up to Pythia-12B (the
largest Pythia) at $p = 1$ and $p = 4$. Each configuration runs its largest predicted-fitting size and
its first predicted out-of-memory size. Host memory is measured for the offload runs.

*Prediction.* At $p = 4$: DDP 1B, ZeRO-1 1.4B, FSDP 2.8B, FSDP + pure BF16 6.9B without offload, and
12B with offload; the largest FSDP model doubles with $p$.

== Approaches that did not pay off <sec:a-negative>

Several approaches were tried and did not deliver what was expected. They are reported with the
evidence because they explain the boundaries of the successful ones:

- *Checkpointing at micro-batch 1* saved no peak memory: the optimizer step sets the peak (@sec:p-checkpointing).
- *Attention-only checkpointing* was not cheaper per gigabyte saved than checkpointing whole blocks, because
  FlashAttention already avoids storing the large attention-score tensor it is meant to remove.
- *Fused AdamW under gradient accumulation* gained 1.3% in speed and lost its memory advantage
  (@sec:p-composition).
- *Multi-GPU training on PCIe RTX 4090s* was slower than one GPU in every configuration (@sec:p-sharding).
- *CPU offload* trained the largest models but was 12 times slower than sharding without offload (@sec:p-maxmodel).
- *Setting the allocator option through the documented environment variable* had no effect on PyTorch 2.9.1
  (@sec:challenges).
