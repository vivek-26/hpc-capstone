#import "../template.typ": *

= Starting Point / Baseline <sec:baseline>

== Workload <sec:workload>

*Models.* The Pythia suite @biderman2023pythia provides one decoder-only transformer architecture at
many sizes, so model size can be varied without changing anything else (@tab:models). Models are
randomly initialised: memory and step time do not depend on the weights' values, and skipping the
checkpoint download saves paid GPU time. Each parameter is filled from its own generator seeded by the
parameter's name, so one GPU, DDP and every sharded mode start from bit-identical weights, which the
correctness checks rely on (`common/model.py`).

#figure(
  caption: caption-for([Pythia sizes used. Parameter counts are those counted by the harness in every result file.], [Pythia model sizes]),
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    table.header[model][parameters][layers][hidden][heads][head dim][vocabulary],
    [Pythia-160M], [0.162 B], [12], [768], [12], [64], [50,304],
    [Pythia-410M], [0.405 B], [24], [1,024], [16], [64], [50,304],
    [Pythia-1B], [1.012 B], [16], [2,048], [8], [256], [50,304],
    [Pythia-1.4B], [1.415 B], [24], [2,048], [16], [128], [50,304],
    [Pythia-2.8B], [2.775 B], [32], [2,560], [32], [80], [50,304],
    [Pythia-6.9B], [6.857 B], [32], [4,096], [32], [128], [50,432],
    [Pythia-12B], [11.846 B], [36], [5,120], [40], [128], [50,688],
  ),
) <tab:models>

*Data.* 50 M tokens of WikiText-103 @merity2017wikitext, tokenised once with the Pythia tokenizer
into a flat `uint16` memory-mapped file (`common/prepare_data.py`). Batches are read in a fixed order,
so every compared run sees the same tokens. Every sequence is 2,048 tokens long, with no padding or
packing.

*Training loop.* Written for the project (`common/train.py`) rather than taken from a framework, so
that every technique is a configuration switch and every measurement is made the same way. Attention
uses PyTorch's scaled-dot-product attention (SDPA) in causal mode without a materialised mask, which
lets it select FlashAttention @dao2022flashattention in 16-bit precision (@sec:challenges explains why
this needed a fix).

== Baseline configuration <sec:baseline-config>

The baseline (experiment E0) is the configuration a newcomer would write first: FP32 weights,
PyTorch's AdamW in its default (foreach) implementation, no checkpointing, no accumulation, one GPU
(@tab:baseline-config). It ran on one RTX 4090 with 24 GB, pod `d55fcxr8rggur9` (@sec:pods).

#figure(
  caption: caption-for([Baseline (E0) settings, from `E0_baseline/configs/ladder.yaml` and `common/config.py`.], [Baseline settings (E0)]),
  table(
    columns: (auto, 1fr),
    table.header[setting][value],
    [precision], [FP32 weights, gradients and optimizer state; TF32 off],
    [optimizer], [AdamW, foreach implementation (PyTorch default), lr $3 times 10^(-4)$, $beta = (0.9, 0.95)$],
    [sequence length, micro-batch], [2,048 tokens, 1 sequence],
    [checkpointing, accumulation], [none, none],
    [run length], [10 warm-up steps, then 30 measured steps; one fresh process per model],
    [models], [Pythia-160M, 410M, 1B, 1.4B],
  ),
) <tab:baseline-config>

== Analytical memory model <sec:memory-model>

Every configuration's peak memory was predicted before it ran (`common/memory_model.py`). The model
adds up what is alive at the moments when memory can peak, rather than one total.

*Model state.* With $Psi$ parameters, FP32 weights and AdamW store

$ M_"state" = underbrace(4 Psi, "weights") + underbrace(4 Psi, "gradients")
  + underbrace(8 Psi, "Adam moments") = 16 Psi, $ <eq:state>

the figure taught in the course @course-week2 and the starting point of ZeRO @rajbhandari2020zero.
Mixed precision, 8-bit optimizers and sharding change the coefficients; @sec:approaches gives them.

*Activations.* Per transformer layer, Korthikanti et al. @korthikanti2022reducing give
$s b h (34 + 5 a s \/ h)$ bytes of stored activations for sequence length $s$, micro-batch $b$, hidden
size $h$ and $a$ heads in 16-bit precision. The $5 a s^2 b$ term is the attention score matrix, which
FlashAttention never stores. Pythia's parallel residual changes the constants slightly, so the formula
is an approximation whose error is part of the analysis.

*Logits.* At the start of backward the loss holds the logits, their log-softmax and its gradient:
12 bytes per logit in FP32. With a 50,304-token vocabulary and 2,048 tokens this is 1.24 GB per
sequence, as large as the activations of a small model.

*Optimizer-step temporary.* Found by E0 and added to the model right after it: PyTorch's default AdamW materialises one
full-size temporary for all parameters during the step, 4 bytes per FP32 parameter
(@sec:baseline-perf).

*Peaks.* The model predicts each candidate peak (inside the forward pass, at the start of backward, at
the optimizer step) and takes the largest. Which one wins is itself a result: it decides which
technique can help. @sec:model-accuracy reports how the model was refined and how well it held on
experiments it was not fitted to.

== Baseline performance <sec:baseline-perf>

@tab:e0 gives the baseline. Pythia-1B is the largest model that trains. Pythia-1.4B runs out of
memory as predicted: its model state alone is 22.6 GB of the card's 25.3 GB, and it failed with
24.7 GB allocated. *The naive FP32 wall on a 24 GB GPU lies between 1.0 B and 1.4 B parameters.*

#figure(
  caption: caption-for([Baseline E0 on one RTX 4090: FP32 + AdamW, sequence 2,048, micro-batch 1 (`E0_baseline/results/summary.md`).
    "Predicted" uses the final memory model; MFU against the 82.6 TFLOP/s FP32 datasheet peak.], [Baseline results (E0)]),
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right, right, right),
    table.header[model][status][peak (GB)][predicted (GB)][weights / grads / Adam (GB)][step (ms)][tokens/s][MFU],
    [Pythia-160M], [ok], [4.51], [4.47], [0.65 / 0.65 / 1.30], [78], [26,141], [0.31],
    [Pythia-410M], [ok], [9.57], [9.52], [1.62 / 1.62 / 3.24], [193], [10,623], [0.35],
    [Pythia-1B], [ok], [20.3], [20.2], [4.05 / 4.05 / 8.09], [391], [5,230], [0.40],
    [Pythia-1.4B], [OOM], [24.7 at failure], [28.3], [(22.6 predicted)], [—], [—], [—],
  ),
) <tab:e0>

*Model state is exactly 16 bytes per parameter.* Weights, gradients and AdamW state counted from the
tensors match @eq:state to three significant figures for every model.

*At 1B the peak is the optimizer step, not the activations.* @fig:e0-phases shows memory by phase.
The two smaller models peak at the start of backward; Pythia-1B peaks during the optimizer step, at
20.26 GB. Each AdamW step temporarily adds exactly 4 bytes per parameter (+0.65, +1.62 and +4.04 GB for
the three sizes), because PyTorch's default "foreach" AdamW materialises an intermediate across all
parameters at once. This finding shaped the rest of the project: at micro-batch 1 a technique that only
reduces activations cannot lower the 1B peak (@sec:p-checkpointing), while a fused optimizer can
(@sec:p-composition).

#fig(
  "/E0_baseline/plots/phase_memory.png",
  [Baseline memory by phase (E0, FP32 + AdamW). Pythia-160M and 410M peak in backward; Pythia-1B
    peaks at the optimizer step, where the foreach AdamW temporary (4 B/param) appears.],
  short: [Baseline memory by phase (E0)],
  width: 88%,
) <fig:e0-phases>

*Where the memory goes within a step.* The CUDA memory snapshot of Pythia-410M (@fig:e0-snapshot)
separates the persistent weights and optimizer state from the transient memory that builds up and
drains within each step. The largest allocations at the peak are three FP32 tensors of 412 MB, each
$2048 times 50,304 times 4$ bytes: logits-sized tensors, one allocated by the loss function and two
inside autograd.

#fig(
  "/E0_baseline/plots/memory_timeline_snapshot_410m.png",
  [CUDA memory snapshot of Pythia-410M over three FP32 training steps (E0): persistent weights and
    optimizer state against transient activations, and the largest allocations at the peak. The full
    snapshot, with an interactive viewer: #trace-link("E0")[E0 folder on Google Drive].],
  short: [Memory snapshot of one baseline step (E0)],
) <fig:e0-snapshot>

*Throughput.* Step time grows roughly in proportion to parameters (78, 193, 391 ms) and MFU rises with
size, from 0.31 to 0.40 of the FP32 datasheet peak, because larger GEMMs run closer to the peak and
fixed per-step costs matter less. Step time is stable (coefficient of variation 0.3–0.6%). Where the
time goes is analysed in @sec:pre.
