#import "../template.typ": *

= Performance Analysis <sec:performance>

== Analysis methodology <sec:methodology>

The methodology follows the course's guidance on timing, profiling and reporting
@course-week2 @course-week5 @course-profilers. The deviations from it are stated and justified.

=== Measurement protocol <sec:protocol>

*Short steady-state runs.* No question in this project needs a trained model. Memory reaches its
steady state once the optimizer state exists (step 1) and the allocator has settled, and step time is
stable after a few warm-up steps. Runs are therefore short: 10 warm-up steps are discarded and 30 are
measured (fewer for the largest models and the out-of-memory boundary runs), and the reported step time
is the *median* of the measured steps, with their coefficient of variation (CV) as the spread. Timing uses
CUDA synchronisation around each step, never wall-clock time around an asynchronous launch.

*One fresh process per configuration.* Running several configurations in one process would let cached
allocator memory from one leak into the next one's measurement. Each run is a new process
(`common/sweep.py`), which also makes runs resumable.

*Repeats where differences are small.* Most effects are large (2× for precision, 15% for
checkpointing) and the step-to-step CV is 0.2–0.6% on the larger models, so one run per configuration
suffices. The scaling study, where modes differ by a few percent, runs every point three times and reports
the median of the repeats.

*Out-of-memory boundaries.* The largest micro-batch is found by probe runs of four steps (a two-step probe
in E2 passed a configuration that failed later from fragmentation). The largest model is found by full
runs on both sides of every predicted boundary rather than by a search, so each boundary is measured, not
inferred. From E4 on, every run uses the allocator's `expandable_segments` setting, applied and verified by
the harness, so that boundaries reflect memory rather than fragmentation.

*Validity of the shortcut.* The course warns that short runs can mislead through GPU heating and
late-training effects @course-week5. Long validation runs checked this: in E2, two 1,500-step runs on
an RTX 4090 matched their 30-step counterparts within 0.25% and 0.36% in step time, with identical peak memory
and no clock drift beyond 0.6%; in E6, a 300-step FSDP run on two A100s matched the three short repeats within
0.9%. Numerical effects that only appear late (precision drift) were checked with separate runs of
500–1,000 steps (@sec:correctness).

=== Memory accounting <sec:mem-accounting>

Every run records the peak allocated and reserved memory, and the peak of each phase (forward, backward,
optimizer step) for the first measured step and, under accumulation, for the second micro-batch. Model
state (weights, gradients, optimizer state) is counted from the tensors themselves, per rank. Selected runs
record a CUDA memory snapshot @pytorch-memory, which shows each allocation over time. The reported "peak" is
the allocator's `max_memory_allocated`. The CUDA context and NCCL's buffers (about 0.65 GB per process on an
RTX 4090) lie outside it, which is why the effective budget is 24.6 GB of the card's 25.3 GB.

=== Profiling tools <sec:profiling>

The course's advice is to work top-down: step time and MFU first, then a timeline, then individual
kernels @course-week5. Accordingly:

- *PyTorch profiler* on three steps after warm-up, summarised on the pod into GPU time per kernel category
  (GEMM, attention, optimizer, communication, elementwise) and per phase, GPU idle time, a data-loading
  check and the time each NCCL kernel runs without any compute kernel beside it (exposed communication)
  (`common/profile_analysis.py`, `common/trace_analysis.py`).
- *Nsight Systems* timelines with NVTX ranges for forward, backward and optimizer on selected configurations.
- *GPU telemetry*: clocks, temperature, power and throttle reasons sampled every 0.5 s during every run.

The repository keeps the summaries; the full traces, Nsight Systems reports and memory snapshots (5.2 GB) are
archived on #link(raw-traces-url)[Google Drive] (@tab:raw-traces), and every figure drawn from them links
its folder.

Timings always come from runs with the profiler off, because profiling perturbs what it measures
@course-week5. *Nsight Compute could not be used*: Runpod containers do not expose the GPU's performance
counters (`ERR_NVGPUCTRPERM`). Kernels are instead placed on a roofline @williams2009roofline from their
measured times, their FLOPs and bytes computed analytically from the recorded tensor shapes, and the
ceilings calibrated on the same pod (@sec:calibration). Byte counts are the compulsory traffic, so achieved
bandwidth is a lower bound.

=== Correctness checks <sec:correctness>

Each technique must compute the same training step, or a numerically acceptable approximation of it.
Floating-point addition is not associative, so parallel and reordered computations do not reproduce
bit for bit @course-week2. Every comparison is therefore made against a *noise floor*: the same
configuration run twice with the same seed and the same batches. Gradient accumulation and checkpointing
are compared over 10 steps; precision modes over 200 steps, with 1,000-step runs for drift; optimizer
variants over 500 steps; sharding modes against one GPU in FP32 and in BF16.

=== Derived metrics <sec:metrics>

*Throughput* is tokens per second (per step, over all GPUs). *Model FLOPs utilisation* (MFU) divides the
FLOPs the model needs by the peak @course-week5:

$ "MFU" = ((6 N + 12 L h s) dot "tokens/s") / (p dot P_"peak"), $ <eq:mfu>

with $N$ the non-embedding parameters, $L$ layers, $h$ the hidden size, $s$ the sequence length (the
second term is attention) and $P_"peak"$ the dense datasheet peak of the precision used (165.2 TFLOP/s BF16
and 82.6 FP32 on an RTX 4090; 312 BF16 on an A100). *Hardware FLOPs utilisation* (HFU) also counts the
forward work that checkpointing recomputes, as actually executed (@sec:p-checkpointing). Further metrics:
memory saved per percent of throughput lost; cost per million tokens at the pod's hourly price (@tab:cost); strong
and weak scaling efficiency; and the Karp–Flatt serial fraction @karp1990measuring.

== Pre-modification performance <sec:pre>

The baseline's memory was analysed in @sec:baseline-perf. Its time is analysed here with the course's
diagnostic sequence @course-week5: is the GPU idle? is communication exposed? are memory-bound kernels a
large share? are the GEMMs far below the roof? @tab:e0-profile answers these for Pythia-410M in FP32,
@fig:e0-roofline places each kernel on the roofline, and @fig:e0-trace shows the same step on the GPU's
timeline.

#figure(
  caption: caption-for([Where one FP32 baseline step goes, Pythia-410M on one RTX 4090 (E0, PyTorch profiler, three
    steps; `E0_baseline/README.md` §6).], [Where a baseline step goes (E0)]),
  table(
    columns: (1.6fr, auto, auto, 1.4fr),
    align: (left, right, right, left),
    table.header[component][ms / step][share of kernel time][achieved],
    [GEMMs (forward 33.1, backward 54.1)], [87], [46%], [40–61 TFLOP/s: 73–112% of the calibrated FP32 roof],
    [attention (memory-efficient kernel)], [53], [28%], [13–14 TFLOP/s: ≈25% of the roof],
    [optimizer step (foreach AdamW)], [32], [17%], [memory-bound, seven elementwise passes],
    [norms, softmax and loss, copies, other], [17], [9%], [memory-bound],
    [GPU idle within the step], [4], [2% of the step], [],
    [GPU idle while the next batch loads], [0.36], [0.19% of the step], [],
  ),
) <tab:e0-profile>

- *Idle GPU?* No: the GPU is idle 2% of the step and waits 0.36 ms for data. The data loader costs
  nothing, by design (the data is a memory-mapped array already on local disk).
- *Exposed communication?* None on one GPU.
- *Memory-bound kernels?* Yes: the optimizer step and elementwise kernels take 26% of kernel time.
- *GEMMs below the roof?* No: they run at the FP32 compute ceiling of a GPU without Tensor Cores
  in FP32 (@fig:e0-roofline). The real inefficiency is *attention*: FlashAttention does not support FP32, so
  attention falls back to the memory-efficient kernel at a quarter of the roof and takes 28% of the time.

#fig(
  "/E0_baseline/plots/roofline_profile_410m.png",
  [Operator roofline of one FP32 baseline step (E0, Pythia-410M), against the FP32 compute ceiling and the
    920 GB/s bandwidth measured on the same pod. Each point is a kernel from the PyTorch profiler trace,
    with FLOPs and bytes computed from its recorded tensor shapes (@sec:profiling); marker area is its share of
    GPU time. The GEMMs sit at the compute roof (some above it: the first calibration of the FP32 ceiling was
    too low, @sec:challenges), attention on the memory-efficient kernel a quarter below it, and norms, softmax,
    casts and elementwise kernels far left, on the bandwidth slope. Points above that slope are small tensors
    served from the 72 MB L2 cache.],
  short: [Operator roofline of the baseline step (E0)],
  width: 88%,
) <fig:e0-roofline>

Both findings point to mixed precision as the first change (Tensor Cores for the GEMMs, FlashAttention for
attention), and they predict where it will stop helping: the FP32 optimizer step does not get faster.

#fig(
  "/report/figures/timeline_e0_step.png",
  [One baseline training step on the GPU (E0, Pythia-410M, FP32), drawn from the PyTorch profiler trace
    (`E0_baseline/profiles/raw/profile_410m_rank0.trace.json`): the forward
    pass, the backward pass about twice as long, and the memory-bound AdamW step at the end. Each kernel
    is coloured by category; the totals match @tab:e0-profile. Raw trace: #trace-link("E0")[E0 folder on Google Drive].],
  short: [One baseline step on the GPU, from the profiler trace (E0)],
) <fig:e0-trace>

== Post-modification performance: one GPU <sec:post-single>

Each subsection gives the prediction, the measurement and the explanation of any gap. All runs in this
section use Pythia models on one RTX 4090 at sequence length 2,048.

=== Mixed precision (E1) <sec:p-precision>

#figure(
  caption: caption-for([Precision modes on Pythia-1B, micro-batch 1 (`E1_precision/results/summary.md`). Speed-up
    against FP32 on the same pod; MFU against the datasheet peak of the precision used.], [Precision modes on Pythia-1B (E1)]),
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    table.header[mode][peak (GB)][model state (B/param)][step (ms)][tokens/s][speed-up][MFU],
    [FP32], [20.26], [16], [395], [5,179], [1.00×], [0.39],
    [FP32 + TF32], [20.26], [16], [314], [6,530], [1.26×], [0.49],
    [FP16 AMP], [20.26], [16], [204], [10,033], [1.94×], [0.38],
    [BF16 AMP], [20.26], [16], [196], [10,466], [2.02×], [0.40],
    [BF16 + FP32 master], [22.29], [16], [192], [10,652], [2.06×], [0.40],
    [pure BF16], [*10.14*], [8], [138], [14,799], [2.86×], [0.56],
  ),
) <tab:e1>

*Mixed precision did not reduce the peak, as predicted* (@tab:e1). AMP keeps FP32 weights, gradients and
Adam state (16 B/param) and only casts on the fly. What it saves is activation memory, which on Pythia-410M
lowers the backward peak by 0.81 GB (predicted 0.79). On Pythia-1B even that disappears, because the peak
is the optimizer step (16.2 GB of state plus the 4.05 GB AdamW temporary), which AMP does not touch. BF16 with
an FP32 master copy, the arrangement shown in the course @course-week2, costs 2 GB *more* at the step. Only
pure BF16 halves the peak (−50%). *With micro-batch 1 at sequence length 2,048, mixed precision alone does not
raise the size of model that fits.*

*Why BF16 is about 2× faster, and not more.* The course poses this as a discussion question. The profile of
Pythia-410M answers it with Amdahl's law @course-week5:

- The parts that Tensor Cores and FlashAttention accelerate got much faster: GEMMs 90 → 27 ms (3.3×) and
  attention 54 → 9 ms (6×). Together they were 74% of FP32 kernel time.
- The FP32 AdamW step (32 ms) is unchanged: it was 17% of FP32 kernel time and becomes *36%* of BF16 AMP's.
  The Adam update is memory-bound @course-week5, and AMP leaves its bytes in FP32.
- Autocast doubles the cast and copy kernels (5.4 → 11.2 ms), because every FP32 weight is cast to BF16 in
  every forward and again for backward.
- About 20% of the shorter 410M step is now GPU idle between kernel launches, which the longer FP32 kernels
  had hidden. This is why 1B, with larger kernels per launch, gains more (2.02×) than 410M (1.76×).

Kernel time falls 2.2× (193 → 89 ms) on 410M. Against the fairer TF32 baseline, which also uses Tensor
Cores at the same memory, BF16 AMP is 1.60× faster on 1B. Pure BF16 is fastest (2.86×) because it also halves
the optimizer's memory traffic and needs no casts.

*Numerics.* On Pythia-160M over 1,000 steps (@fig:e1), FP16 AMP tracks FP32 most closely (0.0012 maximum loss
difference over 200 steps, about twice the noise floor; its loss scaler found no overflow), because FP16 has
10 mantissa bits against BF16's 7. BF16 AMP stays within 0.011 (0.2%). Pure BF16 *drifts*: its loss gap grows
from −0.02 at steps 100–200 to +0.049 (+0.9%) at steps 900–1,000. With BF16 weights, an update smaller than
2#super[−8] of a weight is rounded away, and more updates fall below that as training proceeds. A 200-step test
would have missed it.

#figs(
  "/E1_precision/plots/throughput.png",
  "/E1_precision/plots/drift.png",
  caption: [Precision modes (E1). Left: throughput on Pythia-410M and 1B. Right: training loss of each mode
    over 1,000 identical steps on Pythia-160M (top) and its absolute difference to FP32 (bottom).],
) <fig:e1>

=== Activation checkpointing (E2) <sec:p-checkpointing>

*Memory: exactly as predicted.* At micro-batch 1 every policy peaks at 20.26 GB, and at micro-batch 2 every
checkpointing policy does: the optimizer step sets the peak, and checkpointing only lowers the
forward/backward peak beneath it (17.80 → 16.23 GB at micro-batch 1). From micro-batch 3, activations set the
peak and checkpointing pays: the largest micro-batch is 2 without checkpointing, 3 for the selective policies
and 6 with full checkpointing, *exactly the values predicted for all five policies* (@fig:e2). The limit at 6
sequences is no longer activations but the logits (1.44 GB per sequence at the start of backward), which
checkpointing cannot remove.

*Recompute cost: +13.6% (micro-batch 1) and +16.0% (micro-batch 2), against the 25–33% predicted.* The course
quotes about $8 N$ FLOPs per token with full checkpointing against $6 N$ without @course-week5, i.e. one
extra forward pass. Three measured effects explain the gap:

+ *PyTorch does not recompute a whole forward.* Non-reentrant checkpointing stops once the last tensor that
  backward needs has been rebuilt. In a GPT-NeoX block the MLP down-projection's output is only added to the
  residual stream, so it is never recomputed: the profile shows the QKV, attention-output and MLP
  up-projection GEMMs launched 32 times per step and the down-projection 16 times (the purple blocks of
  @fig:e2-nsys hold six forward kernels each, none of them the down-projection). Recompute is therefore
  +21.5% of the model FLOPs, not +33%. The HFU reported here counts this executed work.
+ *The optimizer step is unchanged and large:* 80.5 ms of 192 ms of kernel time at micro-batch 1. Against
  forward and backward alone, recompute adds +22.6%.
+ *An AMP-specific cost:* checkpointed blocks do not keep autocast's BF16 weight copies, so the recompute
  casts the FP32 weights again (+7.3 ms per step, about 1.8 GB written).

HFU therefore rises from 0.40 to 0.43 with checkpointing: the GPU does more work per second, but it is work the
model did not need.

*Selective checkpointing is not the bargain it is in the literature.* Korthikanti et al. recompute only the
attention core because it is cheap in FLOPs but large in memory @korthikanti2022reducing. With FlashAttention
there is no large score tensor left to save, so attention-only checkpointing costs about the same per gigabyte
as checkpointing every second block: about 3% of throughput per GB saved for every policy.

*Does the freed memory turn into throughput?* Modestly. Full checkpointing at micro-batch 6 reaches 14,411
tokens/s, +4.2% over the best run without checkpointing (13,826 at micro-batch 2); checkpointing every fourth
block at micro-batch 3 reaches +6.3%, but fits reliably only with `expandable_segments`. This is the course's
case study ("free memory, then a larger micro-batch, then higher MFU" @course-week5) on a small scale, and
E3 shows that most of the gain comes from somewhere else.

#figs(
  "/E2_checkpointing/plots/max_batch.png",
  "/E2_checkpointing/plots/mfu_hfu.png",
  caption: [Activation checkpointing on Pythia-1B, BF16 AMP (E2). Left: largest micro-batch that fits on 24 GB
    per policy, and the throughput at that micro-batch. Right: MFU and HFU; HFU counts the recomputed forward work.],
  short: [Checkpointing: largest micro-batch and MFU/HFU (E2)],
) <fig:e2>

#fig(
  "/report/figures/timeline_e2_checkpointing.png",
  [One Pythia-1B step without checkpointing (top) and with full checkpointing (bottom), on the same time
    scale, drawn from the Nsight Systems traces (`E2_checkpointing/profiles/raw/nsys_{none,full}.nsys-rep`).
    Only backward grows (74 → 100 ms): inside it, each of the 16 blocks
    re-runs its forward kernels (purple, identified as the kernels only a forward pass launches) before it
    is backpropagated, 26 ms in all. Without checkpointing no forward kernel runs in backward. Raw
    reports: #trace-link("E2")[E2 folder on Google Drive].],
  short: [Timelines without and with checkpointing, from Nsight Systems (E2)],
) <fig:e2-nsys>

=== Gradient accumulation (E3) <sec:p-accumulation>

*Memory: accumulation is not free.* Without accumulation the harness frees the gradients after each step,
so every forward pass starts from weights and Adam state only (12.17 GB on 1B). Under accumulation, every
micro-batch after the first runs on top of the accumulated FP32 gradient: the phase data show the second
micro-batch starting *4.05 GB higher, exactly 4 B/param as predicted*. The largest micro-batch therefore
drops, from 2 to 1 without checkpointing and from 6 to 4 with full checkpointing (@tab:e3). At micro-batch 1
with full checkpointing the cost is hidden, because the AdamW step still sets the peak (20.27 GB either way).
Every peak was within 0.2 GB of the prediction, and every out-of-memory boundary was predicted.

#figure(
  caption: caption-for([Gradient accumulation to a global batch of 24 sequences, Pythia-1B, BF16 AMP
    (`E3_grad_accumulation/results/summary.md`). Predictions written before the run in brackets.], [Gradient accumulation on Pythia-1B (E3)]),
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    table.header[micro × steps][full ckpt: peak (GB)][full ckpt: tokens/s][no ckpt: peak (GB)][no ckpt: tokens/s],
    [1 × 24], [20.27 (20.24)], [13,199 (≈13,200)], [21.85 (21.73)], [*15,859* (≈15,900)],
    [2 × 12], [20.72 (20.75)], [14,494 (≈14,600)], [OOM (25.45)], [—],
    [3 × 8], [22.06 (22.12)], [14,835 (≈14,900)], [—], [—],
    [4 × 6], [23.39 (23.49)#super[a]], [15,004 (≈15,100)#super[a]], [—], [—],
    [6 × 4], [OOM (26.23)], [—], [—], [—],
  ),
) <tab:e3>
#text(size: 8pt)[#super[a] With `expandable_segments`; the default allocator ran out of memory from fragmentation.]

*Throughput: accumulation is cheap because it amortises the optimizer step.* The 81 ms AdamW step is paid once
per micro-batch without accumulation (41% of the step at micro-batch 1) and once per 24 sequences with it.
That alone gives +43–52% tokens/s at micro-batch 1. *No checkpointing at micro-batch 1 with accumulation was
the fastest configuration up to this point: 15,859 tokens/s, MFU 0.60*, without any recomputation.
Checkpointing had bought E2 a larger micro-batch mainly to dilute that same optimizer step; accumulation
dilutes it for free.

*Testing the course's batch-size lever.* The course teaches that a linear layer's arithmetic intensity grows
with the tokens per GEMM, so small micro-batches slide GEMMs down the roofline @course-week5. At sequence
length 2,048 this does not apply: one sequence already gives 2,048-row GEMMs at about 900 FLOP/byte, far
right of the RTX 4090's ridge, and every large GEMM at micro-batch 1 runs at 88–101% of the calibrated BF16
roof. Profiling 6 sequences per step as 1 × 6 and 6 × 1 shows identical GEMM time (498 against 493 ms). A
larger micro-batch helps only through costs paid once per micro-batch, whatever its size:

- adding each micro-batch's gradient into the accumulated FP32 gradient: *11.2 ms* per micro-batch
  (predicted 13 ms from 12 B/param of memory traffic at 920 GB/s);
- autocast's weight casts, repeated in every forward and recompute: *10.6 ms* per micro-batch;
- kernel launch gaps: GPU idle 12.8% of the step at micro-batch 1 against 0.6% at micro-batch 6.

A step-time model written before the run, $T = k dot t_"fb" (b) + (k - 1) dot 13 "ms" + 81 "ms"$ with
forward-backward times taken from E2's pod, predicted *every throughput within 1%*. The lever does hold for short
sequences, where a micro-batch has few tokens per GEMM.

*Correctness.* Accumulating 4 or 8 micro-batches matches one batch of 8 to 1.9e-6 in loss, a few times the
run-to-run noise in FP32, as expected from summing in a different order.

=== Combined techniques (E4) <sec:p-composition>

*Largest model on one 24 GB GPU: 1B → 2.8B* (@fig:e4-ladder, @tab:e4-ladder). Every boundary was predicted:
with the model as it stood before the run, 56 of 58 out-of-memory outcomes fell on the predicted side and 43
of 44 peaks were within 0.27 GB.

#figure(
  caption: caption-for([Largest trainable model on one RTX 4090 (24 GB), Pythia ladder, micro-batch 1
    (`E4_composition/results/max_model.md`). Prediction before the run in brackets.], [Largest model on one GPU (E4)]),
  table(
    columns: (1.4fr, auto, auto, auto, auto),
    align: (left, left, right, left, right),
    table.header[combination][no accumulation][peak (GB)][accumulation to 24][peak (GB)],
    [FP32, AMP, AMP + ckpt (foreach AdamW)], [1B (1.4B OOM)], [20.25 (20.24)], [1B], [20.25–22.04],
    [AMP + fused], [1B (1.4B OOM)], [17.79 (17.68)], [1B], [21.84 (21.73)],
    [*AMP + ckpt + fused*], [*1.4B*], [22.67 (22.63)], [1B (1.4B OOM)], [19.37 (19.38)],
    [AMP + ckpt + 8-bit], [*1.4B* (2.8B OOM)], [14.23 (14.15)], [*1.4B*], [18.31 (18.21)],
    [pure + ckpt (foreach)], [1.4B (2.8B OOM)], [14.17 (14.15)], [—], [—],
    [*pure + fused*], [*2.8B*], [23.98 (23.80)], [1.4B], [16.22 (16.18)],
    [*pure + ckpt + fused*], [*2.8B* (6.9B OOM)], [22.23 (22.20)], [*2.8B*], [23.81 (23.98)],
    [*pure + 8-bit*], [*2.8B* (6.9B OOM)], [18.52 (18.25)], [*2.8B*], [24.07 (23.80)],
    [*pure + ckpt + 8-bit*], [*2.8B* (6.9B OOM)], [16.77 (16.65)], [*2.8B*], [18.35 (18.43)],
  ),
) <tab:e4-ladder>

*The wall at 1.4B was the optimizer step, not the activations.* Every combination with FP32 weights and foreach
AdamW needs 28.3 GB at 1.4B in the optimizer step (16 B/param of state plus the 4 B/param temporary), so
FP32, AMP and AMP with checkpointing all fail there, and checkpointing cannot help. Fused AdamW updates one
tensor at a time with no full-size temporary, which *trains 1.4B with FP32 master weights and unchanged
numerics*; checkpointing then turns the freed 5.7 GB into a fit. Beyond 1.4B the wall is the model state
itself (2.8B needs 44 GB at 16 B/param), and only fewer bytes per parameter get past it: pure BF16 (8 B/param)
or 8-bit Adam moments. 6.9B fits no single-GPU combination.

*Accumulation and the optimizer trade the same 4 bytes per parameter.* With foreach AdamW, the step temporary
and the accumulated gradient never coincide, so accumulation is free at the peak (+0.00 GB). Remove the
temporary with fused AdamW and the gradients become the peak (+3.14 GB, predicted 3.19): AMP + checkpointing +
fused trains 1.4B only *without* accumulation. 8-bit AdamW frees 6 B/param, enough to keep 1.4B either way.
The answer to "what is the largest model" therefore depends on the batch regime.

*Fused AdamW is a speed technique only where the optimizer step is not amortised:* +28% without accumulation
(predicted +30%), +1.3% at global batch 24 (predicted +1.5%). The course lists fused optimizers as a fusion
remedy for memory-bound kernels @course-week5, and the microbenchmark confirms it: fused AdamW moves FP32
parameters at 747 GB/s (81% of the copy bandwidth) against foreach's 352 GB/s (38%), and needs 37.9 ms against
80.5 ms on 1B. One prediction missed: fused AdamW on BF16 parameters was assumed twice as fast, but runs at the
same ≈28 G parameters/s (36 ms). With half the bytes it is no longer memory-bound; its per-element FP32
arithmetic sets the rate. With the measured times, the pure-BF16 predictions match within 1%.

*The memory–throughput frontier* (@fig:e4-ladder, right). At global batch 24 on 1B, pure BF16 without checkpointing is
the fastest configuration of the single-GPU work: 19,958 tokens/s (MFU 0.76) at micro-batch 1 and 20,423 (MFU
0.77) at micro-batch 4. It removes the casts, halves the gradient and optimizer traffic, and fits without
recompute. But its loss drifts 26 times the noise floor over 500 steps on Pythia-160M, with fused and 8-bit
AdamW alike, so it is not a free choice. Keeping FP32 master weights, the frontier runs from AMP +
checkpointing + 8-bit AdamW (13.3 GB, 13,451 tokens/s) to AMP + fused AdamW (21.8 GB, 16,197 tokens/s), the
fastest configuration without drift. 8-bit AdamW stayed within 2.3 times the noise floor with the same
final loss. Every throughput at global batch 24 was predicted within 1.7%.

#figs(
  "/E4_composition/plots/ladder.png",
  "/report/figures/pareto_1b.png",
  caption: [Combinations on one RTX 4090 (E4). Left: the model-size ladder per combination, with and without
    accumulation. Right: peak memory against throughput on Pythia-1B at global batch 24; the frontier with
    and without the configurations whose loss drifts.],
  short: [Model ladder and memory–throughput frontier (E4)],
) <fig:e4-ladder>

== Post-modification performance: multi-GPU scaling study <sec:post-multi>

The course treats a scaling study as the standard evidence that a parallelisation works, and asks that it
say what kind of scaling it is, what the baseline is, and give absolute numbers with their spread
@course-week5. Here: Pythia-1B, BF16 AMP, full checkpointing, micro-batch 1 per GPU; baseline $p_0 = 1$ on
the same pod; *strong scaling* at a fixed global batch of 8 sequences ($k = 8 \/ p$ micro-batches per GPU),
efficiency $E = T(1) \/ (p dot T(p))$; *weak scaling* at 4 micro-batches per GPU, efficiency
$E = T(1) \/ T(p)$; three repeats per point (spread ≤ 1.1% on the RTX 4090s, ≤ 2.8% on the A100s). The
Karp–Flatt metric $e = (1 \/ S - 1 \/ p) \/ (1 - 1 \/ p)$ estimates the serial fraction from the measured
speed-up $S$ @karp1990measuring.

=== Sharding on PCIe RTX 4090s (E5) <sec:p-sharding>

*Memory: exactly the ZeRO formulas* (@fig:e5-memory). Model state counted from the tensors is 16 B/param
for DDP, $8 + 8 \/ p$ for ZeRO-1 (only Adam's 8 B is sharded; the FP32 weights and gradients stay replicated)
and $16 \/ p$ for FSDP full, to within 0.06 GB. This is the course's
point that "memory per GPU does not fall with DDP, unless you shard" @course-week5, measured: FSDP full cuts
Pythia-1B from 20.25 to 5.12 GB per GPU at $p = 4$, and CPU offload to about 2 GB at any $p$. *DDP cannot
train 1.4B on 24 GB, with or without fused AdamW; every sharded mode can.*

#figs(
  "/E5_sharding_scaling/plots/memory_by_mode.png",
  "/E5_sharding_scaling/plots/model_state.png",
  caption: [Memory per GPU by sharding mode on four RTX 4090s (E5). Left: peak memory for Pythia-1B and
    1.4B at $p = 2$ and 4. Right: model state per GPU counted from the tensors against the ZeRO formulas.],
  short: [Memory per GPU by sharding mode (E5)],
) <fig:e5-memory>

Two memory effects went beyond the textbook formulas, and both were measured to the gigabyte:

- *FSDP keeps the accumulated gradient unsharded.* Under gradient accumulation FSDP2 skips the
  reduce-scatter until the last micro-batch and holds every parameter's full FP32 gradient meanwhile. This
  was predicted before the run from FSDP2's source: the second micro-batch starts 4.05 GB above the sharded
  state at every $p$, not $4.05 \/ p$. Reduce-scattering after every micro-batch keeps it sharded and saves 1.9
  (p = 2) to 3.0 GB (p = 4), at $k$ times the reduce-scatter traffic.
- *DDP with accumulation holds two copies of the gradients* (+4.05 GB on 1B at every $p$). This was not
  predicted: under `no_sync` the first micro-batch allocates fresh gradient tensors next to DDP's
  communication buckets, so DDP with accumulation needs 20 B/param, not 16.

*Bandwidth: far below what PCIe suggests.* The collective benchmark measured 3.75 GB/s of all-reduce bus
bandwidth at $p = 2$ and 1.47 GB/s at $p = 4$ (@tab:busbw), flat from 2 MB to 512 MB, against the 22 GB/s each
GPU reaches to pinned host memory. Without peer-to-peer access, every byte crosses PCIe twice through a
host-memory buffer, and at $p = 4$ the ring also crosses the two-socket host's interconnect twice
(@sec:interconnect-hw). Every collective also used NCCL's low-latency `LL` protocol, which sends a flag with
every data word and so uses at most half the link.

*Scaling: every multi-GPU configuration was slower than one GPU* (@tab:scaling). Under strong scaling with DDP,
training Pythia-1B on four RTX 4090s ran at 3,000 tokens/s against 12,600 on one: per step, 4–11 s of communication against 0.2–0.4 s of
compute. The Karp–Flatt serial fraction is *greater than 1* (1.8 to 9.9): the communication alone takes longer
than the whole single-GPU step, and $e$ grows with $p$, the signature of an overhead that grows with $p$ rather
than a fixed serial part @course-week5.

*The α-β model predicts the slowdown from the benchmark alone.* Fitting $T = alpha + n \/ beta$ per collective
on the 3-minute benchmark and counting each mode's bytes per step predicted the strong-scaling overhead
$T(p) - T(1) \/ p$ within 4–12% at $p = 2$ and 13–25% at $p = 4$, for all four modes, with no other fitted
parameter. The byte counts behind it include two departures from the course's rules of thumb, both confirmed:

- *FSDP without accumulation moves about the same bytes as DDP, not 1.5×* @course-week5. Our FSDP gathers
  parameters in BF16 and reduce-scatters gradients in FP32, and does not re-gather the embeddings in backward,
  which gives 0.95× DDP's bytes; FSDP grad-op, which gathers once per step, moves 0.75× and was *faster than
  DDP* (4.15 against 5.32 s per step at $p = 4$ with one micro-batch per GPU).
- *Gradient accumulation does not raise FSDP's communication intensity.* The course shows that `no_sync`
  lets DDP communicate once per $k$ micro-batches @course-week5. FSDP must re-gather parameters for every
  micro-batch, so with $k = 4$ it moves 2.3× DDP's bytes, and weak-scaling FSDP took 2.3× DDP's time (13.3
  against 5.77 s at $p = 4$).

*No overlap was possible.* Only 1–4% of NCCL time overlapped with compute; 86–98% of the step was exposed
communication, against the course's target of 5–10% @course-week5. With 0.2–0.4 s of compute to hide 4–11 s of
communication, even perfect overlap could have hidden 2–8%. On this interconnect what matters is bytes on the
bus, and the mode ranking follows them: grad-op, then DDP and FSDP full, then ZeRO-1, then FSDP with
accumulation.

*Correctness.* In FP32 every mode reproduces one GPU to one unit in the last place of the loss. In BF16, DDP
stays inside the single-GPU noise floor, but every FSDP mode is 3–5 times above it, because FSDP's
mixed-precision policy casts every parameter, LayerNorms and embeddings included, to BF16, where autocast keeps
them in FP32.

=== PCIe against NVLink (E6) <sec:p-interconnect>

E6 repeated E5 run for run on four NVLink-connected A100s under the RTX 4090's memory budget. *Memory and
correctness were identical:* all 38 measured peaks matched E5 within 0.013 GB, and the same four runs ran out of
memory. *Scaling was transformed* (@tab:scaling, @fig:e6-scaling).

#figure(
  caption: caption-for([Scaling of Pythia-1B training, PCIe RTX 4090s (E5) against NVLink A100s (E6); median of three
    repeats (`E5_sharding_scaling/results/scaling.md`, `E6_interconnect/results/scaling_vs.md`). Karp–Flatt
    $e$ at $p = 4$.], [Scaling, PCIe against NVLink (E5, E6)]),
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right, right),
    table.header[scaling][mode][E5 eff. p = 2][E5 eff. p = 4][E6 eff. p = 2][E6 eff. p = 4][$e$ at p = 4: E5 / E6],
    [strong], [DDP], [0.36], [0.059], [0.94], [*0.83*], [5.3 / 0.067],
    [strong], [FSDP full], [0.17], [0.040], [0.93], [*0.89*], [8.0 / 0.041],
    [strong], [FSDP full, reduce every micro-batch], [0.13], [0.033], [0.96], [*0.95*], [9.9 / 0.017],
    [strong], [FSDP grad-op], [0.24], [0.054], [0.95], [*0.90*], [5.8 / 0.036],
    [weak], [DDP], [0.38], [0.12], [0.98], [*0.97*], [—],
    [weak], [FSDP full], [0.18], [0.052], [0.97], [*1.01*], [—],
  ),
) <tab:scaling>

Strong-scaling efficiency at $p = 4$ rose from 0.03–0.06 to 0.83–0.95, and weak-scaling efficiency from
0.05–0.12 to 0.97–1.01. Four A100s trained Pythia-1B at 53,000–60,000 tokens/s, a speed-up of 3.3–3.6× over one.
Every measured efficiency fell inside its range predicted before the run. The Karp–Flatt serial fraction fell
from above 1 to 0.017–0.08: what was an overhead larger than the work became a small one.

#figs(
  "/E6_interconnect/plots/strong_scaling_vs.png",
  "/E6_interconnect/plots/weak_scaling_vs.png",
  caption: [Strong (left) and weak (right) scaling of Pythia-1B, PCIe RTX 4090s (E5) against NVLink A100s (E6).],
  short: [Strong and weak scaling, PCIe against NVLink (E5, E6)],
) <fig:e6-scaling>

*The network roofline explains both pods at once* (@fig:e6-netroof). The course extends the roofline to the
interconnect: the intensity is model FLOPs per byte sent, and the ridge is the GPU's compute rate divided by the
link's bandwidth @course-week5. Both pods ran the same configurations, so they have the same intensities (1,400
to 12,700 FLOPs per byte). On PCIe the ridge lies at 24,000–61,000 FLOPs per byte, so every E5 point sits
left of it, on the bandwidth slope, 3–60 times below the one-GPU rate. On NVLink the ridge is at about 600–700
FLOPs per byte, so every E6 point sits to its right, at 69–99 of the 99 TFLOP/s one A100 achieves on this job.
*The same job is communication-bound on one machine and compute-bound on the other.*

#fig(
  "/E6_interconnect/plots/network_roofline.png",
  [Network roofline (E6): achieved model TFLOP/s per GPU against model FLOPs per byte on the bus, with the
    roof of each interconnect. E5's PCIe points lie left of the PCIe ridge; E6's NVLink points right of the
    NVLink ridge, at the same intensities.],
  short: [Network roofline, PCIe against NVLink (E5, E6)],
  width: 80%,
) <fig:e6-netroof>

*The ranking of the modes flipped, as predicted and for the predicted reason.* On PCIe the ranking followed
bytes on the bus. On NVLink, at $p = 4$, FSDP grad-op (273 ms per step) and FSDP full (292 ms) beat DDP (308 ms).
DDP is the only mode that runs the full 46 ms AdamW step on every GPU; FSDP shards it (11.6 ms at $p = 4$). The
course lists the optimizer step under DDP as the first item of work that is "truly serial" in data-parallel
training @course-week5, and this is Amdahl's law in action: subtracting DDP's replicated step from its overhead
leaves the same overlap level as FSDP.

*Overlap appeared, but not everywhere.* With fast links, 47–90% of NCCL time was hidden behind compute (E5:
1–4%). DDP at one micro-batch exposed 2.2% of its step, inside the course's 5–10% target. Every FSDP
configuration exposed 12–17%: the first all-gather of each step has nothing to overlap with, the last
reduce-scatter precedes the optimizer step (both "cannot be overlapped" items in the course @course-week5),
NCCL's kernels slow down the compute they overlap with, and FSDP's per-block gathers left the GPU idle 9–38 ms per
step. @fig:e5e6-nsys shows the difference on the timeline.

#fig(
  "/report/figures/timeline_e5_e6_fsdp.png",
  [One FSDP full step on four GPUs (GPU 0), drawn from the PyTorch profiler traces behind the
    exposed-communication figures above (`*/profiles/raw/prof_fsdp_full_p4_rank0.trace.json`). On PCIe RTX 4090s (middle) NCCL kernels fill the step and compute is a few
    slivers: 96% of the step is exposed communication. On NVLink A100s (bottom) communication runs under
    compute, except the first all-gathers and the last reduce-scatter: 18% exposed. The panels have
    different time axes; the strip at the top shows the two step lengths to scale. Raw traces, all four
    ranks: #trace-link("E5")[E5 (PCIe)] and #trace-link("E6")[E6 (NVLink)] folders on Google Drive.],
  short: [One FSDP step on PCIe against NVLink, from the profiler traces (E5, E6)],
) <fig:e5e6-nsys>

*What the prediction got wrong: the A100's compute.* One A100 ran this job only 1.27 times faster than an RTX
4090 (1.02 against 1.30 s per step), not the 1.7 times assumed. GEMMs were 1.34–1.41 times faster and
elementwise kernels 1.6 times, but FlashAttention at head dimension 256, autocast's cast kernels and LayerNorm
ran at the same speed on both, and they are 28% of the compute. Datasheet peaks are a poor guide to such kernels,
as the course's ceilings-below-the-roof discussion warns @course-week5. Slower compute helped scaling (more work
to hide the same communication), which is why the efficiencies landed in the upper half of their predicted
ranges.

=== Largest model (E7) <sec:p-maxmodel>

E7 combined everything on the A100 pod, each GPU capped at 24.6 GB (@tab:e7). *All 22 out-of-memory outcomes
landed on the predicted side, and every out-of-memory error happened at the predicted moment*: eight in the first
optimizer step, when AdamW creates its state, and ZeRO-1 at 2.8B in the first forward pass. The model was not
refitted for E7, and most configurations were new to it.

#figure(
  caption: caption-for([Largest trainable model with 24.6 GB per GPU (E7, A100 SXM, micro-batch 1;
    `E7_max_model/results/max_model.md`). MFU against the 312 TFLOP/s BF16 datasheet peak.], [Largest model with sharding and offload (E7)]),
  table(
    columns: (1.4fr, auto, auto, auto, auto, auto, auto),
    align: (left, right, left, right, left, right, right),
    table.header[configuration][p][largest model][peak GB / GPU][first OOM][tokens/s][MFU],
    [DDP], [4], [1B], [20.26], [1.4B], [43,927], [0.22],
    [ZeRO-1], [4], [1.4B], [18.27], [2.8B], [33,161], [0.24],
    [FSDP grad-op], [4], [2.8B], [15.50], [6.9B], [23,064], [0.33],
    [FSDP full, AMP], [1 / 2 / 4], [1B / 1.4B / 2.8B], [20.26 / 14.17 / 13.90], [next size], [11,490 / 17,453 / 21,632], [0.23–0.31],
    [FSDP full, pure BF16], [1 / 2 / 4], [1.4B / 2.8B / *6.9B*], [14.17 / 13.90 / 17.16], [next size], [10,544 / 11,939 / *11,700*], [0.31–*0.40*],
    [FSDP full + CPU offload, AMP], [1 / 4], [*12B*#super[a]], [5.11 / 5.74], [—], [29 / 628], [0.007 / 0.037],
  ),
) <tab:e7>
#text(size: 8pt)[#super[a] The largest Pythia model, the top of the ladder tested; not a measured limit.]

*The largest model grows linearly with the number of GPUs* (@fig:e7). For FSDP full it doubles from $p = 1$ to
2 to 4: 1B → 1.4B → 2.8B in BF16 AMP and 1.4B → 2.8B → 6.9B in pure BF16, each below its bound of
$24.6 dot p \/ 16$ (or $\/ 8$) billion parameters. *Pythia-6.9B trains on four 24 GB GPUs without offload*, with
FSDP full and pure BF16, at 11,700 tokens/s and MFU 0.40, the best MFU of the multi-GPU work: its larger GEMMs
($h = 4096$) run closer to the roof, pure BF16 has no casts, and 95% of NCCL time is hidden (1.9% of the step
exposed). The prediction made from E6's 1.4B timings was about 8,000 tokens/s.

*CPU offload trains Pythia-12B even on one GPU*: 5.1 GB on the GPU, 228 GB of host RAM, 72 s per step. On the
GPU, offload hardly notices the model (3.7 → 5.1 GB from 6.9B to 12B at $p = 1$); host memory becomes the limit.
*But offload is 12 times slower than pure-BF16 FSDP at 6.9B on the same four GPUs* (995 against 11,700 tokens/s;
predicted 4–5 times). The profile of one 8.9 s offload step shows why: 0.65 s of GPU compute, 3.2 s of copies
between host and GPU at 6–7 GB/s per GPU (a quarter of what one GPU reaches alone, because all four copy through
one host at once), about 2.5 s of AdamW on the CPU, and NCCL waiting for the slowest rank, with almost nothing
overlapped. This is the course's "hidden cost" of host-device transfer @course-week2 at its largest.

#figs(
  "/E7_max_model/plots/max_vs_p.png",
  "/E7_max_model/plots/offload.png",
  caption: [Largest model (E7). Left: largest model against GPU count for FSDP full in AMP and pure BF16, with
    the model-state bounds. Right: CPU offload at 6.9B and 12B: GPU memory, host memory and speed.],
  short: [Largest model against GPU count, and CPU offload (E7)],
) <fig:e7>

*Correctness.* Pure BF16 under FSDP and under offload matches one GPU inside the noise floor, and offload at 2.8B
matches FSDP full inside the floor: moving AdamW to the CPU changes where the arithmetic runs, not what it computes.

== Accuracy of the memory model <sec:model-accuracy>

The memory model was written before E0 and corrected five times. Each correction came from a measured
discrepancy, and each was then tested on the next experiment's configurations, which it had not been fitted to
(@tab:model-history).

#figure(
  caption: caption-for([How the memory model was refined, and how it held on later experiments (from the experiment READMEs).], [Refinements of the memory model]),
  table(
    columns: (auto, 1.3fr, 1.2fr),
    table.header[when][what changed, and why][how it held afterwards],
    [after E0], [Added the foreach AdamW temporary (4 B/param); gradients no longer counted during forward and
      backward (the harness frees them after each step)], [every E0/E1 peak within 0.07 GB],
    [after E2], [Checkpointed blocks do not keep autocast's weight copies; the peak can move into the forward pass,
      inside the loss], [E3, out of sample: every peak within 0.2 GB, every boundary right],
    [after E4], [Smaller loss tensors in BF16-weight modes; 8-bit block scales], [E7, out of sample: pure-BF16 FSDP peaks within 0.02 GB],
    [before E5], [FSDP with accumulation keeps unsharded FP32 gradients (from FSDP2's design)], [confirmed by E5 to the GB],
    [after E5], [DDP with accumulation holds two gradient copies; FSDP's loss-time and end-of-backward peaks],
      [all 74 E5 peaks within 0.16 GB; E6 identical; E7: 22 of 22 outcomes, 8 of 9 peaks within 0.07 GB],
    [after E7], [*Not refined*: offload's GPU peak is 0.9–2.5 GB above the model (one FSDP block's backward working
      set), host RAM 20% above 16 B/param at 12B], [documented as known gaps; no fit or boundary depended on them],
  ),
) <tab:model-history>

Two things make these numbers meaningful. First, the predictions were written in each README before the GPU
session, so every "out of sample" figure above is a genuine forecast. Second, the boundaries were measured
on both sides with full runs, so a correct boundary is an observation, not an inference. Across E3, E4 and E7
only one out-of-memory outcome fell on the wrong side of a refined prediction: an E4 run predicted to sit
exactly at the limit (24.46 GB), which failed in its first step. The cases where
the model failed were as informative as the successes: the optimizer temporary, the autocast copies under
checkpointing and DDP's second gradient copy are each a real property of PyTorch's implementation that the
textbook formulas leave out.

#figs(
  "/E4_composition/plots/memory_model.png",
  "/E7_max_model/plots/peak_vs_pred.png",
  caption: [Predicted against measured peak memory. Left: E4's 44 single-GPU runs. Right: E7's sharded and
    offloaded runs.],
  short: [Memory model: predicted against measured peaks (E4, E7)],
) <fig:model-accuracy>
