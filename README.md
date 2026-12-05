# Memory-Efficient Training of Large Neural Networks

**How large a model can be trained on a fixed budget of 24 GB per GPU, and how much throughput is given up
to get there?**

HPC Capstone Project, IIT Bombay ePGD. Author: Vivek Kumar (EO ID x2vik929). MIT licence.

| | |
|---|---|
| Report (PDF) | [`report/main.pdf`](report/main.pdf), built from [`report/main.typ`](report/main.typ) |
| Presentation | [Google Slides](https://docs.google.com/presentation/d/1y_Y87azDL4LIQ9al8In3rv_nmQjQW_u9YXljpf2qsuw/edit?usp=drive_link) (6 Dec 2026) |
| Supplementary files (5.2 GB) | [Google Drive](https://drive.google.com/drive/folders/1qGTZ8O2--1FvIJuc0sVntmS5SuLKcZgG): raw profiler traces (one folder per experiment), [experiment plots](https://drive.google.com/drive/folders/15o8h1lfbQmISxbE-2_ORxTHerf_7ewvx), [report fonts](https://drive.google.com/drive/folders/18TfPE3O0rhvzaXnPQa1QEbU29JA1fsUE) |
| Submitted version | git tag `v1.0-submission`. The submitted ZIP leaves out `E*/plots/` and `report/fonts/` to stay under the 10 MB upload limit; both are in the repository and in the supplementary files on Google Drive. |
| GPU time used | about $26 of on-demand Runpod time, 21–24 Nov 2026 |

---

## Contents

1. [Results in one minute](#1-results-in-one-minute)
2. [The problem](#2-the-problem)
3. [Approach](#3-approach)
4. [The eight experiments](#4-the-eight-experiments)
5. [Key findings](#5-key-findings)
6. [What each technique costs](#6-what-each-technique-costs)
7. [The memory model](#7-the-memory-model)
8. [Methodology](#8-methodology)
9. [Hardware and software](#9-hardware-and-software)
10. [Repository layout](#10-repository-layout)
11. [Reproducing the results](#11-reproducing-the-results)
12. [Challenges](#12-challenges)
13. [Limitations and future work](#13-limitations-and-future-work)
14. [Where to find what](#14-where-to-find-what)
15. [Use of AI tools](#15-use-of-ai-tools)

---

## 1. Results in one minute

On 24 GB per GPU, the largest Pythia model that trains grew from **1B to 12B parameters**:

| Configuration | GPUs | Largest model | What stopped the next size | Experiment |
|---|---|---|---|---|
| FP32 weights + AdamW (baseline) | 1× RTX 4090 | **1B** | 16 B/param of model state **plus a 4 B/param temporary in PyTorch's default AdamW step**; not activations | [E0](E0_baseline/README.md) |
| AMP + fused AdamW, FP32 master weights | 1× RTX 4090 | **1.4B** | Model state itself (16 B/param): 2.8B would need 44 GB | [E4](E4_composition/README.md) |
| Pure BF16 + fused or 8-bit AdamW | 1× RTX 4090 | **2.8B** | Model state at 6–8 B/param: 6.9B fits no single-GPU combination | [E4](E4_composition/README.md) |
| FSDP full (ZeRO-3) + pure BF16 | 4× A100, capped at 24.6 GB | **6.9B** | Sharded state (8/p B/param): the largest model doubles with p | [E7](E7_max_model/README.md) |
| FSDP full + CPU offload | 1× or 4× A100, capped at 24.6 GB | **12B** (top of the Pythia family, not a measured limit) | Host memory and host–GPU bandwidth: 12× slower than pure-BF16 FSDP at 6.9B | [E7](E7_max_model/README.md) |

![Largest Pythia model that trained per configuration](report/figures/max_model_ladder.png)

Three other headline results:

- **The memory model predicted the limits before the runs.** Every out-of-memory boundary of E3 and E7
  (22 of 22 E7 outcomes, at the predicted moment), and all but one of E4's (a run predicted exactly at the
  limit). All 74 E5 peaks within 0.16 GB.
- **The interconnect decided whether sharding paid off.** The same 104 runs had a strong-scaling efficiency of
  0.03–0.06 at four GPUs on PCIe RTX 4090s (slower than one GPU) and 0.83–0.95 on NVLink A100s. An α-β
  communication model fitted on a three-minute benchmark predicted both.
- **Memory techniques also cut the bill on one GPU.** AMP + fused AdamW trains Pythia-1B 2.6× cheaper per
  token than FP32 ($0.015 against $0.040 per million tokens) with the same numerics.

---

## 2. The problem

Training needs far more memory than the weights. With FP32 weights and AdamW every parameter carries
4 bytes of weight, 4 of gradient and 8 of Adam moments: **16 bytes per parameter before a single
activation**. On one 24 GB RTX 4090, Pythia-1B needs 16.2 GB of model state and Pythia-1.4B 22.6 GB, which
leaves no room for activations.

The course brief asks to investigate mixed precision, gradient checkpointing, gradient accumulation and
FSDP/ZeRO to reduce memory and enable larger-model training. The project turned that into four measurable
objectives:

1. **Memory saved** by each technique, predicted from first principles before the run, then measured.
2. **Throughput cost** of each technique: tokens/s, MFU, memory saved per percent of throughput lost, and
   dollars per million tokens.
3. **The largest trainable model** on one 24 GB GPU and on four.
4. **Scaling** of the sharded configurations, strong and weak, over PCIe and over NVLink, explained with a
   communication model.

**Scope.** Every question concerns memory and time per training step, which reach a steady state within a
few steps, so no model is trained to convergence; numerical effects are checked separately against a measured
noise floor (§8). All multi-GPU work is data-parallel (DDP, ZeRO, FSDP); tensor, pipeline and sequence
parallelism are out of scope.

---

## 3. Approach

The course's performance-analysis loop, **model → measure → locate → fix one thing**, applied to memory as
well as time:

| Step | What it means here |
|---|---|
| **Model** | An analytical memory model ([`common/memory_model.py`](common/memory_model.py)) predicts every configuration's peak memory; a step-time model and an α-β communication model ([`common/comm_model.py`](common/comm_model.py)) predict throughput. Predictions are written in each experiment README's §2, headed "written before running", **before** the GPU session, so the model is never fitted to the results it is judged on. |
| **Measure** | Short steady-state runs on rented GPUs, one fresh process per configuration, peak memory overall and per phase (§8). |
| **Locate** | Where a measurement departs from its prediction: PyTorch profiler, Nsight Systems, CUDA memory snapshots, GPU telemetry and rooflines show why. |
| **Fix one thing** | Each experiment changes one variable against a measured reference. When the model was wrong, it was corrected and then tested on the next experiment's unseen configurations. |

### Workload

- **Models.** The [Pythia](https://arxiv.org/abs/2304.01373) suite: one decoder-only transformer
  architecture at many sizes, so size can change without changing anything else. Randomly initialised
  (memory and step time do not depend on weight values, and skipping the download saves paid GPU time).
  Each parameter is filled from a generator seeded by its name, so one GPU, DDP and every sharded mode start
  from bit-identical weights ([`common/model.py`](common/model.py)).

  | Model | Parameters | Layers | Hidden | Heads | Head dim |
  |---|---|---|---|---|---|
  | Pythia-160M | 0.162 B | 12 | 768 | 12 | 64 |
  | Pythia-410M | 0.405 B | 24 | 1,024 | 16 | 64 |
  | Pythia-1B | 1.012 B | 16 | 2,048 | 8 | 256 |
  | Pythia-1.4B | 1.415 B | 24 | 2,048 | 16 | 128 |
  | Pythia-2.8B | 2.775 B | 32 | 2,560 | 32 | 80 |
  | Pythia-6.9B | 6.857 B | 32 | 4,096 | 32 | 128 |
  | Pythia-12B | 11.846 B | 36 | 5,120 | 40 | 128 |

- **Data.** 50 M tokens of WikiText-103, tokenised once with the Pythia tokenizer into a flat `uint16`
  memory-mapped file ([`common/prepare_data.py`](common/prepare_data.py)). Batches are read in a fixed order
  ([`common/data.py`](common/data.py)), so every compared run sees the same tokens. Sequence length 2,048, no
  padding or packing.
- **Training loop.** Written for the project ([`common/train.py`](common/train.py)) rather than taken from a
  framework, so every technique is a configuration switch and every measurement is made the same way.
  Attention is PyTorch SDPA in causal mode without a materialised mask, which lets it select FlashAttention
  in 16-bit precision (§12 explains why this needed a fix).

### Techniques studied

| Technique | Where it lives | Model state per parameter |
|---|---|---|
| FP32, FP32 + TF32, FP16 AMP, BF16 AMP | [`common/precision.py`](common/precision.py) | 16 B (AMP shrinks activations, not state) |
| BF16 weights + FP32 master copy | [`common/precision.py`](common/precision.py) | 16 B |
| Pure BF16 (weights, gradients, Adam state) | [`common/precision.py`](common/precision.py) | 8 B |
| Activation checkpointing: `attn`, `every2`/`every4`, `full` | [`common/model.py`](common/model.py) | activations only |
| Gradient accumulation | [`common/train.py`](common/train.py) | keeps a 4 B/param FP32 gradient sum alive |
| Fused AdamW | [`common/precision.py`](common/precision.py) | removes the foreach AdamW's 4 B/param step temporary |
| 8-bit AdamW (bitsandbytes) | [`common/precision.py`](common/precision.py) | Adam moments 2.03 B instead of 8 (≈ 10 B total in FP32) |
| DDP | [`common/parallel.py`](common/parallel.py) | 16 B, replicated |
| ZeRO-1 (`ZeroRedundancyOptimizer`) | [`common/parallel.py`](common/parallel.py) | 8 + 8/p B (Adam state sharded; FP32 weights and gradients replicated) |
| FSDP2 `grad-op` (≈ ZeRO-2) / `full` (ZeRO-3) | [`common/parallel.py`](common/parallel.py) | full: 16/p B |
| FSDP full + CPU offload | [`common/parallel.py`](common/parallel.py) | ≈ 0 on the GPU (state in pinned host RAM) |

---

## 4. The eight experiments

Each experiment has its own README with the same eight sections: **1 Question, 2 Prediction (written before
running), 3 Setup, 4 Method, 5 How to reproduce, 6 Results, 7 Analysis, 8 Conclusion and limitations.**

| Exp. | Technique | Question | Hardware (pod ID) | Run | Outcome |
|---|---|---|---|---|---|
| [E0](E0_baseline/README.md) | none: FP32 + AdamW | Where does memory go, and where is the wall? | 1× RTX 4090 (`d55fcxr8rggur9`) | 21 Nov | 1B trains (20.3 GB peak, predicted 20.2); 1.4B OOM as predicted. At 1B the peak is the **optimizer step**, not activations. |
| [E1](E1_precision/README.md) | mixed precision, 5 modes | Memory and speed of each precision; numerical drift | 1× RTX 4090 (`i59ofmlojollar`) | 22 Nov | BF16 AMP **2.02×** faster, no peak saving at 1B. Pure BF16 2.86× and −50% peak, but loss drifts +0.9% at 1,000 steps. |
| [E2](E2_checkpointing/README.md) | activation checkpointing, 4 policies | Memory saved vs recompute cost; largest micro-batch | 1× RTX 4090 (`dngym7fiq7xme8`) | 22 Nov | Largest micro-batch 2 → **6**, at +14–16% step time (not the textbook +33%). Saves nothing at micro-batch 1. |
| [E3](E3_grad_accumulation/README.md) | gradient accumulation | Memory cost and speed gain at a fixed global batch of 24 | 1× RTX 4090 (`myx9c5tr4hxhea`) | 23 Nov | **+43–52%** tokens/s (optimizer amortised), but +4.05 GB of gradient sum: largest micro-batch 6 → 4. Throughput predicted within 1%. |
| [E4](E4_composition/README.md) | combinations; fused and 8-bit AdamW | Largest model on one GPU; memory–throughput frontier | 1× RTX 4090 (`iiyefr7o4b33eg`) | 23 Nov | Largest model 1B → **2.8B**; fastest without drift: AMP + fused AdamW, 16,197 tokens/s. |
| [E5](E5_sharding_scaling/README.md) | DDP, ZeRO-1, FSDP, CPU offload | Memory per GPU vs the formulas; strong and weak scaling | 4× RTX 4090, PCIe (`hu58t50afe96u7`) | 24 Nov | FSDP full cuts 1B from 20.25 to **5.12 GB** per GPU, but every multi-GPU run is **slower than one GPU** (no P2P; 1.47 GB/s at p = 4). |
| [E6](E6_interconnect/README.md) | E5 repeated on NVLink | What the interconnect changes | 4× A100 SXM, NVLink (`xz60d4jibj3lac`) | 24 Nov | Memory identical to E5 (within 0.013 GB); strong-scaling efficiency **0.83–0.95**; FSDP now beats DDP. |
| [E7](E7_max_model/README.md) | everything combined | Largest model on 1, 2 and 4 GPUs | 4× A100 SXM, NVLink (`cxugow1fr9kffr`) | 24 Nov | **6.9B** without offload on 4 GPUs, **12B** with offload on 1 or 4. Every boundary predicted. |

The A100 runs (E6, E7) cap every process at **24.6 GB** of allocator memory (`memory_cap_gb`), what an
RTX 4090's allocator can reach once the CUDA context and NCCL buffers are taken out, so every experiment
works within the same budget.

---

## 5. Key findings

Ranked by how much analysis they needed; the report section that shows each is in brackets.

1. **Out-of-memory boundaries were predicted before they were measured**: every one in E3 and E7, all but one
   (predicted exactly at the limit) in E4. E7 also predicted *where* each run fails: in the first optimizer
   step, or for ZeRO-1 in the first forward pass.
2. **The single-GPU wall at 1.4B was the optimizer step, not the activations.** PyTorch's default foreach AdamW
   adds a 4 B/param temporary; fused AdamW removes it and trains 1.4B with FP32 master weights. Checkpointing
   could not have helped.
3. **The interconnect decides whether data parallelism scales**: efficiency 0.03–0.06 on PCIe and 0.83–0.95 on
   NVLink for the same configurations; the network roofline puts every E5 point left of its ridge and every E6
   point right of it.
4. **An α-β model fitted on a three-minute collective benchmark predicted the scaling overhead** within
   4–25% on PCIe.
5. **The ranking of sharding modes flipped with the interconnect.** DDP repeats the AdamW step on every GPU
   (an Amdahl serial term, 46 ms vs FSDP's 11.6 ms) that only shows once communication is cheap.
6. **Mixed precision was a speed technique, not a memory technique** here: 2.02× faster, no peak saving at 1B,
   held below more by the unchanged FP32 optimizer step, casts and launch gaps.
7. **Full checkpointing cost +14–16%, not +33%**, because PyTorch skips each block's last GEMM in the recompute
   (+21.5% FLOPs) and the optimizer step dilutes it.
8. **"Small micro-batches slide down the roofline" did not hold at sequence length 2,048**: GEMMs ran at
   88–101% of the roof with one sequence; larger micro-batches help only through fixed per-micro-batch costs.
9. **Gradient accumulation and fused AdamW trade the same 4 B/param**: which configurations fit depends on the
   batch regime.
10. **FSDP's communication volume differed from the 1.5× rule of thumb**: 0.95× DDP's bytes without
    accumulation, 2.3× with it, because FSDP re-gathers parameters for every micro-batch.
11. **Pure BF16 is fastest and smallest but drifts** (26× the noise floor at 500 steps); 8-bit AdamW keeps FP32
    master weights within 2.3× the floor.
12. **CPU offload removes the GPU limit at a large price**: Pythia-12B on one GPU at 72 s per step; 12× slower
    than sharding without offload at 6.9B.
13. **Datasheets mislead**: one A100 was only 1.27× an RTX 4090 on this job, because FlashAttention at head
    dimension 256, casts and LayerNorm did not speed up.

---

## 6. What each technique costs

**Memory against throughput** (Pythia-1B, one RTX 4090, sequence 2,048; throughput relative to the
technique's own reference on the same pod):

| Technique | Memory effect | Throughput effect |
|---|---|---|
| BF16 AMP | no peak saving at micro-batch 1 (optimizer step sets it) | 2.02× FP32 (1.60× TF32) |
| Pure BF16 | −50% of the peak | 2.86× FP32; loss drifts +0.9% at 1,000 steps |
| Full checkpointing | largest micro-batch 2 → 6 | +13.6% to +16% step time |
| Gradient accumulation (24 sequences) | +4.05 GB under micro-batches 2..k | +43–52% at micro-batch 1 (amortises the optimizer) |
| Fused AdamW | removes the 4 B/param step temporary | +28% without accumulation, +1.3% with it |
| 8-bit AdamW | −6 B/param of optimizer state | +1.6% at global batch 24; loss within 2.3× the noise floor |

**Cost per million training tokens** (Runpod on-demand: $0.89/h per RTX 4090, $2.19/h per A100 SXM;
computed in [`common/analysis.py`](common/analysis.py)):

| Configuration (Pythia-1B unless stated) | GPUs | Tokens/s | $ / M tokens |
|---|---|---|---|
| FP32 + AdamW, micro-batch 1 (baseline) | 1× RTX 4090 | 5,230 | 0.047 |
| AMP + fused AdamW, global batch 24 (fastest without drift) | 1× RTX 4090 | 16,197 | 0.015 |
| Pure BF16 + 8-bit AdamW, global batch 24 (drifts) | 1× RTX 4090 | 19,958 | 0.012 |
| DDP, p = 4, PCIe | 4× RTX 4090 | 2,990 | 0.33 |
| DDP, p = 4, NVLink | 4× A100 | 53,207 | 0.046 |
| FSDP grad-op, p = 4, NVLink | 4× A100 | 60,068 | 0.041 |
| Pythia-6.9B, FSDP full + pure BF16 | 4× A100 | 11,700 | 0.21 |
| Pythia-12B, FSDP full + CPU offload | 1× A100 | 28.6 | 21 |

**Scaling** (Pythia-1B, AMP + full checkpointing; strong scaling at global batch 8, median of 3 repeats):

| | 4× RTX 4090, PCIe (E5) | 4× A100, NVLink (E6) |
|---|---|---|
| Collective bandwidth at p = 4 | 1.27–1.47 GB/s (host-routed, no P2P) | 156–177 GB/s (NV12 links) |
| Strong-scaling efficiency, p = 4 | 0.033–0.059 | 0.83–0.95 |
| Weak-scaling efficiency, p = 4 | 0.052–0.12 | 0.97–1.01 |
| Communication | 86–98% of each step exposed | 47–90% hidden behind compute |
| Karp–Flatt serial fraction, p = 4 | 5.3–9.9 (overhead that grows with p) | 0.017–0.067 (a true serial part) |

---

## 7. The memory model

[`common/memory_model.py`](common/memory_model.py) adds up what is alive at each moment memory can peak
(inside the forward pass, at the start of backward, at the optimizer step) and takes the largest. Which peak
wins is itself a result: it decides which technique can help.

- **Model state**: 16Ψ bytes for FP32 + AdamW (4 weights + 4 gradients + 8 Adam); the coefficients change per
  technique as in the table in §3.
- **Activations**: Korthikanti et al.'s `s·b·h·(34 + 5·a·s/h)` bytes per layer, without the attention-score
  term (FlashAttention never stores it).
- **Logits**: 12 bytes per logit in FP32 at the start of backward: 1.24 GB per 2,048-token sequence with a
  50,304-token vocabulary, as large as a small model's activations.
- **Optimizer-step temporary**: 4 B per FP32 parameter for PyTorch's default foreach AdamW (found by E0).

Run `uv run python -m common.memory_model --set precision=fp32` for a predictions table. Every result JSON
also stores the prediction for its exact configuration under `prediction`.

**How it was refined.** Five corrections, each forced by a measured gap and then tested on the next
experiment's unseen configurations:

| When | What changed, and why | How it held afterwards |
|---|---|---|
| after E0 | Added the foreach AdamW temporary; gradients no longer counted during forward/backward (freed after each step) | every E0/E1 peak within 0.07 GB |
| after E2 | Checkpointed blocks do not keep autocast's weight copies; the peak can move into the loss | E3, out of sample: every peak within 0.2 GB, every boundary right |
| after E4 | Smaller loss tensors in BF16-weight modes; 8-bit block scales | E7: pure-BF16 FSDP peaks within 0.02 GB |
| before E5 | FSDP with accumulation keeps unsharded FP32 gradients | confirmed by E5 to the GB |
| after E5 | DDP with accumulation holds two gradient copies; FSDP's loss-time and end-of-backward peaks | all 74 E5 peaks within 0.16 GB; E7: 22 of 22 outcomes |
| after E7 | **Not refined**: offload's GPU peak 0.9–2.5 GB above the model; host RAM 20% above 16 B/param at 12B | documented as known gaps; no result depended on them |

---

## 8. Methodology

**Measurement protocol** (identical in every experiment; [`common/train.py`](common/train.py),
[`common/sweep.py`](common/sweep.py)):

- 10 warm-up steps discarded, then 30 measured steps (fewer for the largest models and boundary runs); step
  time is the **median** with its coefficient of variation, timed with a CUDA synchronisation per step.
- **One fresh process per configuration**, so cached allocator memory never leaks between runs; sweeps are
  resumable (a run whose result already exists with status `ok`/`oom` is skipped).
- Peak allocated memory overall and **per phase** (forward, backward, optimizer; second micro-batch under
  accumulation); model-state bytes counted from the tensors, per rank. The CUDA context and NCCL buffers
  (~0.65 GB per process) lie outside the allocator, which is why the effective budget is 24.6 GB of 25.3 GB.
- **Repeats** where differences are small: the scaling study runs every point three times. Elsewhere the
  step-to-step CV is 0.2–0.6%, so one run suffices for effects of 2× or 15%.
- **Out-of-memory boundaries**: largest micro-batch by four-step probe runs; largest model by full runs on
  **both sides** of every predicted boundary, so each boundary is measured, not inferred. From E4 on, every run
  uses `expandable_segments`, applied and verified by the harness.
- **Validity of short runs**: in E2, two 1,500-step runs matched their 30-step counterparts within 0.25% and
  0.36%; in E6 a 300-step run matched within 0.9%.
- Every result records the full configuration, the git commit, the Runpod pod ID and GPU telemetry.

**Correctness.** Each technique must compute the same step, or an acceptable approximation. Because
floating-point addition is not associative, every comparison is made against a **noise floor**: the same
configuration run twice with the same seed, weights and batches. Accumulation and checkpointing: 10 steps;
precision modes: 200 steps, plus 1,000-step drift runs; optimizer variants: 500 steps; sharding modes
against one GPU in FP32 and BF16.

**Metrics.** Tokens/s; MFU = (6N + 12·L·h·s) · tokens/s ÷ (p · peak), against the datasheet peak (165.2 TFLOP/s
BF16 and 82.6 FP32 on an RTX 4090, 312 BF16 on an A100) and against the pod's calibrated peak ([`common/metrics.py`](common/metrics.py));
HFU, which also counts recomputed FLOPs; memory saved per percent of throughput lost; $ per million tokens;
strong/weak scaling efficiency; Karp–Flatt serial fraction.

**Profiling evidence.** Profiling runs live in separate configs (`profile.yaml`, `nsys.yaml`, `evidence.yaml`)
whose results go to `results/profiling/` or `results/nsys/`, so they never mix with timing results; timings
always come from runs with the profiler off. Each raw output is summarised **on the pod** right after it is
written, and only the small summary is committed:

| Raw output (gitignored; on [Google Drive](https://drive.google.com/drive/folders/1qGTZ8O2--1FvIJuc0sVntmS5SuLKcZgG)) | Summary (committed) | Contents |
|---|---|---|
| torch.profiler trace | `profiles/<run>_rank<r>.profile.json` | GPU ms per step by kernel category and phase; GPU idle and the data-loading check; exposed communication; operator roofline |
| CUDA memory snapshot | `profiles/<run>_rank<r>.memtimeline.json` | allocated memory over time, persistent vs transient, largest allocations at the peak |
| `.nsys-rep` | `profiles/nsys/<run>_*.csv` | `nsys stats`: kernels, CUDA API, memcpy, NVTX ranges |

Every run also samples `nvidia-smi` (clocks, temperature, power, throttle reasons;
[`common/telemetry.py`](common/telemetry.py)). **Nsight Compute is blocked on Runpod** (`ERR_NVGPUCTRPERM`), so
kernels are placed on an operator roofline from their measured times, FLOPs and bytes computed from recorded
tensor shapes, and the pod's calibrated ceilings. Re-summarise a raw file by hand with
`python -m common.profile_analysis <trace>` or `python -m common.snapshot_analysis <pickle>`.

---

## 9. Hardware and software

All GPU work ran on Runpod Secure Cloud pods rented by the hour; a Mac was used only for editing, CPU tests
and analysis. Every pod ran the same image, and `setup.sh` recorded the versions on each
(`hardware/<pod-type>/<pod-id>/software.txt`): identical on all nine pods.

| Component | Version |
|---|---|
| Container image | `runpod/pytorch:2.1.0-cu1281-torch291-ubuntu2404` |
| Python, PyTorch | 3.12.3, 2.9.1+cu128 |
| CUDA, cuDNN, NCCL | 12.8, 9.10.2, 2.27.5 |
| transformers, bitsandbytes | 4.57.6, 0.50.2 |
| Nsight Systems | 2025.6.3 |

| Pod | Used for | GPUs | Host CPU | BF16 TFLOP/s (calibrated) | HBM GB/s | Host→GPU GB/s |
|---|---|---|---|---|---|---|
| `2vehn25g8xav8x` | rejected (slow CPU) | 1× RTX 4090 | AMD EPYC 7B13 | 163 | 919 | 22.9 |
| `d55fcxr8rggur9` | E0 | 1× RTX 4090 | Intel Xeon Gold 6133 | 166 | 920 | 6.2 |
| `i59ofmlojollar` | E1 | 1× RTX 4090 | Intel Xeon Gold 6133 | 167 | 920 | 7.9 |
| `dngym7fiq7xme8` | E2 | 1× RTX 4090 | AMD EPYC 7K62 | 171 | 920 | 13.4 |
| `myx9c5tr4hxhea` | E3 | 1× RTX 4090 | Intel Xeon Gold 6133 | 167 | 920 | 7.9 |
| `iiyefr7o4b33eg` | E4 | 1× RTX 4090 | AMD Threadripper 7960X | 169 | 920 | 26.6 |
| `hu58t50afe96u7` | E5 | 4× RTX 4090, PCIe, no P2P | AMD EPYC 7452 (2 sockets) | 161–166 | 943 | 22.3 |
| `xz60d4jibj3lac` | E6 | 4× A100 SXM 80 GB, NVLink | Intel Xeon Platinum 8470 | 270–272 | 1,758 | 25.8 |
| `cxugow1fr9kffr` | E7 | 4× A100 SXM 80 GB, NVLink | AMD EPYC 7742 (1 TB RAM) | 251–260 | 1,764 | 25.4 |

**Calibration and acceptance check** ([`common/calibrate.py`](common/calibrate.py), run by `setup.sh` at the
start of every session). Measures the pod's own ceilings (best of six GEMM shapes per dtype, HBM bandwidth,
pinned host↔GPU bandwidth, also under load) and its host CPU speed, then **rejects** the pod if it fails:
≤ 20 µs CPU time per GPU-op launch and ≤ 200 ns per Python loop iteration; for offload sessions ≥ 20 GB/s
pinned host→GPU on every GPU and enough host RAM; for E6/E7 NVLink between every GPU pair. The check exists
because the first pod had a CPU ten times slower than normal (38 µs per launch), which left the GPU idle 93%
of the time on Pythia-160M.

**Controlling for hardware variation.** Every comparison a conclusion rests on is between runs on the same pod
in the same session. Repeated configurations agreed across pods (E1 vs E0 within 1–1.5% in step time, identical
memory; E7's DDP vs E6 within 0.7%). Per-pod details (specs, topology, calibration, collective benchmarks) are
in [`hardware/`](hardware/README.md).

---

## 10. Repository layout

```
common/                 the shared harness: every experiment measures the same way
  config.py             RunConfig: every switch a run can set (model, precision, checkpointing, parallel, ...)
  train.py              one configuration -> one result JSON (timing, memory per phase, MFU/HFU, losses)
  sweep.py              runs an experiment YAML, each run in a fresh process (torchrun if nproc > 1); resumable
  model.py              Pythia on the meta device, deterministic per-name init, checkpointing wrappers, causal SDPA
  precision.py          precision modes, autocast, GradScaler, master weights, fused and 8-bit AdamW
  parallel.py           DDP, ZeRO-1, FSDP2 (grad-op / full / CPU offload), memory_cap_gb
  memory_model.py       analytical memory predictions (§7)
  comm_model.py         α-β communication model: predicted communication time per step and mode
  comm_bench.py         collective bandwidth benchmark, fitted with the α-β model
  metrics.py            memory accounting, FLOPs, MFU / HFU
  calibrate.py          per-pod hardware calibration + acceptance check
  env.py                environment capture (git commit, pod ID, versions) stored in every result
  threads.py            CPU threads from the pod's real allocation (cgroup quota / RUNPOD_CPU_COUNT)
  hostmem.py            host RSS / cgroup memory sampling for the offload runs
  telemetry.py          nvidia-smi clocks / temperature / power / throttling sampled during every run
  profiling.py          NVTX + record_function ranges, torch.profiler, CUDA memory snapshots, nsys capture range
  profile_analysis.py   trace -> GPU time by category / phase, data-loading check, operator roofline
  trace_analysis.py     exposed communication from profiler traces
  snapshot_analysis.py  memory snapshot -> persistent vs transient timeline, largest allocations at the peak
  profile_report.py     plots + tables from the profiling evidence (called by every analyze.py)
  analysis.py           shared plotting / table helpers, $ per million tokens
  data.py, prepare_data.py   deterministic batches from a uint16 memmap; one-off tokenisation
E0_baseline/ ... E7_max_model/   one folder per experiment (see below)
hardware/<pod-type>/<pod-id>/    specs, topology, calibration, collective bandwidth of every pod
report/                 the report: main.typ + sections/*.typ (Typst), template.typ, refs.bib, fonts/ (also on Drive),
                        build.sh, build_figures.py (cross-experiment figures -> figures/), main.pdf
scripts/                push/pull code and results, sync to the volume, stop the pod, capture hardware,
                        pod_env.sh (loads the pod environment), check_bnb.py, bench_optimizer.py
smoke/                  GPU smoke test for a new pod type: every GPU path on Pythia-160M, PASS/FAIL (~4 min)
setup.sh                pod bootstrap: packages, data, Nsight Systems, threads, calibration + acceptance
tests/                  CPU tests of the harness (pytest): equivalence of precision, checkpointing,
                        accumulation and sharding paths; profiling summaries; E5–E7 configs and analysis
pyproject.toml, uv.lock local environment (uv); requirements-pod.txt: pinned packages for the pod
```

**Anatomy of an experiment folder** (`E<n>_<name>/`):

| Path | What it is |
|---|---|
| `README.md` | question, prediction (written before running), setup, method, reproduce, results, analysis, conclusion |
| `configs/*.yaml` | sweeps: a `base` config, `variants`, optional `grid`, `repeats`, `nproc`, `nsys`, `search` (format documented at the top of [`common/sweep.py`](common/sweep.py)) |
| `run.sh` | runs the whole experiment on a pod; the header gives the pod type, `setup.sh` flags and expected GPU time |
| `analyze.py` | `results/` → `plots/*.png` + `results/*.md` tables; run on the Mac |
| `results/*.json` | one file per run (see below); `results/*.md` are the generated tables (`summary.md` first) |
| `results/logs/` | each run's resolved config and `nvidia-smi` samples; `probes/` for boundary searches; `profiling/`, `nsys/` for evidence runs |
| `profiles/` | small summaries of traces and snapshots (raw files gitignored, on Google Drive) |
| `plots/` | every figure the README and report use (copy on [Google Drive](https://drive.google.com/drive/folders/15o8h1lfbQmISxbE-2_ORxTHerf_7ewvx)) |

**A result JSON** (e.g. [`E0_baseline/results/pythia-1b.json`](E0_baseline/results/pythia-1b.json)) holds:
`config` (every RunConfig field), `status` (`ok` / `oom` / ...), `timing` (median, IQR, CV of step time),
`throughput`, `flops` (MFU/HFU against datasheet and calibrated peaks), `memory` (peak allocated/reserved,
`phases_gb`), `model_state_bytes`, `params`, `prediction` (the memory model's numbers for this exact config),
`losses`, `grad_norms`, `step_times_s`, `gpu_telemetry`, and `env` (git commit, pod ID and type, versions).

> **Provenance note.** The GPU runs were made before the code was first committed, so every result records the
> initial commit (`5d16661`) with `git_dirty: true`. A run is identified by its pod ID, date and full stored
> configuration, not by that field. The git history shows how the harness and each experiment were built.

---

## 11. Reproducing the results

### On a laptop (no GPU needed)

Everything except the GPU runs: tests, every table and figure from the committed results, and the report.

```bash
uv sync --all-extras          # Python 3.12, torch 2.9.1 (CPU/MPS), transformers, analysis tools
```

```bash
uv run pytest                 # CPU tests of the harness
```

```bash
uv run python E2_checkpointing/analyze.py     # any experiment: results/ -> plots/ + results/*.md
```

```bash
uv run python report/build_figures.py         # cross-experiment figures in report/figures/
```

```bash
bash report/build.sh          # report/main.pdf (needs Typst); `final` fails on any #todo, `watch` rebuilds on save
```

```bash
uv run python -m common.prepare_data --out data/wikitext103_pythia.bin   # ~50 M tokens, once (needed for GPU runs)
```

A quick smoke run of any experiment on a tiny model on the CPU:

```bash
uv run python -m common.sweep E2_checkpointing/configs/correctness.yaml --set model=tiny data=synthetic device=cpu seq_len=128 measure_steps=3
```

### On a Runpod pod

Pods: image `runpod/pytorch:2.1.0-cu1281-torch291-ubuntu2404`, Secure Cloud, container disk 40 GB (50 GB
multi-GPU), no pod volume, global volume `hpc_data` mounted at `/workspace`, port 22/tcp. One session is:
deploy → push code → set up → smoke test (new pod type) → run → sync → pull → terminate → analyse.

```bash
# From the Mac: copy the working tree to the pod (direct TCP SSH details from the Runpod console)
export HPC_SSH_KEY=~/.runpod/ssh/runpodctl-ssh-key
bash scripts/push_to_pod.sh <pod-ip> <ssh-port>

# On the pod
cd /root/hpc-capstone
bash setup.sh                           # flags per experiment below; exit 2 = pod rejected: redeploy
bash smoke/run.sh                       # first session on a new pod type: PASS/FAIL of every GPU path
tmux new -d -s run 'bash E0_baseline/run.sh > /root/run_E0.log 2>&1'   # resumable; loads the env itself
bash scripts/sync_to_volume.sh          # durable copy of results on the volume

# From the Mac: pull results (small files), terminate the pod, analyse
bash scripts/pull_from_pod.sh <pod-ip> <ssh-port>
uv run python E0_baseline/analyze.py
uv run python report/build_figures.py
```

| Experiment | Pod | `setup.sh` flags | Run command | GPU time (from `run.sh`) |
|---|---|---|---|---|
| E0 | 1× RTX 4090 | none | `bash E0_baseline/run.sh` | ~10 min |
| E1 | 1× RTX 4090 | none | `bash E1_precision/run.sh` | ~35 min |
| E2 | 1× RTX 4090 | none | `bash E2_checkpointing/run.sh` | ~45–50 min |
| E3 | 1× RTX 4090 | none | `bash E3_grad_accumulation/run.sh` | ~20–25 min |
| E4 | 1× RTX 4090 | none | `bash E4_composition/run.sh` | ~31 min measured |
| E5 | 4× RTX 4090 | `--require multigpu,offload --min-ram-gb 45` | `NPROCS="1 2 4" bash E5_sharding_scaling/run.sh` | ~2–2.5 h |
| E6 | 4× A100 SXM | `--require multigpu,nvlink,offload --min-ram-gb 45` | `NPROCS="1 2 4" bash E6_interconnect/run.sh` | ~50 min measured |
| E7 | 4× A100 SXM | `--require multigpu,nvlink,offload --min-ram-gb 250` | `NPROCS="1 2 4" bash E7_max_model/run.sh` | ~47 min measured |

Every `run.sh` accepts `common.sweep` options, e.g. `--dry-run` (list every run) or `--only 'corr_*'`.
Upload the tokenised dataset to the volume once, from a running pod (the volume refuses `rsync -a` / `scp -p`
metadata, so write in place):

```bash
rsync -r --inplace -e "ssh -p <port> -i $HPC_SSH_KEY" data/wikitext103_pythia.* root@<ip>:/workspace/data/
```

To regenerate a profile figure from the raw traces, copy an experiment's folder from Google Drive back to
`<experiment>/profiles/raw/` and run its `analyze.py`. The raw files also open directly: profiler traces in
Perfetto, `.nsys-rep` in Nsight Systems, memory snapshots in PyTorch's memory viewer.

---

## 12. Challenges

| Problem | How it was detected | What was done |
|---|---|---|
| A rented host with a CPU ten times slower than normal (38 µs per kernel launch) | Pythia-160M's GPU idle 93%; 410M and 1B took the same step time | Per-pod calibration with an acceptance check on CPU speed before every session |
| The Hugging Face attention path built an explicit causal mask, which prevents FlashAttention | First GPU profile showed SDPA's memory-efficient kernel, and a mask rebuilt on the CPU each forward | Mask-free causal SDPA path, tested equal to the masked path; FlashAttention confirmed by kernel name (`flash_fwd_kernel`) |
| `PYTORCH_ALLOC_CONF=expandable_segments:True` silently ignored by PyTorch 2.9.1 | A run meant to use it reproduced the default allocator's OOM to the byte | The harness sets it through the runtime API and fails any run where it is not in force |
| A configuration passed its two-step probe, then OOMed at step 3 | 1.74 GiB reserved but free, no block large enough: fragmentation | Four-step probes; `expandable_segments` on every run from E4; boundaries measured by full runs |
| Nsight Compute unavailable in Runpod containers | `ncu` fails with `ERR_NVGPUCTRPERM` | Operator roofline from recorded shapes and calibrated ceilings |
| First calibrated FP32 ceiling too low (model GEMMs reached 112% of it) | Roofline points above the roof | Calibration takes the best of six GEMM shapes; E0 quotes datasheet MFU |
| The PyTorch profiler marks every step twice (CPU and GPU), halving per-step times | Exposed-communication numbers inconsistent with step times (E5) | Step windows taken once in `common/trace_analysis.py`; E5 tables recomputed from raw traces |
| No peer-to-peer transfers between RTX 4090s | NCCL log: "P2P is disabled"; 1.47 GB/s at four GPUs | Measured and modelled rather than avoided; E6 repeated the study on NVLink |

---

## 13. Limitations and future work

**Limitations.** One sequence length (2,048) and mostly micro-batch 1. No training to convergence (numerics
checked over 10–1,000 steps on small models). Nsight Compute unavailable, so kernel efficiency comes from an
analytical roofline with byte counts as lower bounds. NCCL left at its defaults on both multi-GPU pods. Two
known gaps in the memory model after E7 (offload's block working set, host RAM at 12B), neither of which
changed a result. Different host machines for the two A100 sessions; offload speed depends on the host.

**Future work.** Chunked or fused cross-entropy, to remove the logits limit on the micro-batch; stochastic
rounding or compensated summation for pure BF16, to keep its speed without the drift; NCCL tuning
(`NCCL_PROTO=Simple`) on the PCIe RTX 4090s; offload on a host with more memory bandwidth, and a measurement of
its host-memory limit (extrapolated at about 50B parameters on 1 TB); tensor or pipeline parallelism.

---

## 14. Where to find what

| If you want… | Look at |
|---|---|
| The full argument, with figures and references | [`report/main.pdf`](report/main.pdf) (sources in [`report/sections/`](report/sections)) |
| One experiment's prediction, raw numbers and analysis | `E<n>_*/README.md`, then `E<n>_*/results/summary.md` |
| The generated tables the report quotes | `E*/results/*.md` (e.g. `E4_composition/results/max_model.md`, `E5_sharding_scaling/results/scaling.md`) |
| The headline ladder | [`report/figures/max_model_ladder.md`](report/figures/max_model_ladder.md), [`headline.md`](report/figures/headline.md) |
| A single run's every number | `E*/results/<run>.json` |
| Exactly which runs an experiment made | `E*/configs/*.yaml` and `E*/run.sh` |
| How memory is predicted | [`common/memory_model.py`](common/memory_model.py) |
| How a step is timed and memory measured | [`common/train.py`](common/train.py), [`common/metrics.py`](common/metrics.py) |
| What a pod looked like | `hardware/<pod-type>/<pod-id>/` ([format](hardware/README.md)) |
| Profiling summaries / raw traces | `E*/profiles/` / [Google Drive](https://drive.google.com/drive/folders/1qGTZ8O2--1FvIJuc0sVntmS5SuLKcZgG) |
| Every experiment figure / the report fonts | `E*/plots/`, `report/fonts/` / Google Drive: [plots](https://drive.google.com/drive/folders/15o8h1lfbQmISxbE-2_ORxTHerf_7ewvx), [fonts](https://drive.google.com/drive/folders/18TfPE3O0rhvzaXnPQa1QEbU29JA1fsUE) |

---

## 15. Use of AI tools

Claude Code (Anthropic) was used throughout: to plan the experiments, implement and test the harness,
drive the GPU sessions, analyse results and draft documentation and the report. The experimental
decisions, the review of every result and the final responsibility for the content are the author's.
