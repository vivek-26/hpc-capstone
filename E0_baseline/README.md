# E0 — Baseline: FP32 + AdamW on one GPU

> Status: **run 21 Nov 2026** on pod `d55fcxr8rggur9` (1× RTX 4090, Secure Cloud, Intel Xeon Gold 6133 host). Sections 6–8 drafted from `results/` and `plots/`; numbers come from those files.

> Figures: the images in this README are in [`plots/`](plots/). The submitted ZIP leaves that folder out to stay under the 10 MB upload limit, so if they don't display, they are on Google Drive: [E0 plots](https://drive.google.com/drive/folders/1xSyFV7UczmxIUqcIyokDjcSJqRo2wevo).

## 1. Question
Where does memory go when training naively (FP32 weights, FP32 AdamW), and where is the out-of-memory wall on a 24 GB GPU?

## 2. Hypothesis / prediction (written before running)
Model state is 16 B/param (4 weights + 4 grads + 8 Adam) before any activation.

| model | params | predicted state | predicted peak (seq 2048, mb 1) |
|---|---|---|---|
| Pythia-160M | 0.16 B | 2.6 GB | 5.1 GB |
| Pythia-410M | 0.41 B | 6.5 GB | 11.1 GB |
| Pythia-1B | 1.01 B | 16.2 GB | 22.0 GB (borderline on 24 GB) |
| Pythia-1.4B | 1.41 B | 22.6 GB | 30.7 GB → **must OOM** |

Logits are a surprisingly large share: seq 2048 × vocab 50k × ~12 B ≈ 1.2 GB per sequence.

Predictions come from `common/memory_model.py`; every result JSON also stores the
prediction for its exact configuration under `prediction`.

## 3. Setup
1× RTX 4090 (24 GB), Secure Cloud. FP32 (TF32 off), SDPA attention, seq 2048, micro-batch 1, no checkpointing.
Hardware details: `hardware/<pod-type>/<pod-id>/` (linked from each result's `env.pod_id`).
Software: `runpod/pytorch:2.1.0-cu1281-torch291-ubuntu2404` (PyTorch 2.9.1, CUDA 12.8), versions in each result's `env`.

## 4. Method
`configs/ladder.yaml`: 10 warm-up + 30 measured steps per model. `configs/evidence.yaml`: a CUDA memory snapshot (3 steps) and a torch.profiler trace of Pythia-410M (evidence only, not timing).
Measurement protocol (the same in every experiment; top-level README, `common/train.py`). Warm-up steps discarded, median and IQR of the measured steps,
peak memory overall and per phase, model-state bytes counted from the tensors, one fresh process
per configuration. Timing never comes from profiled runs.

Evidence (not timing): `configs/evidence.yaml` runs are summarised on the pod: the memory snapshot becomes `profiles/snapshot_410m_rank0.memtimeline.json` (plotted as `plots/memory_timeline_snapshot_410m.png`: persistent weights + optimizer state vs transient activations, and the largest allocations at the peak), and the profiler trace becomes `profiles/profile_410m_rank0.profile.json` (GPU time by category and phase, operator roofline, and the data-loading check: GPU idle time while the next batch is loaded; the data design is in `common/data.py`).
Every result also records GPU clocks, temperature, power and throttle reasons sampled by `nvidia-smi` during the run (`common/telemetry.py`), and its cost in $ per million tokens.

## 5. How to reproduce
```bash
bash E0_baseline/run.sh
```
Analysis (on the Mac, after `bash scripts/pull_from_pod.sh <ip> <port>`):
```bash
uv run python E0_baseline/analyze.py
```

## 6. Results

Pod `d55fcxr8rggur9`: RTX 4090 calibrated at 165.6 TFLOP/s BF16, 54.2 TFLOP/s FP32 (8192² matmul),
920 GB/s; host CPU 8.4 µs per GPU op launch (passes the acceptance check of `common/calibrate.py`). FP32 weights and AdamW, TF32 off,
SDPA attention, sequence 2048, micro-batch 1. 10 warm-up + 30 measured steps per model.

| model | params | status | peak allocated | predicted | weights / grads / AdamW state | step (median) | CV | tokens/s | MFU datasheet / calibrated |
|---|---|---|---|---|---|---|---|---|---|
| Pythia-160M | 0.16 B | ok | **4.51 GB** | 4.47 GB | 0.65 / 0.65 / 1.30 GB | 78 ms | 0.3% | 26,141 | 0.31 / 0.47 |
| Pythia-410M | 0.41 B | ok | **9.57 GB** | 9.52 GB | 1.62 / 1.62 / 3.24 GB | 193 ms | 0.6% | 10,623 | 0.35 / 0.54 |
| Pythia-1B | 1.01 B | ok | **20.3 GB** | 20.2 GB | 4.05 / 4.05 / 8.09 GB | 391 ms | 0.3% | 5,230 | 0.40 / 0.60 |
| Pythia-1.4B | 1.41 B | **OOM** | 24.7 GB when it failed | 28.3 GB | (22.6 GB predicted) | — | — | — | — |

Full table (incl. $ per million tokens, clocks, temperatures): `results/summary.md`.

![memory breakdown](plots/memory_breakdown.png)
![phase memory](plots/phase_memory.png)

**Memory by phase** (first measured step, GB allocated: start → peak):

| model | forward | backward | optimizer step | where the peak is |
|---|---|---|---|---|
| 160M | 1.97 → 4.09 | 3.68 → **4.51** | 2.63 → 3.28 | backward |
| 410M | 4.88 → 9.15 | 8.74 → **9.57** | 6.51 → 8.13 | backward |
| 1B | 12.17 → 17.59 | 17.18 → 18.00 | 16.22 → **20.26** | **optimizer step** |

**Memory snapshot of Pythia-410M** (first 3 steps; `results/memory_timeline.md`):

![memory timeline](plots/memory_timeline_snapshot_410m.png)

**Profile of Pythia-410M** (3 profiled steps; `results/profile*.md`):

| | ms per step | share of kernel time | achieved | vs calibrated FP32 roof |
|---|---|---|---|---|
| GEMMs (forward 33.1, backward 54.1) | 87 | 46% | 40–61 TFLOP/s | 73–112% |
| Attention (memory-efficient kernel; FlashAttention does not run in FP32) | 53 | 28% | 13–14 TFLOP/s | ~25% |
| Optimizer step (foreach AdamW, all elementwise) | 32 | 17% | memory-bound | — |
| Norms, softmax/loss, copies, other elementwise | 17 | 9% | memory-bound | — |
| GPU idle in the step | 4 | 2% of the step | | |
| GPU idle while the next batch loads | 0.36 | 0.19% of the step | | |

![roofline](plots/roofline_profile_410m.png)
![profile by phase](plots/profile_phases.png)

GPU telemetry during the measured steps: SM clock 2280–2715 MHz (median 2565–2700), 387 W average,
57–67 °C, throttle reason `sw_power_cap` (the board's software power limit) on the larger models.

## 7. Analysis

**Model state is exactly 16 bytes per parameter.** Weights, gradients and AdamW state counted from the
tensors match 4 + 4 + 8 B/param to three significant figures for every model. This part of the §5
model needs no correction.

**1.4B fails where predicted, for the predicted reason.** Its model state alone is 22.6 GB of the card's
25.3 GB (23.5 GiB) capacity. It ran out while allocating a 48 MB tensor with 24.7 GB allocated (`results/pythia-1.4b.json`).
The naive FP32 wall on a 24 GB GPU is therefore between 1.0B and 1.4B parameters. That is the
"before" point for E4.

**The peak prediction is 8–14% high, and for two different reasons depending on size.**
1. *Small models (160M, 410M) peak in backward.* The model adds full gradients and full activations
   as if they coexisted, but backward frees each layer's activations as it creates that layer's
   gradients, so they overlap only partly. Activations retained after the forward pass
   (forward end − start) were 1.71 / 3.86 / 5.01 GB against predicted activations + logits of
   2.52 / 4.66 / 5.80 GB: about 0.8 GB high for every size. The logits term is the main excess:
   predicted 1.24 GB, while the snapshot shows logits-sized FP32 tensors of 412 MB (2048 × 50,304 × 4 B),
   three of them alive at the peak (one allocated in the loss function, two inside autograd).
2. *At 1B the peak is the optimizer step, which §5 does not model at all.* Each optimizer step
   temporarily adds exactly 4 B/param: +0.65, +1.62 and +4.04 GB for 160M, 410M and 1B. PyTorch's
   default AdamW ("foreach" implementation) materialises intermediate results as one full-size FP32
   temporary across all parameters. At 1B, weights + grads + AdamW state (16.2 GB) plus this 4 GB
   temporary exceeds the activation peak in backward (18.0 GB). The prediction for 1B came out close
   (22.0 vs 20.3 GB) only because the two errors partly cancel. Implication for later experiments:
   peak memory has an `optimizer temporary` term of ~4 B/param, which fused AdamW (`fused_adam: true`)
   should remove. That is a cheap memory win to test in E4.

   **Model updated after E0 (22 Nov):** `common/memory_model.py` now includes this temporary
   (4 B/param for FP32 parameters, 2 for `bf16_pure`, sharded under ZeRO-1/FSDP, zero for fused or
   8-bit AdamW and CPU offload). It predicts the optimizer-step peak to within 0.03 GB:

   | model | predicted optimizer-step peak (16 + 4 B/param) | measured |
   |---|---|---|
   | 160M | 3.25 GB | 3.28 GB |
   | 410M | 8.11 GB | 8.13 GB |
   | 1B | 20.24 GB | 20.26 GB |

   The term matters wherever activations are small: checkpointed runs (E2, E4) and large
   models at micro-batch 1. Tables now use the current model; the prediction made at run time is kept
   as `pred_peak_asrun_gb`.

   **Model updated again before E2 (22 Nov): gradients are not alive during forward/backward.** Item 1
   above was the right symptom with the wrong cause. The harness frees every gradient after the step
   (`zero_grad(set_to_none=True)`), so the forward pass starts from weights + AdamW state only (12.17 GB
   on 1B, phase data), and the backward peak comes right at its start, when every activation and the
   loss-gradient tensors are alive and no gradient exists yet. Measured as backward peak − forward start,
   activations + logits are 2.54 / 4.69 / 5.83 GB, against 2.52 / 4.66 / 5.80 GB predicted: the
   activation formula and the 12 B/element FP32 logits term (the three 412 MB tensors in the snapshot)
   were right all along; the excess was the 4 B/param of gradients the old model added. Corrected peaks:
   4.47 / 9.52 / 20.24 GB predicted vs 4.51 / 9.57 / 20.26 GB measured (all within 0.05 GB, slightly
   under); 1.4B is still predicted to OOM (28.3 GB). Gradients do stay alive through forward/backward
   under gradient accumulation (E3) and in DDP/ZeRO-1 buckets (E5), and the model keeps them there.
   Measurements are unchanged; nothing was re-run.

**Allocator overhead.** Reserved minus allocated was 0.35 / 1.36 / 0.93 GB (8% / 14% / 5%), the caching
allocator's free blocks and fragmentation. Device-level use (`nvidia-smi` view, incl. ~0.5 GB of CUDA
context) was 5.4 / 11.4 / 21.7 GB.

**Throughput.** Step time grows roughly in proportion to parameters (78 → 193 → 391 ms) and MFU rises
with size (0.31 → 0.40 of the 82.6 TFLOP/s datasheet FP32 peak). Larger GEMMs run closer to peak, and
fixed per-step costs (launch overhead, small kernels) matter less. Step time is very stable (CV 0.3–0.6%),
so a single 30-step measurement is enough here (short steady-state runs; `common/train.py`). The profile of 410M shows the FP32 baseline is
GPU-bound (GPU idle only 2% of the step), and the data loader costs nothing: the GPU waits 0.36 ms per
step (0.19%) for the next batch, which confirms the data design (pre-tokenised memory-mapped file, `common/data.py`).

**Where the FP32 step goes (410M).** GEMMs take 46% of kernel time and run at 40–61 TFLOP/s, the
compute ceiling for FP32 without Tensor Cores. **Attention takes 28%, but runs at only ~14 TFLOP/s,
a quarter of the roof**: FlashAttention does not support FP32, so SDPA uses its memory-efficient
kernel, which is far less efficient in FP32. The optimizer step takes 17% and is purely
memory-bound: seven foreach elementwise passes over all parameters (`_foreach_addcdiv_`, `_lerp_`,
`_sqrt`, ...). Mixed precision (E1) should help the GEMMs and attention (Tensor Cores, FlashAttention)
but not the optimizer step, which stays in FP32. That is one reason to expect less than the GEMM
speed-up end to end.

**Caveats on the efficiency numbers.**
- *"MFU (calibrated)" is overstated for FP32 in E0.* Several of the model's own GEMMs reach 101–112% of
  the calibrated FP32 ceiling (54.2 TFLOP/s). That ceiling came from one 8192² matmul, which clocks
  lower under the power cap than the model's smaller GEMMs. TF32 was verified off. **Quote the datasheet
  MFU (0.31–0.40) for E0.** From 22 Nov, calibration takes the best of six square and transformer-shaped
  GEMMs (`common/calibrate.py`), so pods calibrated from E1 on have a realistic ceiling. Pod 4 is gone,
  so E0's calibrated MFU cannot be corrected after the fact; E1 re-measures FP32 (410M, 1B) on its own
  pod with the new calibration.
- *Points above the bandwidth line in the roofline* are small tensors served from the 4090's 72 MB L2 cache.
- *Power cap.* The larger runs hit the board's software power limit (`sw_power_cap`) and clocks varied
  2280–2715 MHz. This is how the card behaves under sustained FP32 load; the long validation runs in
  E2 will show whether it drifts.

## 8. Conclusion and limitations

Naive FP32 + AdamW training of Pythia on a 24 GB RTX 4090 fits up to ~1B parameters (20.3 GB peak)
and fails at 1.4B, whose model state alone (22.6 GB at 16 B/param) nearly fills the card. Measured
model state matches 16 B/param exactly. The first peak prediction was 8–14% high: it counted
gradients as alive during forward/backward (they are freed after every step), and it missed the optimizer
step's 4 B/param temporary, which sets the peak at 1B. With both corrected (22 Nov), the model predicts
every E0 peak within 0.05 GB. The FP32 step is GPU-bound and spends 28% of its kernel time in attention at a
quarter of the roof, which mixed precision should fix. Limitations: one pod and one sequence length;
pod 4's calibrated FP32 ceiling understates achievable GEMM throughput (quote datasheet MFU; fixed for later pods); the
1.4B result is a single OOM, not a measured breakdown. Raw files (torch.profiler trace, CUDA memory snapshot + HTML viewer) are not in the repository (`profiles/raw/` is gitignored); they are
archived on Google Drive: [E0 raw traces](https://drive.google.com/drive/folders/15L62-SiEcl-o6G6D-nxUj8OO0dKkKLGY). To regenerate the profile figures from them, copy that folder to `profiles/raw/` and run `analyze.py`.
