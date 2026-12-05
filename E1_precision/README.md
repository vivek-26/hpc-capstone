# E1 — Mixed precision

> Status: **run 22 Nov 2026** on pod `i59ofmlojollar` (1× RTX 4090, Secure Cloud). All 27 runs ok. Sections 6–8 drafted.

> Figures: the images in this README are in [`plots/`](plots/). The submitted ZIP leaves that folder out to stay under the 10 MB upload limit, so if they don't display, they are on Google Drive: [E1 plots](https://drive.google.com/drive/folders/10Try902Z6Mg1V4RhV22wlYs49o4g4bd8).

## 1. Question
What does each precision mode save in memory, what does it cost or gain in throughput, and does it still train like FP32?

## 2. Hypothesis / prediction (written before running)
| mode | model state (B/param) | Pythia-410M peak | Pythia-1B peak |
|---|---|---|---|
| fp32 | 16 | 11.1 GB | 22.0 GB |
| fp16_amp / bf16_amp | 16 (+2 autocast cast cache) | 9.9 GB | 21.3 GB |
| bf16_master | 16 (+2 net at the step: FP32 grads replace the freed BF16 grads) | 9.2 GB | 22.3 GB |
| bf16_pure | 8 | 6.0 GB | 11.4 GB |

Every mode also carries the foreach-AdamW step temporary (`common/memory_model.py`: 4 B/param on FP32 weights or
the FP32 master copy, 2 B/param for bf16_pure). For **bf16_master on 1B the optimizer step, not
the activations, sets the peak** (6.1 GB of step transients vs 3.3 GB of activations + logits).
(Table updated 22 Nov before the run: the model previously double-counted bf16_master's BF16
grads at the step and predicted 24.3 GB, i.e. a likely OOM.)

**Key expectation:** AMP does *not* shrink model state. It halves activation memory and uses
Tensor Cores (~2× matmul throughput; the end-to-end speedup is less than 2× because LayerNorm,
softmax, the optimizer and kernel launches are memory-bound). FP16 needs loss scaling; BF16
doesn't. Pure BF16 halves state but may drift numerically.

Predictions come from `common/memory_model.py`; every result JSON also stores the
prediction for its exact configuration under `prediction`.

## 3. Setup
1× RTX 4090. Pythia-410M and 1B, seq 2048, micro-batch 1, no checkpointing. Correctness runs on Pythia-160M with identical batches.
Hardware details: `hardware/<pod-type>/<pod-id>/` (linked from each result's `env.pod_id`).
Software: `runpod/pytorch:2.1.0-cu1281-torch291-ubuntu2404` (PyTorch 2.9.1, CUDA 12.8), versions in each result's `env`.

## 4. Method
`memory_speed.yaml` (6 modes × 2 models), `correctness.yaml` (200 steps, loss + grad norm per step), `drift.yaml` (1,000 steps; late-training effects such as drift and overflow, which short runs could miss).
Measurement protocol (the same in every experiment; top-level README, `common/train.py`). Warm-up steps discarded, median and IQR of the measured steps,
peak memory overall and per phase, model-state bytes counted from the tensors, one fresh process
per configuration. Timing never comes from profiled runs.

Evidence (not timing): `configs/profile.yaml` profiles Pythia-410M in each precision mode. The summaries give GPU time by kernel category and phase (`plots/profile_*.png`, `results/profile*.md`) and an operator roofline per mode (`plots/roofline_*.png`, `results/profile_ops.md`): which kernels are compute-bound GEMMs and which are memory-bound (LayerNorm, elementwise, Adam), i.e. why BF16 is less than 2x faster.
Every result also records GPU clocks, temperature, power and throttle reasons sampled by `nvidia-smi` during the run (`common/telemetry.py`), and its cost in $ per million tokens.

## 5. How to reproduce
```bash
bash E1_precision/run.sh
```
Analysis (on the Mac, after `bash scripts/pull_from_pod.sh <ip> <port>`):
```bash
uv run python E1_precision/analyze.py
```

## 6. Results

Pod `i59ofmlojollar` (same host type as E0's pod 4: Intel Xeon Gold 6133): RTX 4090 calibrated at
166.6 TFLOP/s BF16, 164.2 FP16, 86.6 TF32, 54.2 FP32; 920 GB/s; 8.7 µs per GPU op launch, 135 ns per
Python loop step (passes the acceptance check of `common/calibrate.py`). Sequence 2048, micro-batch 1, no checkpointing, foreach AdamW,
SDPA attention. 10 warm-up + 30 measured steps, one fresh process per run.

**Reproducibility across pods.** The FP32 runs repeat E0 on a different pod: 410M 196 ms vs 193 ms,
1B 395 ms vs 391 ms (+1–1.5%), and identical peak memory (9.57 / 20.26 GB).

### 6.1 Memory and speed

| model | mode | peak allocated | predicted | weights / grads / optimizer* | step (median) | CV | tokens/s | speed-up vs FP32 | MFU (datasheet) |
|---|---|---|---|---|---|---|---|---|---|
| 410M | fp32 | 9.57 GB | 9.52 | 1.62 / 1.62 / 3.24 | 196 ms | 0.6% | 10,464 | 1.00× | 0.35 |
| 410M | fp32 + TF32 | 9.57 GB | 9.52 | 1.62 / 1.62 / 3.24 | 160 ms | 0.2% | 12,807 | 1.22× | 0.42 |
| 410M | fp16_amp | 8.76 GB | 8.73 | 1.62 / 1.62 / 3.24 | 118 ms | 2.6% | 17,368 | 1.66× | 0.29 |
| 410M | bf16_amp | 8.76 GB | 8.73 | 1.62 / 1.62 / 3.24 | 111 ms | 2.1% | 18,385 | 1.76× | 0.30 |
| 410M | bf16_master | 8.94 GB | 8.92 | 0.81 / 0.81 / 4.86 | 107 ms | 2.2% | 19,177 | 1.83× | 0.32 |
| 410M | bf16_pure | **5.52 GB** | 5.52 | 0.81 / 0.81 / 1.62 | 87 ms | 3.3% | 23,446 | 2.24× | 0.39 |
| 1B | fp32 | 20.26 GB | 20.2 | 4.05 / 4.05 / 8.09 | 395 ms | 0.4% | 5,179 | 1.00× | 0.39 |
| 1B | fp32 + TF32 | 20.26 GB | 20.2 | 4.05 / 4.05 / 8.09 | 314 ms | 0.2% | 6,530 | 1.26× | 0.49 |
| 1B | fp16_amp | 20.26 GB | 20.2 | 4.05 / 4.05 / 8.09 | 204 ms | 0.5% | 10,033 | 1.94× | 0.38 |
| 1B | bf16_amp | 20.26 GB | 20.2 | 4.05 / 4.05 / 8.09 | 196 ms | 0.2% | 10,466 | 2.02× | 0.40 |
| 1B | bf16_master | 22.29 GB | 22.3 | 2.02 / 2.02 / 12.1 | 192 ms | 0.3% | 10,652 | 2.06× | 0.40 |
| 1B | bf16_pure | **10.14 GB** | 10.1 | 2.02 / 2.02 / 4.05 | 138 ms | 0.3% | 14,799 | 2.86× | 0.56 |

\* `bf16_master` counts its FP32 master copy (4 B/param) with the optimizer (4 + 8 = 12 B/param).
MFU is against the datasheet peak of the precision used (FP32 and TF32 82.6, FP16/BF16 165.2 TFLOP/s), so
FP32 and 16-bit MFUs are not directly comparable. Full table with calibrated MFU, $ per million tokens
and the trade-off ratio: `results/summary.md`.

![peak memory](plots/peak_memory.png)
![model state](plots/model_state.png)
![throughput](plots/throughput.png)

**Memory by phase** (first measured step, peak GB allocated):

| model | mode | forward | backward | optimizer step | peak set by |
|---|---|---|---|---|---|
| 410M | fp32 | 9.15 | **9.57** | 8.13 | backward |
| 410M | bf16_amp | 8.56 | **8.76** | 8.13 | backward |
| 410M | bf16_master | 8.55 | 8.76 | **8.94** | optimizer step |
| 1B | fp32 | 17.59 | 18.00 | **20.26** | optimizer step |
| 1B | bf16_amp | 17.61 | 17.80 | **20.26** | optimizer step |
| 1B | bf16_master | 17.66 | 17.86 | **22.29** | optimizer step |
| 1B | bf16_pure | 9.56 | 9.76 | **10.14** | optimizer step |

Peak *reserved* memory (allocator cache) is 1.4–2.7 GB above allocated for the 16-bit modes on 1B
(bf16_amp 23.91 GB, bf16_master 24.20 GB) against 0.9 GB for FP32 (21.19 GB).

### 6.2 Where the time goes (Pythia-410M, torch.profiler, 3 steps)

| kernel ms per step | fp32 | fp32 + TF32 | fp16_amp | bf16_amp | bf16_master | bf16_pure |
|---|---|---|---|---|---|---|
| GEMMs | 90.0 | 56.6 | 27.6 | 27.2 | 27.2 | 27.3 |
| attention | 53.5 (mem-efficient) | 51.5 | 8.9 (Flash) | 8.9 (Flash) | 8.8 | 8.9 |
| optimizer step (AdamW, elementwise) | 32.3 | 32.3 | 35.9 (+ scaler) | 32.3 | 38.2 (+ copies) | 16.3 |
| casts / copies (fwd + bwd) | 5.4 | 4.8 | 11.2 | 11.2 | 5.6 | 5.6 |
| norms, softmax/loss, other | 11.8 | 10.8 | 9.2 | 9.1 | 7.4 | 7.4 |
| **total kernel time** | **193** | **156** | **93** | **89** | **87** | **66** |
| unprofiled step | 196 | 160 | 118 | 111 | 107 | 87 |

GEMMs are 46% of FP32 kernel time but only 31% of BF16 AMP's. The largest single operator in BF16 AMP
is AdamW's `_foreach_addcdiv_` (7.1 ms). In BF16, attention runs FlashAttention (`_flash_attention_backward`
at 84 TFLOP/s, 51% of the roof); in FP32 it runs the memory-efficient kernel at 13–14 TFLOP/s.

![profile by phase](plots/profile_phases.png)
![roofline bf16_amp](plots/roofline_bf16_amp.png)

### 6.3 Correctness (Pythia-160M, micro-batch 4, identical batches)

| mode | max \|Δloss\| vs FP32, 200 steps | final-100-step mean loss − FP32, 1,000 steps | grad-norm Δ (median / max) | non-finite grads |
|---|---|---|---|---|
| fp16_amp | 0.0012 | −0.0000 | 0.6% / 38% (one step) | 0 |
| bf16_amp | 0.013 | +0.011 | 1.4% / 96% (one step) | 0 |
| bf16_master | 0.0084 | (not in the 1,000-step set) | — | 0 |
| bf16_pure | 0.104 | **+0.049**, growing | 3.4% / 52% | 0 |

**Noise floor:** the same configuration run twice (the first 200 steps of the 1,000-step runs repeat the
200-step runs) differs by 1.4e-6 in FP32 and by 4–7e-4 in the 16-bit modes: some GPU kernels are not bit-deterministic
(e.g. atomic adds in backward), and in 16-bit each such rounding difference is larger. FP16 AMP's 0.0012 is about 2× that floor.

![correctness](plots/correctness.png)
![drift](plots/drift.png)

GPU telemetry during the measured steps: SM clock 2550–2700 MHz median, 46–68 °C, 290–404 W,
throttle reason `sw_power_cap` in the FP32 and larger 16-bit runs (as in E0).

## 7. Analysis

**AMP does not shrink model state, as predicted.** Weights, gradients and AdamW state are 4 / 4 / 8 B/param
in fp32, fp16_amp and bf16_amp alike (exactly 16.2 GB on 1B). AMP keeps FP32 parameters and only casts on
the fly. bf16_master stores BF16 weights and grads but adds a 4 B/param FP32 master copy: still 16 B/param.
Only bf16_pure halves the state (8.09 vs 16.19 GB on 1B), and with it the peak (10.14 vs 20.26 GB, −50%).

**What AMP saves is activations, and it is small here.** On 410M, where backward sets the peak, AMP lowers it by
0.81 GB (9.57 → 8.76). The model predicts 0.79 GB: activations halve (3.42 → 1.71 GB) but autocast caches a
16-bit copy of every matmul weight (0.71 GB), and the loss keeps a 16-bit copy of the logits next to the FP32
ones (+2 B/element, 0.21 GB). On 1B the saving disappears from the peak altogether. The
peak is the optimizer step (16.19 GB of state + the 4.05 GB foreach-AdamW temporary = 20.26 GB, `common/memory_model.py`),
which AMP does not touch. So with micro-batch 1 and seq 2048, **mixed precision alone does not raise the
size of model that fits.** That needs bf16_pure, 8-bit Adam or sharding (E4, E5).

**bf16_master's peak was predicted to 0.03 GB, after a fix made before the run.** At the step it holds BF16 weights (2),
the FP32 master (4), FP32 gradients (4, created one tensor at a time while the BF16 gradients are freed), Adam (8)
and the foreach temporary on the master copy (4): 22 B/param = 22.26 GB predicted, 22.29 GB measured. The
earlier model counted the BF16 gradients as well and would have predicted 24.3 GB, i.e. an OOM. The mode costs
2 GB more than AMP on 1B: the lecture's "mixed-precision Adam" layout is a speed choice, not a memory saving,
unless the master-weight update is fused (as in apex or DeepSpeed).

**Why BF16 is ~1.8–2× faster and not more** (lecture Week 2 p.38). The speed-up vs FP32 is 1.76× on 410M and
2.02× on 1B. The kernels show why:
1. *The parts Tensor Cores speed up got much faster.* GEMMs 90 → 27 ms (3.3×: FP32 runs on CUDA cores at
   ~54 TFLOP/s, BF16 on Tensor Cores at ~166), attention 54 → 9 ms (6×: FlashAttention needs 16-bit inputs).
2. *The optimizer step does not change.* AdamW updates FP32 parameters in every AMP mode: 32 ms, memory-bound
   (compulsory traffic 28 B/param = 11.3 GB, i.e. 12 ms at 920 GB/s; the foreach kernels make several
   passes). It is 17% of FP32 kernel time but **36% of BF16 AMP's**. Amdahl's law: GEMMs and attention are
   74% of FP32 kernel time and got 4× faster (144 → 36 ms), but the other 26% (50 ms) did not, so kernel
   time falls only 2.2× (193 → 89 ms).
3. *Autocast adds casts.* Copy/cast kernels double (5.4 → 11.2 ms): each FP32 weight is cast to BF16
   in every forward and again for backward.
4. *The CPU starts to show.* At 111 ms the 410M step has 89 ms of kernels. The remaining ~20% is GPU idle
   between kernel launches, which the FP32 step hid (2.7% idle). This is also why the 16-bit 410M runs have a
   2–3% CV against 0.2–0.6% for FP32 and for every 1B run. The larger 1B model has bigger kernels per launch,
   so it gets the larger speed-up (2.02× vs 1.76×).

bf16_pure is fastest (2.24× / 2.86×) because it halves the optimizer's memory traffic (16 ms) and has no casts.
bf16_master beats bf16_amp slightly because its forward and backward have no cast kernels and run LayerNorm
in BF16, at the price of 6 ms of copies in the step. Against the fairer FP32 baseline with TF32 Tensor Cores
(1.22× / 1.26× over plain FP32, same memory), BF16 AMP is 1.60× faster on 1B.

**FP16 vs BF16.** FP16 AMP is 3–6% slower than BF16 AMP. The GradScaler's unscale and inf check add 3.6 ms
to the step, and the scaled backward does the same work. It is also the *most accurate* mode: FP16 has 10
mantissa bits against BF16's 7, so the loss tracks FP32 to 0.0012 (2× the run-to-run noise floor) and its
1,000-step mean loss is indistinguishable from FP32. The scaler never found an overflow (no non-finite
gradients in 1,000 steps). That is the trade-off: FP16 is more precise and needs loss scaling for range,
while BF16 has FP32's range but less precision.

**Pure BF16 drifts.** Its loss gap to FP32 grows from −0.02 (steps 100–200) to +0.015 (400–500) to
+0.049 (900–1000), +0.9%. That is the expected late-training effect: with BF16 weights, an update smaller
than 2⁻⁸ of a weight is rounded away, so small updates are lost, and more of them as the learning signal
shrinks. BF16 AMP stays within +0.011 (0.2%) because its weights and updates are FP32. Short runs would
not have shown this: at 200 steps pure BF16 looked fine (Δ 0.1 early, then shrinking), which is why
the 1,000-step run was added.

**Implications for E4.** (a) The optimizer step sets the 1B peak in every mode. Fused AdamW (removes the
4 B/param temporary) or 8-bit Adam is the next memory lever, and fused AdamW should also shorten the 32 ms
step. (b) bf16_pure is the cheapest 2× memory cut, but it pays in accuracy; stochastic rounding or
Kahan-summed updates would be the fix. (c) At micro-batch 1, 410M is partly launch-bound in 16-bit
precision, so larger micro-batches (E3) or `torch.compile` should raise MFU.

## 8. Conclusion and limitations

Mixed precision is a speed technique, not a memory technique, for this setup. BF16 AMP doubles
throughput on Pythia-1B (2.02×; 1.60× over TF32) with a 0.2% loss difference after 1,000 steps, but saves
no peak memory there, because model state (16 B/param, unchanged) and the AdamW step set the peak. Only
pure BF16 halves memory (−50%, and 2.86× faster), at the cost of a measurable and growing loss drift
(+0.9% at 1,000 steps). The speed-up stops near 2× because the FP32 optimizer step, autocast casts and
CPU launch gaps do not benefit from Tensor Cores. The memory model as it stood at run time predicted every peak
within 0.03–1.7 GB, always high. The excess was not activations but gradients: the model counted them during
forward/backward, where they do not exist (freed after every step). Corrected before E2 (22 Nov; `common/memory_model.py`),
it predicts all 12 E1 peaks within 0.07 GB, without re-running anything (within 0.05 GB, and the
pure / master peaks within 0.03, after the BF16-weight constants were refined on E1 + E4 data on
23 Nov; `common/memory_model.py`).

Limitations: one pod, one sequence length and micro-batch 1. Correctness runs use Pythia-160M at
micro-batch 4 and 1,000 steps at most. Profiles are of 410M only (Pythia-1B has head dimension 256; its
attention kernel was not profiled). The calibrated FP32 ceiling (54.2 TFLOP/s, best of six GEMM shapes) is
still exceeded by the model's own FP32 GEMMs (up to 57.1 TFLOP/s, 105%). The calibration probably runs the
card deeper into its power cap than the mixed training workload does, so the FP32 "calibrated" MFU
(0.53–0.60) overstates efficiency, and the datasheet MFU is the one to quote.
Raw files (6 torch.profiler traces, one per precision mode) are not in the repository (`profiles/raw/` is gitignored); they are
archived on Google Drive: [E1 raw traces](https://drive.google.com/drive/folders/1abyMcZsmIjQ_yu5kBkRjHtYsr0S3U_8x). To regenerate the profile figures from them, copy that folder to `profiles/raw/` and run `analyze.py`.
