# E3 — Gradient accumulation

> Status: **done** (23 Nov 2026, pod `myx9c5tr4hxhea`, 1× RTX 4090, Intel Xeon Gold 6133 host). Sections 6–8 drafted from `results/` and `plots/`.

> Figures: the images in this README are in [`plots/`](plots/). The submitted ZIP leaves that folder out to stay under the 10 MB upload limit, so if they don't display, they are on Google Drive: [E3 plots](https://drive.google.com/drive/folders/1CUSvcpJywFkVa9ipD9uF0U6i1hkeINLp).

## 1. Question
Does gradient accumulation give large batches for free? How do memory and throughput change when the same global batch is split differently?

## 2. Hypothesis / prediction (written before running, 23 Nov 2026)
Pythia-1B, BF16 AMP, seq 2048, global batch **24 sequences** (49,152 tokens) per optimizer step.
Memory from `common/memory_model.py` as refined after E2 (every peak of the 32
E0–E2 runs with phase data within 0.31 GB); throughput from E2's measured step times. "Fits" means
≤ ~24.7 GB allocated (where E0/E2 ran out of memory on this 25.3 GB card).

**Memory: accumulation is not free.** The harness frees gradients after every optimizer step, so
without accumulation forward/backward runs with no gradients alive (`common/memory_model.py`). Under accumulation the
second and every later micro-batch run on top of the gradients accumulated so far: **+4 B/param =
+4.04 GB**, the size of the whole FP32 gradient. Peak memory therefore follows the micro-batch
*plus a fixed step* when accumulation starts, not the micro-batch alone:

| micro × accum | full ckpt, with accumulation | full ckpt, no accumulation (control) | no ckpt, with accumulation | no ckpt, no accumulation (control) |
|---|---|---|---|---|
| 1 × 24 | 20.24 (optimizer step; fwd 19.38) | 20.24 | **21.73** | 20.24 |
| 2 × 12 | 20.75 | 20.24 | **25.45 → OOM** | 21.41 |
| 3 × 8 | 22.12 | — | — | — |
| 4 × 6 | **23.49** (1.2 GB below the limit) | 20.24 | — | — |
| 6 × 4 | **26.23 → OOM** | — (E2: 22.0, fits) | — | — |

1. **The largest micro-batch drops under accumulation**: full checkpointing 6 → 4, no
   checkpointing 2 → 1. Same model, same micro-batch, only the gradients differ.
2. **The cost is invisible while the optimizer step sets the peak.** At micro-batch 1 with full
   checkpointing both are 20.24 GB: the forward peak with gradients (19.38 GB) is still below
   the foreach-AdamW step (16.19 GB of state + 4.05 GB temporary). Without checkpointing it shows
   at micro-batch 1 already (+1.49 GB), and with full checkpointing from micro-batch 2 (+0.51 GB)
   to micro-batch 4 (+3.25 GB). With fused AdamW (E4) the optimizer-step branch disappears and
   the full 4.04 GB would show everywhere.
3. **Phase data** (first vs second micro-batch of the first measured step, `results/phases.md`):
   the second micro-batch's forward starts exactly 4.04 GB higher (12.17 → 16.21 GB).
4. `ckpt_full_mb4` (23.49 GB) is where E2's `every2` @ mb 4 (23.75 GB predicted) OOMed with
   2.4 GiB free but fragmented. If it OOMs, `ckpt_full_xs_mb4` (same run with
   `expandable_segments`) tells fragmentation from model error.

**Throughput: accumulation amortises the optimizer step, and the micro-batch matters less than
E2 suggested.** E2's step time = forward/backward + a fixed ~81 ms foreach-AdamW step (80.5 ms of
kernel time on the 1B profile). Subtracting it, forward/backward per sequence is 0.140 / 0.131 /
0.129 / 0.129 s at micro-batch 1 / 2 / 4 / 6 with full checkpointing (only 8% better from 1 to 6),
and 0.113 / 0.108 s at 1 / 2 without. Most of E2's throughput gain from a larger micro-batch was
the optimizer step being shared by more tokens, which accumulation also does. A second, smaller
cost: from the second micro-batch on, each new gradient is added into the accumulated one, a
memory-bound read-read-write of 12 B/param (12.1 GB, ~13 ms at 920 GB/s) per micro-batch. So

  step ≈ k · t_fb(mb) + (k − 1) · 13 ms + 81 ms,  k = 24 / mb

| micro × accum | full ckpt, with accumulation | no accumulation (E2) | no ckpt, with accumulation | no accumulation (E2) |
|---|---|---|---|---|
| 1 × 24 | ~13,200 tok/s | 9,285 | **~15,900** | 10,552 |
| 2 × 12 | ~14,600 | 11,928 | OOM | 13,838 |
| 3 × 8 | ~14,900 | — | — | — |
| 4 × 6 | ~15,100 | 13,688 | — | — |

5. **No checkpointing at micro-batch 1 with accumulation is predicted to be the fastest
   configuration so far** (~15,900 tok/s, vs E2's best 14,697): it does no recompute, and
   accumulation removes the reason E2 needed a big micro-batch. Checkpointing buys micro-batch
   size, which is now worth only a few percent.
6. With full checkpointing, throughput still rises with the micro-batch (13.2k → 15.1k), now mainly
   because fewer micro-batches mean fewer gradient additions, and slightly from GEMM intensity.
   The profile (1×6 vs 6×1) should show both: elementwise kernel time in the backward phase
   (the additions) and GEMM TFLOP/s.
7. If the measured gap between "with" and "no" accumulation is smaller than the 13 ms/micro-batch
   term predicts, the gradient addition is cheaper than a full read-read-write (e.g. fused into
   the cast).

**Correctness:** accumulated runs (2×4, 1×8 on Pythia-160M FP32) match one batch of 8 to the
noise floor of two identical runs (`corr_mb8_ga1_repeat`; E2's was 9.5e-7), since the loss of each
micro-batch is a mean over the same number of tokens, divided by k.

Predictions come from `common/memory_model.py`; every result JSON also stores the
prediction for its exact configuration under `prediction`, and `analyze.py` recomputes it with
the current model.

(The first version of this section, from 21 Nov, predated the 22 Nov memory-model correction (gradients are not alive during forward/backward without accumulation): it said memory follows the
micro-batch only, and used a global batch of 16 split up to 16×1, where 6 of 10 points would have
run out of memory.)

## 3. Setup
1× RTX 4090. Pythia-1B, BF16 AMP, seq 2048, global batch 24 sequences (49,152 tokens) per
optimizer step; full checkpointing and none. Controls without accumulation on the same pod.
Correctness on Pythia-160M FP32.
Hardware details: `hardware/<pod-type>/<pod-id>/` (linked from each result's `env.pod_id`).
Software: `runpod/pytorch:2.1.0-cu1281-torch291-ubuntu2404` (PyTorch 2.9.1, CUDA 12.8), versions in each result's `env`.

## 4. Method
- `sweep.yaml`: micro-batch × accumulation = 1×24, 2×12, 3×8, 4×6, 6×4 with full checkpointing,
  1×24 and 2×12 without (larger ones are predicted far above the limit); 3 warm-up + 20 measured
  optimizer steps (each step is 4–24 micro-batches, so the median covers 80–480 forward/backward
  passes). `ckpt_full_xs_mb4` repeats 4×6 with `PYTORCH_ALLOC_CONF=expandable_segments:True`
  (config field `alloc_conf`; all other runs use PyTorch's default allocator, as in E0–E2).
- `noaccum.yaml`: the same micro-batches with no accumulation (1, 2, 4 full; 1, 2 none), 10 + 30
  steps as in E2. They isolate what accumulation itself costs, and repeat E2's runs on this pod.
- `correctness.yaml`: 8×1 vs 2×4 vs 1×8 on Pythia-160M FP32, 10 steps, losses and gradient norms,
  plus a repeat of 8×1 for the noise floor.
- Per-phase memory: the first measured step records forward/backward of the first micro-batch
  (`forward`, `backward`) and of the second (`forward_accum`, `backward_accum`), and the
  optimizer step.
Measurement protocol (the same in every experiment; top-level README, `common/train.py`). Warm-up steps discarded, median and IQR of the measured steps,
peak memory overall and per phase, model-state bytes counted from the tensors, one fresh process
per configuration. Timing never comes from profiled runs.

Evidence (not timing): `configs/profile.yaml` profiles full checkpointing at a global batch of 6 split
1×6 vs 6×1 (6×1 is the largest that fits without accumulation); the operator roofline
(`plots/roofline_*.png`, `results/profile_ops.md`) shows GEMM intensity, and the phase breakdown
(`results/profile_phases.md`) the gradient additions and the optimizer step.
Every result also records GPU clocks, temperature, power and throttle reasons sampled by `nvidia-smi` during the run (`common/telemetry.py`), and its cost in $ per million tokens.

The session also runs E2's open check first (`E2_checkpointing/configs/frag_check.yaml`: `every2` @
micro-batch 4 with `expandable_segments`, results in `E2_checkpointing/results/extra/`).

## 5. How to reproduce
```bash
bash E3_grad_accumulation/run.sh
```
Analysis (on the Mac, after `bash scripts/pull_from_pod.sh <ip> <port> --raw`):
```bash
uv run python E3_grad_accumulation/analyze.py
```

## 6. Results

Pod `myx9c5tr4hxhea` (calibration: BF16 167.2 TFLOP/s, 920 GB/s, PCIe Gen 3 ×16; host CPU 14.6 µs per
kernel launch, slower than E0–E2's pods at 7.7–8.7 µs but inside the 20 µs limit). 22 runs + 2 allocator
re-runs, ~16 min of sweep time. Every run: SM clock median 2,670 MHz, 61–72 °C, the board's software
power cap (`sw_power_cap`) active as in E0–E2. The no-accumulation controls repeat E2's runs on the other
pod within 0.7–1.3% (all slightly slower here) and with identical peaks.

![memory](plots/memory.png)

**Peak memory, measured (predicted before the run), GB** (`results/summary.md`):

| micro × accum | full ckpt, with accumulation | full ckpt, no accumulation | no ckpt, with accumulation | no ckpt, no accumulation |
|---|---|---|---|---|
| 1 × 24 | 20.27 (20.24) | 20.27 (20.24) | **21.85 (21.73)** | 20.26 (20.24) |
| 2 × 12 | 20.72 (20.75) | 20.26 (20.24) | **OOM (25.45)** | 21.61 (21.41) |
| 3 × 8 | 22.06 (22.12) | — | — | — |
| 4 × 6 | OOM on the default allocator; **23.39 (23.49) with `expandable_segments`** | 20.26 (20.24) | — | — |
| 6 × 4 | **OOM (26.23)** | — (E2: 22.03) | — | — |

**First vs second micro-batch of a step** (`results/phases.md`): the second micro-batch's forward starts at
16.22 GB instead of 12.17 GB in every run: **+4.05 GB = the FP32 gradient** (predicted 4.05). Its forward peak
matches the model to 0.06 GB in every run (e.g. full checkpointing: 19.38 / 20.72 / 22.06 / 23.39 GB at
micro-batch 1–4, predicted 19.38 / 20.75 / 22.12 / 23.49).

![throughput](plots/throughput.png)

**Throughput, tokens/s, measured (predicted before the run)**:

| micro × accum | full ckpt, with accumulation | full ckpt, no accumulation | no ckpt, with accumulation | no ckpt, no accumulation |
|---|---|---|---|---|
| 1 × 24 | 13,199 (~13,200) | 9,214 | **15,859 (~15,900)**, MFU 0.60 | 10,442 |
| 2 × 12 | 14,494 (~14,600) | 11,815 | OOM | 13,665 |
| 3 × 8 | 14,835 (~14,900); 14,877 with `expandable_segments` | — | — | — |
| 4 × 6 | 15,004 (~15,100), `expandable_segments` | 13,528 | — | — |

**What accumulation costs at the same micro-batch** (`results/accumulation_cost.md`): memory +0 / +0.45 / +3.13 GB
(full checkpointing, micro-batch 1 / 2 / 4; predicted 0 / 0.51 / 3.25) and +1.58 GB without checkpointing at
micro-batch 1 (predicted 1.49); throughput **+43% / +23% / +11%** (full) and **+52%** (none, micro-batch 1).

**Correctness** (`results/correctness.md`, Pythia-160M FP32, 10 steps): 2×4 and 1×8 differ from 8×1 by at most
1.9e-6 in loss and 2.3e-6 (relative) in gradient norm; two identical 8×1 runs differ by 0 in loss and 4.3e-7 in
gradient norm.

**Profile, full checkpointing, 6 sequences per step as 1×6 vs 6×1** (`results/profile_phases.md`, kernel ms per
step): GEMM 498 vs 493 ms; elementwise in backward **88.6 vs 32.7 ms**; copy/cast **165 vs 112 ms**; GPU idle
12.8% vs 0.6% of the (profiled) step. Every large GEMM at micro-batch 1 already runs at 88–101% of the
calibrated BF16 roof (arithmetic intensity ~900 FLOP/byte; `plots/roofline_mb1.png`).

## 7. Analysis

**1. Accumulation is not free in memory, and the model predicted exactly how much it costs.** Without
accumulation the harness frees the gradients after every step, so each forward pass runs with weights + Adam
state only (12.17 GB). Under accumulation the second and later micro-batches run on top of the accumulated FP32
gradient: the phase data show the forward pass starting 4.05 GB higher, exactly 4 B/param. Peak memory is
therefore flat in the number of accumulation steps, but one gradient higher than without accumulation. The
largest micro-batch drops as predicted: 2 → 1 without checkpointing (2×12 OOMs, where 2×1 fits at 21.61 GB) and
6 → 4 with full checkpointing (6×4 OOMs; 4×6 needs `expandable_segments`, point 4). Every peak that ran was
within 0.2 GB of the model written before the run, and every OOM boundary was predicted, including the
out-of-sample forward-peak constants fitted on E2 (`common/memory_model.py`).

**2. The cost hides behind the optimizer step.** At micro-batch 1 with full checkpointing, accumulation costs
nothing at the peak (20.27 GB either way): the second micro-batch's forward peak (19.38 GB) is still below the
foreach-AdamW step (16.2 GB of state + 4.05 GB temporary), which sets the peak with or without accumulation. The
cost appears once forward/backward overtakes the optimizer step: without checkpointing already at micro-batch 1
(+1.58 GB), with full checkpointing from micro-batch 2 (+0.45) to 4 (+3.13 GB). With fused AdamW (E4) that
branch disappears, and then the full 4 GB will show at every micro-batch.

**3. Accumulation is very cheap in time, because it amortises the optimizer step.** The foreach-AdamW step
costs ~81 ms whatever the batch; without accumulation it is paid once per micro-batch (41% of the 196 ms step at
micro-batch 1 without checkpointing), with accumulation once per 24 sequences. That alone gives +43–52% tokens/s
at micro-batch 1. **No checkpointing at micro-batch 1 with accumulation is the fastest single-GPU configuration
so far: 15,859 tokens/s, MFU 0.60** (E2's best was 14,697 at MFU 0.56), and needs no recomputation. Checkpointing
bought E2 a larger micro-batch mainly to dilute that same optimizer step; accumulation dilutes it for free, so
the reason to checkpoint at this model size goes away (it returns when memory, not throughput, is the limit: E4).

**4. A larger micro-batch helps through fixed per-micro-batch costs, not the roofline.** With full checkpointing
and accumulation, 1×24 → 4×6 is +13.7% (13,199 → 15,004 tokens/s). The profile (1×6 vs 6×1) shows where: GEMM
time is unchanged (498 vs 493 ms), because at sequence length 2048 one sequence already gives 2048-row GEMMs
that run at 88–101% of the calibrated roof. What shrinks are costs paid once per micro-batch, whatever its size:
- the in-place gradient addition into the accumulated FP32 gradient (12 B/param of memory traffic): backward
  elementwise time falls 88.6 → 32.7 ms over 5 fewer micro-batches, **11.2 ms per micro-batch** (predicted 13 ms
  from 12.1 GB at 920 GB/s);
- autocast's FP32→BF16 weight casts, done again in every micro-batch's forward and again in its recompute:
  copy/cast falls 165 → 112 ms, **10.6 ms per micro-batch**;
- kernel launch gaps: GPU idle 12.8% vs 0.6% of the profiled step (this host's CPU launches kernels ~1.7× slower
  than E2's).
The step-time model written before the run (k · t_fb(mb) + (k−1) · 13 ms + 81 ms, with t_fb from E2's
other pod) predicted every throughput within 1.0% (13,199 vs ~13,200; 14,494 vs ~14,600; 14,835 vs ~14,900; 15,004
vs ~15,100; 15,859 vs ~15,900). The original hypothesis, "small micro-batches slide down the roofline", is
**refuted at this sequence length**: it would hold for short sequences (M = micro-batch × seq_len rows per GEMM).

**5. Allocator: what `expandable_segments` does (and a PyTorch pitfall).** At 4×6 the default allocator ran out
of memory at step 1 at the start of backward, asking for the 1.54 GiB FP32 logits gradient with 19.45 GiB
allocated, 2.54 GiB reserved but free, and 1.05 GiB free on the device, i.e. fragmentation, not a lack of memory.
With `expandable_segments:True` the same configuration ran at 23.39 GB, and the setting changes speed by
−0.3% (control at 3×8: 3.304 vs 3.313 s per step). **The first attempt did not apply the setting:** on PyTorch
2.9.1 the environment variable `PYTORCH_ALLOC_CONF=expandable_segments:True` is silently ignored by the CUDA
allocator (segments stay non-expandable), although PyTorch's own deprecation warning recommends that name over
`PYTORCH_CUDA_ALLOC_CONF`. That run reproduced the default-allocator OOM to the byte, which is how it was caught.
The harness now applies the setting with `torch.cuda.memory._set_allocator_settings` before CUDA starts and
checks the live segments (`allocator.expandable_segments` in each result), failing the run if a requested
setting is not in force. E2's two "expandable segments" runs had used the ignored variable; see the E2 README
(§7 point 6, corrected 23 Nov).

**6. Correctness.** Accumulating 4 or 8 micro-batches matches one batch of 8 to 1.9e-6 in loss and 2.3e-6 in
gradient norm: a few times the run-to-run noise (0 / 4.3e-7), as expected from FP32 rounding, since the
accumulated gradient sums the micro-batches in a different order than one large batch.

- In DDP, accumulation with `no_sync` raises compute per communication k-fold (Week 5g p.86); see E5 weak scaling.

## 8. Conclusion and limitations

Gradient accumulation gives large batches cheaply in time but not for free in memory. It keeps the full FP32
gradient (4 B/param, 4.05 GB on Pythia-1B) alive under every micro-batch after the first, so the largest
micro-batch shrinks (full checkpointing 6 → 4, none 2 → 1); the cost is hidden only while the foreach-AdamW step
still sets the peak. In time it pays off strongly: amortising the 81 ms optimizer step over 24 sequences
raises throughput 43–52% at micro-batch 1, and **no checkpointing at micro-batch 1 with accumulation is the
fastest configuration measured so far (15,859 tokens/s, MFU 0.60, +8% over E2's best)**. A larger micro-batch then
adds only what it saves in per-micro-batch fixed costs (gradient additions, weight casts, launch gaps, ~25 ms
each), not GEMM efficiency, which is already 88–101% of the roof at one 2048-token sequence. The memory model
predicted every peak within 0.2 GB and every OOM boundary, and a simple step-time model predicted every
throughput within 1%. For E4: fused AdamW will expose the full gradient cost at the peak (and remove the 81 ms
step), and the 4 GB gradient is the next target (BF16 gradients, or a gradient-free accumulation step such as
an optimizer-in-backward). Limitations: one model, one sequence length (2048: the roofline result does not
transfer to short sequences), one run per configuration (CV ≤ 0.7% except 1.3% at 1×24, where every 4th step is
~0.12 s slower; the median is unaffected), the micro-batch-4 point needs `expandable_segments`, and the
profiler numbers come from separate profiled runs (6 sequences per step). The host CPU was slower than on
earlier pods; all comparisons here are within this pod. Raw files (2 torch.profiler traces, micro-batch 1 and 6) are not in the repository (`profiles/raw/` is gitignored); they are
archived on Google Drive: [E3 raw traces](https://drive.google.com/drive/folders/1VlHQIuGX4COVjlzPUIvsZX9RvkDEB0S0). To regenerate the profile figures from them, copy that folder to `profiles/raw/` and run `analyze.py`. The first, no-op
`expandable_segments` attempt is kept in `results/invalid_alloc_conf/` (not read by `analyze.py`).
