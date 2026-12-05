# E2 — Activation checkpointing

> Status: **done** (22 Nov 2026, pod `dngym7fiq7xme8`). Sections 6–8 drafted from `results/` and `plots/`.

> Figures: the images in this README are in [`plots/`](plots/). The submitted ZIP leaves that folder out to stay under the 10 MB upload limit, so if they don't display, they are on Google Drive: [E2 plots](https://drive.google.com/drive/folders/120mVkdz4SnXGdL_fd0b0MhfThoi4svER).

## 1. Question
How much memory does recomputation buy, at what throughput cost, and does the freed memory turn into throughput?

## 2. Hypothesis / prediction (written before running)
Pythia-1B, BF16 AMP, seq 2048. Predicted peak allocated (GB) per micro-batch, with the memory
model as corrected on 22 Nov after E0/E1 (`common/memory_model.py`; it predicts all 15 E0/E1 peaks within 0.07 GB):

| variant | mb 1 | mb 2 | mb 3 | mb 4 | mb 6 | activations at mb 4 | largest micro-batch predicted to fit |
|---|---|---|---|---|---|---|---|
| none | 20.2 | 21.4 | 25.1 | 28.9 | 36.3 | 9.1 GB | 2 |
| attn | 20.2 | 20.2 | 23.3 | 26.4 | 32.7 | 6.7 GB | 3 |
| every4 | 20.2 | 20.6 | 23.9 | 27.3 | 33.9 | 7.5 GB | 3 |
| every2 | 20.2 | 20.2 | 22.3 | 25.1 | 30.7 | 5.4 GB | 3 |
| full | 20.2 | 20.2 | 20.2 | 20.8 | 24.3 | 1.1 GB | 6 (borderline) |

"Fits" means ≤ ~24.7 GB allocated, where E0's 1.4B run ran out of memory on this 25.3 GB (23.5 GiB) card.

Three things follow:
1. **At micro-batch 1 (and 2 for most variants), checkpointing saves nothing at the peak.** The
   peak is the optimizer step: 16.2 GB of model state + the 4.05 GB foreach-AdamW temporary =
   20.24 GB, identical for every variant (as in E1). The forward/backward peak, which checkpointing
   does lower, is below it (none: 17.7 GB, full: 15.7 GB at micro-batch 1).
2. **Checkpointing pays off as the micro-batch grows**: from 3 sequences up, the forward/backward
   peak takes over, and full checkpointing keeps it 8 GB lower at micro-batch 4 (20.8 vs 28.9 GB).
3. **The logits, not the activations, then set the limit.** Checkpointing cannot touch them: about
   1.44 GB per sequence (2048 × 50,304 × 14 B at the start of backward). With full checkpointing at
   micro-batch 6, logits are 8.7 GB against 1.7 GB of stored activations, so the largest batch stops
   at ~6, not at the ~16 the activations alone would allow. (Chunked/fused cross-entropy would be
   the next fix, a candidate for E4.)

Full checkpointing adds ~one forward pass: HFU/MFU ≈ 8N/6N, so **~25–33% slower per token**.
Selective variants cost less. The open question for §7 is whether the larger micro-batch that
full checkpointing allows raises MFU enough to beat no checkpointing at micro-batch 2.

(Table rewritten 22 Nov, before the run. The first version, from 21 Nov, predated the
optimizer-step temporary and counted gradients during forward/backward; it predicted 21.3 / 24.6 /
31.3 GB for `none` and an OOM at micro-batch 2.)

Predictions come from `common/memory_model.py`; every result JSON also stores the
prediction for its exact configuration under `prediction`.

## 3. Setup
1× RTX 4090. Pythia-1B, BF16 AMP, seq 2048. Correctness on Pythia-160M FP32.
Hardware details: `hardware/<pod-type>/<pod-id>/` (linked from each result's `env.pod_id`).
Software: `runpod/pytorch:2.1.0-cu1281-torch291-ubuntu2404` (PyTorch 2.9.1, CUDA 12.8), versions in each result's `env`.

## 4. Method
`sweep.yaml` (5 variants × micro-batch 1, 2, 4), `maxbatch.yaml` (binary search for the largest micro-batch per variant, then a full measurement there), `correctness.yaml` (Pythia-160M FP32, 10 steps: losses and gradient norms of every variant against no checkpointing; `corr_none_repeat` runs the reference twice to measure the noise floor, because the FP32 memory-efficient attention backward is not deterministic, so "matches" means "differs no more than two identical runs").
Measurement protocol (the same in every experiment; top-level README, `common/train.py`). Warm-up steps discarded, median and IQR of the measured steps,
peak memory overall and per phase, model-state bytes counted from the tensors, one fresh process
per configuration. Timing never comes from profiled runs.

Evidence (not timing): `configs/profile.yaml` (traces per variant: recomputed forward kernels show up inside the backward phase in `results/profile_phases.md`), `configs/nsys.yaml` (Nsight Systems; `nsys stats` CSVs in `profiles/nsys/`, summarised in `results/nsys.md`). Short-run validation (do 30-step runs give the same answer as long ones, and does the GPU heat up?): `configs/validation.yaml` repeats `none_mb1` and `full_mb1` for ~4-5 minutes; `results/validation.md` and `plots/validation_*.png` compare step time, drift, peak memory and clocks with the 30-step runs. This validation covers all single-GPU experiments (E0-E4).
Every result also records GPU clocks, temperature, power and throttle reasons sampled by `nvidia-smi` during the run (`common/telemetry.py`), and its cost in $ per million tokens.
Two extra runs, added during the session after a fragmentation OOM (§7): `every4` and `every2` at micro-batch 3,
meant to run with `expandable_segments` (`results/extra/frag_every{4,2}_mb3_expandable.json`). **Correction (23 Nov):**
they set `PYTORCH_ALLOC_CONF=expandable_segments:True`, which PyTorch 2.9.1 silently ignores for this setting
(found in the E3 session; `E3_grad_accumulation/README.md` §7), so both ran on the **default allocator**; they are valid default-allocator re-runs, not
`expandable_segments` runs. Three verified allocator runs were added on the E3 pod (`configs/frag_check.yaml`,
`results/extra/frag_every4_mb3_default.json`, `frag_every4_mb3_xs.json`, `frag_every2_mb4_xs.json`; the harness now
applies `alloc_conf` itself and records `allocator.expandable_segments` from the live segments).

## 5. How to reproduce
```bash
bash E2_checkpointing/run.sh
```
Analysis (on the Mac, after `bash scripts/pull_from_pod.sh <ip> <port>`):
```bash
uv run python E2_checkpointing/analyze.py
```

## 6. Results

Pod `dngym7fiq7xme8` (1× RTX 4090, Secure Cloud; AMD EPYC 7K62 host, 7.7 µs per GPU op launch and 86 ns per
Python loop step, the fastest CPU so far): calibrated BF16 171.2 TFLOP/s, 920 GB/s, PCIe Gen 4 ×8. Pythia-1B,
BF16 AMP, seq 2048, FlashAttention (head dimension 256 runs `flash_fwd_kernel` / `flash_bwd_*` on this card).
10 warm-up + 30 measured steps per run; step-time CV ≤ 0.2% everywhere. 52 runs (18 of them 2-step search probes), all completed; ~40 min of pod time.

![memory vs micro-batch](plots/memory_vs_batch.png)

**Peak memory and speed** (GB allocated; step = median; "forward peak" = peak of the forward phase, inside the
loss, which checkpointing lowers; the overall peak at micro-batch 1–2 is the optimizer step, 20.26 GB for every
variant. Predictions: the memory model as refined after this run (`common/memory_model.py`); the pre-run values are in §2):

| variant | mb | peak | pred | forward peak | pred | step | vs none | tokens/s | MFU | HFU |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 1 | 20.26 | 20.24 | 17.61 | 17.48 | 194 ms | — | 10,552 | 0.40 | 0.40 |
| attn | 1 | 20.27 | 20.24 | 16.80 | 16.87 | 207 ms | +6.4% | 9,917 | 0.38 | 0.42 |
| every4 | 1 | 20.27 | 20.24 | 17.04 | 16.94 | 201 ms | +3.7% | 10,180 | 0.39 | 0.41 |
| every2 | 1 | 20.27 | 20.24 | 16.47 | 16.40 | 208 ms | +7.1% | 9,856 | 0.37 | 0.41 |
| full | 1 | 20.27 | 20.24 | 15.33 | 15.33 | 221 ms | +13.6% | 9,285 | 0.35 | 0.43 |
| none | 2 | **21.61** | 21.41 | 21.23 | 20.99 | 296 ms | — | 13,838 | 0.52 | 0.52 |
| attn | 2 | 20.26 | 20.24 | 19.62 | 19.79 | 318 ms | +7.5% | 12,867 | 0.49 | 0.54 |
| every4 | 2 | 20.26 | 20.24 | 20.09 | 19.92 | 308 ms | +4.2% | 13,280 | 0.50 | 0.53 |
| every2 | 2 | 20.26 | 20.24 | 18.95 | 18.85 | 320 ms | +8.1% | 12,801 | 0.49 | 0.54 |
| full | 2 | 20.26 | 20.24 | 16.67 | 16.70 | 343 ms | +16.0% | 11,928 | 0.45 | 0.55 |
| full | 4 | 20.26 | 20.24 | 19.35 | 19.44 | 598 ms | | 13,688 | 0.52 | 0.63 |

At micro-batch 4 every variant except `full` ran out of memory, as predicted before the run (none 28.9, attn 26.4,
every4 27.3, every2 25.1 GB). The refined model agrees for none / attn / every4 (28.9 / 25.9 / 26.3 GB) but
predicts `every2` fits (23.75 GB); it failed with 2.36 GiB free in two fragments, neither large enough for the
1.54 GiB FP32 logits it requested (§7 point 6). Re-tested on the E3 pod with `expandable_segments` really on: still
OOM, at step 5 with ≥ 23.91 GB allocated, so the model is ~0.2 GB low there and no allocator setting makes it fit. HFU counts the forward work actually recomputed (§7). Full table with $ per million
tokens and the memory-saved-per-%-lost ratio: `results/summary.md`.

![largest micro-batch](plots/max_batch.png)

**Largest micro-batch that fits, and throughput there** (binary search with 2-step probes, then 10 + 30 steps):

| variant | predicted max (pre-run / refined) | measured max | peak (pred: pre-run / refined) | reserved | step | tokens/s | MFU | HFU | $ / M tokens |
|---|---|---|---|---|---|---|---|---|---|
| none | 2 / 2 | 2 | 21.61 (21.41 / 21.41) | 23.25 | 296 ms | 13,826 | 0.524 | 0.524 | 0.0179 |
| attn | 3 / 3 | 3 | 22.47 (23.32 / 22.78) | 24.61 | 435 ms | 14,139 | 0.536 | 0.593 | 0.0175 |
| every4 | 3 / 3 | 3 in probe; **OOM at step 3 of the benchmark** | 23.31 (23.95 / 23.12) | 24.35 | — | — | — | — | — |
| every4, re-run (default allocator; labelled "expandable" at the time, see §4) | | 3 | 23.30 | 24.53 | 418 ms | **14,697** | 0.557 | 0.587 | 0.0168 |
| every4, `expandable_segments` verified (E3 pod, 23 Nov; default allocator on that pod: OOM at step 2) | | 3 | 23.30 | 24.53 | 424 ms | 14,500 | | | |
| every2 | 3 / **4** | 3 (4: OOM, memory fragmented) | 21.43 (22.34 / 21.29) | 23.03 | 436 ms | 14,091 | 0.534 | 0.591 | 0.0175 |
| every2, re-run (default allocator; meant as an `expandable_segments` speed control, see §4) | | 3 | 21.43 | 23.03 | 435 ms | 14,120 | | | |
| full | 6 / 6 | 6 | 22.03 (24.27 / 22.18) | 24.19 | 853 ms | 14,411 | 0.546 | 0.663 | 0.0172 |

![slowdown](plots/slowdown.png)
![MFU vs HFU](plots/mfu_hfu.png)

**Where the time goes** (torch.profiler, micro-batch 1, kernel ms per step; `results/profile_phases.md`):

| | forward | backward | optimizer | kernel total | GPU idle | backward GEMM | backward attention | backward copy/cast |
|---|---|---|---|---|---|---|---|---|
| none | 38.1 | 73.3 | 80.5 | 191.8 | 2.9% | 46.9 | 7.4 | 10.6 |
| attn | 37.8 | 85.0 | 80.5 | 203.3 | 3.1% | 51.5 | 10.5 | 14.1 |
| full | 37.8 | 98.7 | 80.5 | 217.0 | 8.0% | 59.5 | 10.5 | 17.9 |

**Correctness** (Pythia-160M, FP32, 10 steps, `results/correctness.md`): every variant's losses differ from no
checkpointing by at most 9.5e-7 (one FP32 rounding step at a loss of ~8) and gradient norms by ≤ 5.3e-7 relative.
Running the reference twice gives the same 9.5e-7 / 6.2e-7: FP32 attention's backward is not deterministic, and
checkpointing adds nothing above that noise floor.

**Short-run validation** (`results/validation.md`, `plots/validation_*.png`): 1,500-step runs of `none_mb1` and
`full_mb1` match the 30-step runs within 0.36% and 0.25% in step time, with identical peak memory (20.264 /
20.265 GB). Drift over the run (last vs first 100 steps): +0.44% and −0.04%. SM clock flat at ~2,700 MHz, at most
62 °C; `sw_power_cap` throttling appears in the `none` run, as in E0/E1. The 40-step method holds for E0–E4.

## 7. Analysis

**1. At micro-batch 1–2, checkpointing buys nothing at the peak, as predicted.** Every variant peaks at 20.26 GB
at micro-batch 1, and every checkpointed variant at micro-batch 2. The peak is the optimizer step: 16.2 GB of
model state plus the 4.05 GB foreach-AdamW temporary (`common/memory_model.py`), with no activations alive. Checkpointing lowers
the forward/backward peak underneath it (from 17.80 to 16.23 GB at micro-batch 1, from 21.61 to 16.67 GB at
micro-batch 2) but that never shows in `max_memory_allocated`. Only `none` at micro-batch 2 (21.61 GB, backward)
rises above the optimizer step. *Checkpointing only pays when activations, not model state, set the peak*, i.e.
at larger micro-batches here, or for any model once the optimizer temporary is gone (fused AdamW, E4).

**2. Freed memory becomes batch size: 2 → 3 → 6.** The memory model predicted the largest micro-batch exactly for
all five variants (2 / 3 / 3 / 3 / 6). Full checkpointing triples it. Measured against the model:
- No checkpointing: within 0.2 GB at every point (21.61 vs 21.41 GB at micro-batch 2, where the peak is in
  backward). The phase data give the activation footprint directly: (backward peak − forward start) − autocast
  copies (1.82) − logits (1.44 per sequence) = 2.37 / 4.74 GB at micro-batch 1 / 2, i.e. **148 MB per layer per
  sequence = 35.3·s·b·h bytes, against Korthikanti's 34·sbh** (+4%, plausibly Pythia's rotary embedding, which
  keeps extra copies of q and k; the parallel residual changes no term).
- Checkpointed variants at micro-batch ≥ 3: the pre-run model **over-predicted by 0.9–2.2 GB** (full at
  micro-batch 6: 22.03 vs 24.27 GB), though it still got every boundary right. It kept autocast's 16-bit weight
  copies (1.82 GB) alive through backward, as they are without checkpointing, where autograd saves them for the
  weight-gradient GEMMs. Inside a checkpointed block autograd saves nothing, so the copies are freed when the
  forward pass leaves `autocast` and re-made during recompute. The phase data show it: memory retained after the
  forward pass is 4.81 GB for `none` but 0.91 GB for `full` at micro-batch 1 (0.2 GB of which is the
  unembedding's copy, the only matmul outside a checkpointed block). With the copies gone from backward, the peak
  moves into the forward pass, inside the loss, while every copy is still cached: full checkpointing's forward
  peak sits 1.21 GB per sequence above its start (12 B per logit plus the stored block inputs) at every
  micro-batch from 1 to 6.
- **Refined model (`common/memory_model.py`, after this run):** the forward/backward peak is the larger of the forward peak
  (all autocast copies + stored activations + 12 B per logit in 16-bit, 8 in FP32) and the start of backward
  (only the copies outside checkpointed regions + stored activations + 14 / 12 B per logit). It predicts the
  overall peak of all 32 E0/E1/E2 runs with phase data within 0.31 GB (E0/E1 unchanged) and the forward phase of
  every E2 run within 0.26 GB. The two forward-peak logit constants are fitted on this run, not derived, so
  E3/E4 are the real test. One disagreement: it predicts `every2` fits at micro-batch 4 (23.75 GB), where the
  run failed from fragmentation (point 6).

**3. Recompute costs less than the textbook "+1 forward" (+33%), for three measurable reasons.** Full checkpointing
costs +13.6% per step at micro-batch 1 and +16.0% at micro-batch 2, against the 25–33% predicted.
- *The optimizer step does not change and is large*: 80.5 ms of 192 ms of kernel time (42%) at micro-batch 1 is
  foreach AdamW over 1B FP32 parameters (`multi_tensor_apply` kernels, memory-bound). Measured
  against forward + backward only (111 ms), recompute adds +22.6%.
- *PyTorch does not recompute a whole forward.* Non-reentrant checkpointing stops once the last tensor backward
  needs has been rebuilt. In a GPT-NeoX block that skips the MLP down-projection (its output is only added to the
  residual): the profile shows QKV, attention output and MLP up-projection GEMMs launched 32 times per step and the
  down-projection 16 times. Recompute is therefore 2/3 of a block's GEMMs plus FlashAttention's forward: +21.5% of
  model FLOPs, not +33% (8N/6N). HFU counts this executed work (`common/metrics.py`, corrected after this run;
  as-run values kept as `hfu_*_asrun`).
- *What is left matches the FLOPs:* recompute adds 25.2 ms of kernel time = 12.6 ms GEMMs (the forward's layer
  GEMMs take 19.2 ms; 2/3 of that is 12.8) + 3.1 ms FlashAttention forward + **7.3 ms re-casting FP32 weights to
  BF16** (the copies freed in point 2 are cast again: ~1.8 GB written, a cost specific to AMP + checkpointing) +
  ~2 ms norms/elementwise. GPU idle also rises from 2.9% to 8.0% of the step: the checkpoint machinery adds CPU
  work between kernels. HFU *rises* with checkpointing (0.40 → 0.43): the GPU does more work per second, it is
  just work the model did not need.

**4. Selective "attention-only" checkpointing is not the bargain it is in the literature.** Korthikanti et al.
recompute only the s² attention core: cheap FLOPs, large memory. With FlashAttention there is no s² tensor to
save, so `attn` here recomputes the QKV projection and FlashAttention for 16 layers: +6.4–7.5% for 1.0–2.0 GB,
the same cost per GB as checkpointing every second block (`every2`: +7.1–8.1% for 1.3–2.7 GB). Per GB of
forward/backward peak saved at micro-batch 2, all variants cost about 3% throughput (attn 3.8, every2 3.0, every4
2.8, full 3.2 %/GB). `every4` is the cheapest variant per GB.

**5. Does the freed memory turn into throughput?** Yes, modestly. Larger micro-batches amortise the fixed 80 ms
optimizer step and raise GEMM efficiency: MFU goes from 0.40 (micro-batch 1) to 0.52 (micro-batch 2). Full
checkpointing at micro-batch 6 reaches **14,411 tokens/s, +4.2% over the best non-checkpointed run** (13,826 at
micro-batch 2), and 4% cheaper per token, despite recomputing 21.5% more FLOPs. The best point is the cheapest
variant at the largest batch it allows: **`every4` at micro-batch 3, 14,697 tokens/s (+6.3%)**, but not reliably
on the default allocator (it ran out of memory in 2 of 3 full-length attempts; see point 6). This is the lecture's "checkpointing frees memory → larger micro-batch → higher MFU" (19% →
41% case study) on a small scale: the room is limited because the logits (1.44 GB per sequence), which
checkpointing cannot touch, fill the freed memory after 6 sequences.

**6. Allocator fragmentation decides the last micro-batch.** `every4` at micro-batch 3 passed its 2-step probe
(23.31 GB allocated, 24.35 reserved) and ran out of memory at step 3 of the benchmark: 20.56 GiB allocated, 1.74 GiB
reserved but free, and no free block of the 1.15 GiB requested. **Corrected 23 Nov:** the two follow-up runs
here meant to use `expandable_segments:True` set `PYTORCH_ALLOC_CONF`, which PyTorch 2.9.1 ignores for this
setting, so both ran on the default allocator: `every4` @ 3 then completed 40 steps (14,697 tokens/s) and
`every2` @ 3 repeated its sweep run (435.1 vs 436.0 ms; a reproducibility check, not an allocator control).
The default allocator's outcome near the limit is therefore not deterministic between processes: of three
full-length `every4` @ 3 runs, two ran out of memory (E2 benchmark at step 3; E3 pod at step 2) and one did not.
With `expandable_segments` verified on (E3 pod, harness-applied) it completed (14,500 tokens/s on that pod), and
a same-pod control in E3 shows the setting costs nothing in speed (−0.3%). `every2` at micro-batch 4 failed in
both the sweep and its probe asking for 1.54 GiB (the FP32 logits of 4 sequences) with 2.36 GiB free in two
pieces; re-tested with `expandable_segments` on, it still ran out of memory, at step 5 with ≥ 23.91 GB
allocated against 23.75 GB predicted: there the model is ~0.2 GB low and the configuration simply does not fit.
Consequences: a 2-step probe overstates what fits near the limit (probes are now 4 steps; the `every2` OOM came
only at step 5, so even that is not proof), and `expandable_segments` recovers configurations that fail from
fragmentation at no speed cost, but only when it is really applied.

## 8. Conclusion and limitations

Activation checkpointing recomputes the same math (losses equal to the noise floor of two identical runs) and,
on Pythia-1B in BF16 on a 24 GB card, triples the largest micro-batch (2 → 6) at the cost of +14–16% step
time, well under the textbook +33%. The cost is smaller because PyTorch skips each block's last GEMM in the
recompute (+21.5% FLOPs, not +33%) and because a large, unchanged optimizer step (42% of the micro-batch 1 step)
dilutes it. The memory comes back as throughput only partly: +4.2% at full checkpointing and micro-batch 6, +6.3%
with `every4` at micro-batch 3, because past ~6 sequences the logits, not activations, fill the card. At
micro-batch 1–2 checkpointing saves nothing at the peak, which the optimizer step sets: the obvious next
steps are fused AdamW (removes the 4 GB temporary and should cut the 80 ms step, E4) and a chunked loss.
The memory model, written before the run, predicted every OOM boundary correctly and every non-checkpointed
peak within 0.2 GB; it over-predicted checkpointed runs at large micro-batches by up to 2.2 GB because it kept
autocast's weight copies alive in backward. Refined after the run (`common/memory_model.py`), it predicts every peak of E0–E2
within 0.31 GB. Limitations: one pod, one model, one sequence length; profiles only at micro-batch 1; a single
run per configuration (CV ≤ 0.2%, so differences ≥ 1% are real; `every4` vs `full` at the max-batch point,
14,697 vs 14,411, is 2%; the `every4` run completed on the default allocator only in 1 of 3 attempts). Raw files (3 torch.profiler traces, 2 Nsight Systems reports) are not in the repository (`profiles/raw/` is gitignored); they are
archived on Google Drive: [E2 raw traces](https://drive.google.com/drive/folders/1i-n51fKd88k-7wke_XyuHlz4vixuKswM). To regenerate the profile figures from them, copy that folder to `profiles/raw/` and run `analyze.py`.
