# E4 — Combining techniques on one GPU

> Status: **done** (23 Nov 2026, pod `iiyefr7o4b33eg`, 1× RTX 4090, AMD Ryzen Threadripper 7960X host, EU-RO-1). Sections 2–5 were written before the run (23 Nov); sections 6–8 drafted from `results/` and `plots/`.

> Figures: the images in this README are in [`plots/`](plots/). The submitted ZIP leaves that folder out to stay under the 10 MB upload limit, so if they don't display, they are on Google Drive: [E4 plots](https://drive.google.com/drive/folders/1psXdrsfK6U4smNrdFUU8E0Vee2XfoqDi).

## 1. Question
What is the largest model one 24 GB GPU can train ("max trainable size: before → after"), and which combination of techniques gives the best throughput at each memory budget?

## 2. Hypothesis / prediction (written before running, 23 Nov 2026)
Pythia-1B → 6.9B, seq 2048, micro-batch 1, RTX 4090. Memory from `common/memory_model.py` as
refined after E2 and held out of sample in E3 (every peak within 0.2 GB, every
OOM boundary right). "Fits" = ≤ ~24.7 GB allocated, where E0/E2/E3 ran out of memory. **Every E4
run uses `expandable_segments`** (E3 finding: it costs nothing in speed, and near-limit
boundaries then reflect memory, not fragmentation).

The techniques combined: precision (FP32 / BF16 AMP / BF16 weights with FP32 master copy / pure
BF16), full checkpointing or none, and the optimizer: PyTorch's default **foreach AdamW** (E0–E3),
**fused AdamW** (one kernel per parameter group, no full-size temporary; `common/memory_model.py`), or
**8-bit AdamW** (bitsandbytes, blockwise-quantised moments). Bytes per parameter:

| combination | weights | grads | optimizer | master | persistent | optimizer-step temporary |
|---|---|---|---|---|---|---|
| FP32 / AMP, foreach AdamW | 4 | 4 | 8 | — | 16 | **+4** (sqrt(v) for every parameter at once) |
| FP32 / AMP, fused AdamW | 4 | 4 | 8 | — | 16 | 0 |
| AMP, 8-bit AdamW | 4 | 4 | 2 | — | 10 | 0 |
| BF16 + FP32 master, fused | 2 | 2 | 8 | 4 | 16 | +2 (FP32 grads, BF16 ones freed) |
| pure BF16, foreach | 2 | 2 | 4 | — | 8 | +2 |
| pure BF16, fused | 2 | 2 | 4 | — | 8 | 0 |
| pure BF16, 8-bit AdamW | 2 | 2 | 2 | — | 6 | 0 |

### 2.1 The ladder: largest model, no accumulation (`pareto.yaml`)
Predicted peak (GB); **bold** = the largest model that fits; the next rung is run too, so each
combination's boundary is measured on both sides (blank = not run, predicted far over).

| combination | 1B | 1.4B | 2.8B | 6.9B |
|---|---|---|---|---|
| FP32 (E0) | **20.24** | 28.29 OOM | | |
| AMP (E1) | **20.24** | 28.29 OOM | | |
| AMP + ckpt (E2) | **20.24** | 28.29 OOM | | |
| pure BF16 + ckpt (foreach) | 10.12 | **14.15** | 27.75 OOM | |
| AMP + fused | 17.68 | **24.46** (at the limit) | 45.74 OOM | |
| AMP + ckpt + fused | 16.19 | **22.63** | 44.40 OOM | |
| master + ckpt + fused | **18.21** | 25.46 OOM | | |
| AMP + ckpt + 8-bit | 10.12 | **14.15** | 27.75 OOM | |
| pure + fused | 9.79 | 13.35 | **23.80** (at the limit) | 54.86 OOM |
| pure + ckpt + fused | 8.09 | 11.32 | **22.20** | 54.86 OOM |
| pure + 8-bit | 7.77 | 10.52 | **18.25** | 41.14 OOM |
| pure + ckpt + 8-bit | 6.07 | 8.49 | **16.65** | 41.14 OOM |

1. **Before → after: 1B → 2.8B** (2.7× the parameters) on one 24 GB card, with pure BF16 + fused
   or 8-bit AdamW. 6.9B fits nothing (≥ 41 GB even at 6 B/param): that needs sharding or offload
   (E5, E7).
2. **The cheapest step is fused AdamW: 1B → 1.4B with FP32 master weights unchanged** (AMP +
   checkpointing). The foreach AdamW step, not activations, set the peak of every E0–E3 1B run at
   micro-batch 1; at 1.4B it needs 22.6 GB of state + 5.7 GB of temporary = 28.3 GB. Fused AdamW
   removes the temporary and leaves 22.6 GB. Checkpointing alone saves nothing here (AMP and
   AMP + ckpt both 28.29 at 1.4B): the activations were never the problem at micro-batch 1.
3. Once the temporary is gone, the **forward/backward peak** sets the limit again: AMP + fused
   without checkpointing at 1.4B is 24.46 GB at the start of backward (activations 3.4 GB +
   autocast copies 2.6 GB + logits 1.4 GB on 16.98 GB of state), right at the limit; it may OOM.
4. **The 2.8B wall is model state**: pure BF16 + fused is 8 B/param = 22.2 GB, 8-bit 6 B/param =
   16.7 GB, before any activation. Checkpointing matters only for the no-checkpointing pure +
   fused run (23.80 at the limit, vs 22.20 with checkpointing).
5. 8-bit AdamW with FP32 weights (AMP) reaches 1.4B but not 2.8B (10 B/param = 27.75 GB).

### 2.2 With accumulation, the ladder shrinks for fused and 8-bit AdamW (`throughput.yaml`)
Global batch 24 sequences (49,152 tokens) per step by accumulation at micro-batch 1, as in E3.
The accumulated gradient (4 B/param with FP32 weights, 2 with BF16) is alive under every
micro-batch after the first (`common/memory_model.py`). With foreach AdamW it was hidden behind the optimizer
step (E3: 20.24 GB with or without accumulation); with fused or 8-bit AdamW nothing hides it:

| Pythia-1B | no accumulation | accumulation to 24 | Δ |
|---|---|---|---|
| AMP + ckpt (foreach) | 20.24 | 20.24 | 0 (hidden behind the AdamW step) |
| AMP + ckpt + fused | 16.19 | 19.38 | **+3.19** |
| AMP + fused | 17.68 | 21.73 | **+4.05** |
| AMP + ckpt + 8-bit | 10.12 | 13.31 | +3.19 |
| pure + ckpt + fused | 8.09 | 9.67 | +1.58 |
| pure + ckpt + 8-bit | 6.07 | 7.65 | +1.58 |

6. **AMP + ckpt + fused at 1.4B fits without accumulation (22.63) but not with it (26.70 → OOM)**
   (`gb24_amp_ckpt_fused_model1p4b`). The largest AMP model with accumulation is 1.4B only with
   8-bit AdamW (18.21). Pure BF16 still reaches 2.8B with accumulation: + ckpt + fused 23.98 (at
   the limit), + 8-bit 18.43, no ckpt + 8-bit 23.80 (at the limit).

### 2.3 Throughput
From E1–E3's measured 1B step times (E1: AMP 0.196 s, pure BF16 0.138 s, FP32 0.395 s at
micro-batch 1; E3: global batch 24 at 3.10 s without and 3.72 s with full checkpointing):

  step = k · t_fb + (k − 1) · t_add + t_opt,  k = 1 (no accumulation) or 24

- **t_opt**: foreach AdamW 80.5 ms measured (E2/E3 profiles, FP32 parameters), ~40 ms for BF16
  parameters (E1's 410M profile: half the FP32 time). Fused, a memory-bound single pass at
  ~85% of 920 GB/s: FP32 parameters read p, g, m, v and write p, m, v = 28 B/param → **~35 ms**;
  BF16 = 14 B/param → **~20 ms**. 8-bit (FP32 weights) 16 B/param → **~25 ms**; 8-bit (BF16) 10
  B/param → **~15 ms**.
- **t_fb** per sequence: AMP 0.115 s, AMP + ckpt 0.141 s (E3), pure 0.098 s (E1 minus its ~40 ms
  step), pure + ckpt 0.117 s (+19 ms recompute: E2's +26 ms minus its 7.3 ms autocast re-cast,
  which BF16 weights do not have), FP32 0.314 s.
- **t_add** (gradient accumulation, read-read-write): 11.2 ms for FP32 gradients (E3 profile),
  ~6 ms for BF16.

Predicted tokens/s, Pythia-1B (1.4B ≈ ÷ 1.45 and 2.8B ≈ ÷ 2.86, the ratio of model FLOPs per token):

| combination | no accumulation | accumulation to 24 | peak GB w/ accumulation |
|---|---|---|---|
| FP32 | 5,180 | 6,240 | 21.99 |
| AMP | 10,450 | 15,860 (E3: 15,859) | 21.73 |
| AMP + fused | **13,600 (+30%)** | 16,090 (+1.5%) | 21.73 |
| AMP + ckpt | 9,210 | 13,210 | 20.24 |
| AMP + ckpt + fused | 11,600 | 13,380 | 19.38 |
| AMP + ckpt + 8-bit | 12,300 | 13,420 | 13.31 |
| master + ckpt + fused | 12,340 | — | — |
| pure + ckpt (foreach) | 13,050 | — | — |
| pure + fused | 17,360 | **19,580** | 11.82 |
| pure + ckpt + fused | 14,950 | 16,570 | 9.67 |
| pure + 8-bit | 18,120 | **19,620** | 9.79 |
| pure + ckpt + 8-bit | 15,520 | 16,600 | 7.65 |

7. **Fused AdamW is a large speed win without accumulation (+30% for AMP) and almost none with
   it (+1.5%)**: accumulation already amortises the optimizer step over 24 sequences (E3). Same
   for 8-bit AdamW. Its value under accumulation is memory and the ladder, not speed.
8. **Pure BF16 without checkpointing is predicted fastest (~19,600 tok/s, MFU ≈ 0.74)**: no
   autocast casts, half the elementwise traffic, and at 1B it fits without checkpointing. Its
   price is numerics (E1: +0.9% loss at 1,000 steps), checked below.
9. **Predicted 1B frontier at global batch 24** (memory ↑, throughput ↑): pure + ckpt + 8-bit
   (7.7 GB, 16.6k) → pure + 8-bit (9.8 GB, 19.6k). Every AMP combination is dominated by it.
   Keeping FP32 master weights (no drift), the frontier is AMP + ckpt + 8-bit (13.3 GB, 13.4k) →
   AMP + fused (21.7 GB, 16.1k). FP32 is dominated by everything (2.5× slower than AMP, same memory).

### 2.4 Largest micro-batch at global batch 24 (`maxbatch.yaml`, Pythia-1B)
E3 showed a larger micro-batch helps only through per-micro-batch fixed costs (gradient add,
autocast re-cast, launch gaps): +14% from 1 to 4 with full checkpointing.

| combination | largest micro-batch (pred GB) | next (pred GB) | tokens/s at mb 1 → at max |
|---|---|---|---|
| AMP + ckpt + fused | 4 (23.49) | 6 (26.23) | 13,380 → ~15,200 (E3 foreach: 15,004) |
| pure + fused | 4 (22.99) | 6 (30.44) | 19,580 → ~20,000–21,500 (no re-cast to save) |
| pure + ckpt + 8-bit | 8 (18.68) | 12 (24.99, at the limit) | 16,600 → ~18,000 |

### 2.5 Correctness (`correctness.yaml`, Pythia-160M, 500 steps vs BF16 AMP + foreach AdamW)
10. Fused AdamW: at the noise floor (`corr_amp_repeat`): same update, one kernel.
11. 8-bit AdamW: above the noise floor but small (Dettmers et al. 2022 report matching 32-bit Adam).
12. Pure BF16 (fused or 8-bit): drifts as in E1 (max |Δloss| 0.104 at 200 steps). Pure BF16
    points are marked † on the Pareto plots, which also draw the frontier without them.

### 2.6 Profile (`profile.yaml`, 1B, micro-batch 1, full checkpointing)
Optimizer phase: foreach 80.5 ms (E2) → fused ≥ 31 ms, 8-bit ≥ 18 ms, pure BF16 fused ≥ 15 ms
(compulsory traffic at 920 GB/s; the ~35 / 25 / 20 ms above assume ~85% of it). Forward and
backward unchanged by the optimizer.

### 2.7 What E4 tests in the memory model (out of sample)
Fused AdamW (no temporary), 8-bit state (2 B/param; bitsandbytes adds ~0.03 B/param of block
scales, so ~2.05 GB measured on 1B), pure BF16 without checkpointing (its backward-start branch
never set a measured peak before), and 1.4B / 2.8B (only 160M–1B so far). Expected: every peak
within ~0.3 GB. Near-limit points where the boundary could go either way: AMP + fused 1.4B
(24.46), pure + fused 2.8B (23.80), with accumulation pure + ckpt + fused 2.8B (23.98) and pure +
8-bit 2.8B (23.80), and micro-batch 12 of pure + ckpt + 8-bit (24.99).

Predictions come from `common/memory_model.py`; every result JSON also stores the
prediction for its exact configuration under `prediction`, and `analyze.py` recomputes it with
the current model.

(The first version of this section, from 21 Nov, predated E0–E3: no fused AdamW, no
accumulation, foreach AdamW everywhere, and it expected AMP + checkpointing to stay at 1B for
the wrong reason, "state still 16 B/param", when it is the 4 B/param step temporary.)

## 3. Setup
1× RTX 4090 (24 GB), Secure Cloud. Pythia-1B → 6.9B (160M for correctness), seq 2048. Every
run: `alloc_conf: "expandable_segments:True"` (applied and verified by the harness).
Hardware details: `hardware/<pod-type>/<pod-id>/` (linked from each result's `env.pod_id`).
Software: `runpod/pytorch:2.1.0-cu1281-torch291-ubuntu2404` (PyTorch 2.9.1, CUDA 12.8),
bitsandbytes 0.50.2; versions in each result's `env`.

## 4. Method
In `run.sh` order (estimated ~75 min of GPU time before the run; measured ~31 min of run time):
1. `scripts/check_bnb.py` (seconds): 8-bit AdamW had never run on a GPU in this project; three
   steps on FP32 and BF16 parameters, moments must be 8-bit and the update must track AdamW.
2. `correctness.yaml`: 6 runs, Pythia-160M, micro-batch 4, 500 steps, loss and grad norm per
   step; reference `corr_amp`, noise floor `corr_amp_repeat`.
3. `pareto.yaml`: 12 combinations × the model ladder, micro-batch 1, no accumulation, 10 warm-up
   + 30 measured steps; 36 runs, 12 predicted to OOM. Each combination runs up to and including
   its first predicted-OOM rung, so **the ladder comes from full 40-step runs**, not a binary
   search with short probes (the old `maxmodel.yaml`): a near-limit run can fail late (E3:
   step 5).
4. `throughput.yaml`: global batch 24 by accumulation at micro-batch 1, 2 warm-up + 8 measured
   optimizer steps (each = 24 forward/backward passes); 10 combinations on 1B, those predicted
   to fit on 1.4B and 2.8B, plus `gb24_amp_ckpt_fused_model1p4b` (predicted OOM, §2.2); 19 runs.
5. `maxbatch.yaml`: 1B, global batch 24, binary search over micro-batch 1–12 (4-step probes),
   then a measured run at the largest that fits; 3 combinations.
6. `profile.yaml` (evidence only, not timing): torch.profiler on 1B for foreach / fused / 8-bit
   AdamW and pure BF16 + fused.

Measurement protocol (the same in every experiment; top-level README, `common/train.py`). Median and IQR of the measured steps, peak memory overall and
per phase, model-state bytes counted from the tensors, one fresh process per configuration,
GPU clocks / temperature / throttle reasons from `nvidia-smi` during every run, $ per million
tokens. Timing never comes from profiled runs.

Not included (limitations): chunked / fused cross-entropy (E2 finding; the logits
are 1.4 GB per sequence) is not implemented in the harness; FP32 master weights in BF16
(`bf16_master`) are run only with fused AdamW and full checkpointing (E1 measured the rest);
`fp16_amp` is left out (E1: same memory as BF16 AMP, slightly slower).

## 5. How to reproduce
```bash
bash E4_composition/run.sh                 # on the pod, after setup.sh
bash E4_composition/run.sh --dry-run       # on the Mac: every run, nothing executed
```
Analysis (on the Mac, after `bash scripts/pull_from_pod.sh <ip> <port> --raw`):
```bash
uv run python E4_composition/analyze.py
uv run python report/build_figures.py      # max-model ladder and the 1B frontier for the report
```
Outputs: `plots/ladder.png`, `plots/pareto.png`, `plots/memory_model.png`,
`plots/best_throughput.png`, `plots/correctness.png`; tables `results/summary_gb1.md`,
`summary_gb24.md`, `max_model.md` (+ `.csv`), `fused_vs_accumulation.md`, `memory_model.md`,
`oom_boundary.md`, `max_batch.md`, `correctness.md`, and the profiling tables.

## 6. Results
Pod `iiyefr7o4b33eg`: acceptance passed with the fastest host CPU so far (2.9 µs per launch, 46 ns
per loop step; E0–E3 pods 7.7–14.6 µs), BF16 169.3 TFLOP/s, 920 GB/s, PCIe Gen 4 ×16 (26.6 GB/s
H2D). The no-accumulation AMP run repeats E1 within 0.6% (10,530 vs 10,466 tok/s) and the
accumulated one E3 within 0.8% (15,983 vs 15,859), with identical peaks, so the faster CPU does
not change the 1B numbers. `check_bnb.py` passed (8-bit update within 0.7% / 2.9% of AdamW for
FP32 / BF16 parameters). 65 runs + 3 searches (9 probes), **all completed, none failed**; ~31 min
of run time, ~50 min of pod time (~$0.75). Every run used `expandable_segments` (verified).

### 6.1 The ladder: largest model on one 24 GB GPU (`plots/ladder.png`, `results/max_model.md`)
Predictions in parentheses in §6.1–6.3 are the model before the run (as-run); `results/` and `plots/` show
the refined model (§6.6, §7 point 9), which differs only for pure / master runs and (by the 8-bit block
scales, +0.03 B/param) the 8-bit runs.

| combination | no accumulation | peak GB (pred) | accumulation to 24 | peak GB (pred) |
|---|---|---|---|---|
| FP32 / AMP / AMP + ckpt (foreach, E0–E3) | **1B** (1.4B OOM) | 20.25 (20.24) | 1B | 20.25–22.04 |
| AMP + fused | 1B (1.4B OOM at step 1, pred 24.46) | 17.79 (17.68) | 1B | 21.84 (21.73) |
| **AMP + ckpt + fused** | **1.4B** | 22.67 (22.63) | 1B (1.4B OOM, pred 26.70) | 19.37 (19.38) |
| AMP + ckpt + 8-bit | **1.4B** (2.8B OOM) | 14.23 (14.15) | **1.4B** | 18.31 (18.21) |
| master + ckpt + fused | 1B (1.4B OOM) | 18.44 (18.21) | — | — |
| pure + ckpt (foreach) | 1.4B (2.8B OOM) | 14.17 (14.15) | — | — |
| **pure + fused** | **2.8B** | 23.98 (23.80) | 1.4B (2.8B not run) | 16.22 (16.18) |
| **pure + ckpt + fused** | **2.8B** (6.9B OOM) | 22.23 (22.20) | **2.8B** | 23.81 (23.98) |
| **pure + 8-bit** | **2.8B** (6.9B OOM) | 18.52 (18.25) | **2.8B** | 24.07 (23.80) |
| **pure + ckpt + 8-bit** | **2.8B** (6.9B OOM) | 16.77 (16.65) | **2.8B** | 18.35 (18.43) |

**Max trainable model: 1B → 2.8B** (2.7× the parameters), as predicted; with FP32 master weights
**1B → 1.4B**, through fused AdamW alone (no accumulation) or 8-bit AdamW (either). 6.9B fits
nothing.

### 6.2 Throughput, Pythia-1B (`results/summary_gb1.md`, `summary_gb24.md`, `plots/pareto.png`)
| combination | no accumulation: tok/s (pred) | peak GB | accumulation to 24: tok/s (pred) | peak GB | MFU (gb24) |
|---|---|---|---|---|---|
| FP32 | 5,139 (5,180) | 20.25 | 6,165 (6,240) | 22.04 | 0.47 |
| AMP | 10,530 (10,450) | 20.25 | 15,983 (15,860) | 21.84 | 0.61 |
| AMP + fused | 13,492 (13,600) | 17.79 | 16,197 (16,090) | 21.84 | 0.61 |
| AMP + ckpt | 9,290 (9,210) | 20.25 | 13,241 (13,210) | 20.25 | 0.50 |
| AMP + ckpt + fused | 11,519 (11,600) | 16.22 | 13,274 (13,380) | 19.37 | 0.50 |
| AMP + ckpt + 8-bit | 12,239 (12,300) | 10.19 | 13,451 (13,420) | 13.33 | 0.51 |
| master + ckpt + fused | 12,252 (12,340) | 18.44 | — | — | — |
| pure + ckpt (foreach) † | 13,084 (13,050) | 10.14 | — | — | — |
| pure + fused † | 15,371 (17,360) | 9.76 | 19,816 (19,580) | 11.78 | 0.75 |
| pure + ckpt + fused † | 13,462 (14,950) | 8.12 | 16,756 (16,570) | 9.50 | 0.64 |
| pure + 8-bit † | 16,860 (18,120) | 7.77 | **19,958** (19,620) | 9.79 | **0.76** |
| pure + ckpt + 8-bit † | 14,554 (15,520) | 6.13 | 16,894 (16,600) | 7.51 | 0.64 |

† = loss drifts (§6.4). Step-time CV ≤ 3% everywhere (≤ 1.4% at global batch 24) except two 8-bit runs without accumulation
(0.15–0.18), each from a single 2× step (step 13); their medians are unaffected.

**Pareto frontier at global batch 24, 1B:** pure + ckpt + 8-bit (7.5 GB, 16.9k) → pure + 8-bit
(9.8 GB, 20.0k). With FP32 master weights (no drift): AMP + ckpt + 8-bit (13.3 GB, 13.5k) →
AMP + fused (21.8 GB, 16.2k). FP32 is dominated by everything. Exactly the predicted frontier (§2.3 item 9).

### 6.3 Largest micro-batch at global batch 24 (`results/max_batch.md`, `plots/best_throughput.png`)
| combination | max micro-batch (pred) | peak GB (pred) | tok/s at mb 1 → max | MFU at max |
|---|---|---|---|---|
| AMP + ckpt + fused | 4 (4) | 23.4 (23.5) | 13,274 → 15,255 (+14.9%) | 0.58 |
| pure + fused † | 4 (4) | 22.8 (23.0) | 19,816 → **20,423** (+3.1%) | **0.77** |
| pure + ckpt + 8-bit † | **12** (8; 12 predicted 24.99) | 22.8 (25.0) | 16,894 → 17,494 (+3.6%) | 0.66 |

**20,423 tok/s (MFU 0.77) is the best single-GPU throughput of the project** (E3: 15,859; E2: 14,697).

### 6.4 Correctness (`results/correctness.md`, `plots/correctness.png`; Pythia-160M, 500 steps)
| run | max \|Δloss\| vs BF16 AMP + foreach | × noise floor | final loss |
|---|---|---|---|
| noise floor (identical re-run) | 0.0044 | 1.0 | 5.797 |
| fused AdamW | 0.0041 | 0.94 | 5.796 |
| 8-bit AdamW | 0.0101 | 2.3 | 5.796 |
| pure BF16 + fused | 0.116 | 26 | 5.818 |
| pure BF16 + 8-bit | 0.114 | 26 | 5.812 |

### 6.5 Optimizer step (`results/profile_phases.md`; microbenchmark `results/extra/optimizer_bench.json`)
| optimizer | parameters | profile, 1B (ms) | microbenchmark (ms) | G params/s | compulsory B/param | achieved GB/s | step temporary |
|---|---|---|---|---|---|---|---|
| foreach AdamW | FP32 | 80.5 | 80.6 | 12.6 | 28 | 352 (38%) | 4.05 GB |
| foreach AdamW | BF16 | — | 40.9 | 24.7 | 14 | 346 (38%) | 2.02 GB |
| fused AdamW | FP32 | 37.9 | 37.9 | 26.7 | 28 | **747 (81%)** | 0 |
| fused AdamW | BF16 | 36.5 | 35.9 | 28.2 | 14 | 394 (43%) | 0 |
| 8-bit AdamW | FP32 | 22.9 | 26.0 | 38.9 | 16 | 622 (68%) | 0 |
| 8-bit AdamW | BF16 | — | 23.5 | 43.1 | 10 | 431 (47%) | 0 |

The microbenchmark (`scripts/bench_optimizer.py`, run on the same pod after the sweep) times one
step on parameters with Pythia-1B's exact shapes, outside the training loop.

### 6.6 Memory model (`plots/memory_model.png`, `results/memory_model.md`, `results/oom_boundary.md`)
**With the model as it stood before the run** (the out-of-sample test): 43 of 44 measured peaks
within 0.27 GB (most within 0.1), out of sample for fused AdamW, 8-bit AdamW, pure BF16 without
checkpointing and 1.4B / 2.8B. The exception: pure + ckpt + 8-bit at micro-batch 12, 22.8 GB
measured vs 25.0 predicted (−2.2 GB). OOM boundary: 56 of 58 runs on the predicted side; the two
others are AMP + fused at 1.4B (24.46 predicted, OOMed at step 1 with 24.52 allocated: the
predicted "at the limit") and that micro-batch-12 run.

**After the refinement fitted on these runs** (23 Nov, §7 point 9; the tables and plots in
`results/` and `plots/` use it, the as-run prediction stays in each result as `pred_peak_asrun_gb`):
all 44 peaks within 0.23 GB, every BF16-weight run within 0.07 GB (most within 0.03) except the BF16-master
optimizer step (+0.23); OOM boundary 57 of 58 (only the at-the-limit AMP + fused 1.4B run).
The accumulated gradient appears exactly as predicted (`results/fused_vs_accumulation.md`):
+4.05 GB for AMP + fused (pred 4.05), 0.00 for foreach AMP + ckpt (hidden behind the AdamW step,
pred 0), +2.02 GB for pure + fused (pred 2.02).

## 7. Analysis
1. **The optimizer step, not activations, was the single-GPU memory wall for E0–E3's setup.** At
   micro-batch 1 every FP32-weight combination of the 1B model with foreach AdamW (FP32, AMP, AMP +
   ckpt) peaks at 20.25 GB, in the optimizer step
   (16 B/param of state + 4 B/param of `sqrt(v)` temporary, measured 4.05 GB). At 1.4B that branch
   needs 28.3 GB, so FP32, AMP and AMP + checkpointing all fail at 1.4B, and checkpointing cannot help:
   activations are not what fills the card. Fused AdamW updates tensor by tensor with no full-size
   temporary (0.00 GB in the microbenchmark), which leaves 22.6 GB and **trains 1.4B with FP32 master
   weights and identical numerics** (loss within the noise floor, §6.4). Without checkpointing the
   forward/backward peak takes over at 1.4B (24.5 GB at the start of backward) and runs out, as
   predicted at the limit; checkpointing is what turns the freed 5.7 GB into a fit.
2. **Beyond 1.4B the wall is model state itself**, not any transient: 2.8B needs 16 B/param × 2.78B
   = 44 GB with FP32 master weights. Only fewer bytes per parameter get past it: pure BF16 (8 B/param
   with fused, 22.2 GB) or 8-bit moments (6 B/param in pure BF16, 16.7 GB; 10 B/param with FP32
   weights, 27.8 GB, still too much). 6.9B needs ≥ 41 GB at 6 B/param: sharding (E5) or offload (E7).
3. **Fused AdamW is a speed technique only where the optimizer step is not amortised.** Without
   accumulation it is +28% (AMP, predicted +30%); at global batch 24 it is +1.3% (predicted +1.5%):
   the 43 ms it saves is spread over 24 sequences. Same for 8-bit AdamW (+32% vs +1.6% over foreach AMP + ckpt).
   Under accumulation, these optimizers matter for memory, not speed.
4. **Accumulation and the optimizer trade the same memory.** Foreach AdamW's 4 B/param step temporary
   and accumulation's 4 B/param of live gradients never coincide, so with foreach AdamW accumulation
   is free at the peak (AMP + ckpt: +0.00 GB). Remove the temporary (fused) and the gradients become
   the peak (+3.14 GB, pred 3.19): AMP + ckpt + fused trains 1.4B only without accumulation (OOM at
   step 1 with it, pred 26.7 GB). 8-bit AdamW frees 6 B/param, enough to keep 1.4B with
   accumulation (18.3 GB). So the ladder depends on the batch regime, and both answers belong in
   the report.
5. **Why fused AdamW on BF16 parameters is not 2× faster than on FP32** (the one throughput
   prediction that missed: pure BF16 without accumulation 6–11% below prediction). The microbenchmark
   shows fused AdamW moving FP32 parameters at 747 GB/s (81% of the 920 GB/s copy bandwidth, i.e.
   memory-bound) but BF16 parameters at the same ~27–28 G params/s, 394 GB/s: with half the bytes it
   is no longer memory-bound, and the per-element work (the update is computed in FP32 after
   up-converting every operand) sets its rate. The same holds for 8-bit AdamW (39 → 43 G params/s,
   not 1.6× faster). Using the measured 36 ms and 23.5 ms instead of the assumed 20 and 15, the
   predictions become 15,280 and 16,860 tok/s (measured 15,371 and 16,860). The foreach
   implementation is at 38% of bandwidth for either dtype: its many passes over separate temporaries,
   not bytes, are what it pays for.
6. **Pure BF16 without checkpointing is the fastest configuration (19,958 tok/s, MFU 0.76 at
   micro-batch 1; 20,423 / 0.77 at micro-batch 4)**, 25–28% above E3's best. Relative to AMP it
   removes the autocast weight casts (copy/cast kernels 27.3 → 7.5 ms per step in the profile), halves
   the gradient-add and optimizer traffic, and it fits without recompute. But its loss drifts 26×
   the noise floor in 500 steps (+0.02 final loss on 160M, as E1 found at 1,000 steps), with fused or
   8-bit AdamW alike. The drift comes from BF16 weights (updates below BF16's resolution are lost),
   not from the optimizer. So it is the frontier's fastest point, and not a free one.
7. **8-bit AdamW is the best memory technique that keeps FP32 master weights.** Loss within 2.3× the
   noise floor (0.010) and the same final loss at 500 steps, 6 B/param less state (2.06 GB measured
   for 1B vs 2.02 predicted; the extra 0.04 GB is bitsandbytes' block scales, now in the model: 2.05), and a 23 ms step. On the
   FP32-master frontier it is the low-memory end (13.3 GB at global batch 24); AMP + fused is the fast
   end (21.8 GB).
8. **A larger micro-batch helps where per-micro-batch fixed costs exist** (E3): +14.9% for AMP + ckpt
   + fused at micro-batch 4 (the gradient add and the autocast re-cast during recompute are paid 6×
   instead of 24×), only +3% for pure BF16, which has no re-cast and half the add.
9. **Memory model.** It held out of sample on the new optimizers, precisions and sizes (43 of 44 peaks
   within 0.27 GB; every boundary right except one run predicted at the limit). Its one real error:
   pure BF16 + checkpointing at micro-batch 12 is over-predicted by 2.2 GB, ~1.8 B per logit at both
   the forward peak and the start of backward (18.3 vs 22.5, 20.8 vs 25.0 GB). The loss-tensor
   constants (12 / 14 B per logit) were fitted on AMP runs (E0–E2); in pure BF16 the loss holds less,
   which only shows when the logits are large (1.24 G elements at micro-batch 12). At micro-batch 1 it
   is the 0.14–0.17 GB over-prediction of every pure + ckpt run. **Refined after the run**
   (`common/memory_model.py`, 23 Nov): a least-squares fit over 74 forward / backward phase
   peaks of every BF16-weight run (E1 + E4: pure and master, 410M–2.8B, micro-batch 1–12, with and
   without checkpointing and accumulation) gives **10.2 / 12.2 B per logit** at the forward peak /
   start of backward (AMP: 12 / 14), and **+2.3·sbh per un-checkpointed layer** (36.3 sbh, not 34).
   The two nearly cancel at micro-batch 1 without checkpointing, which is why E1's pure and master
   peaks were already right; with checkpointing only the logit term remains, and it grows with the
   micro-batch. Residuals ≤ 0.11 GB (rms 0.04). The 8-bit optimizer state now also counts
   bitsandbytes' FP32 block scales (2 × 4 B per 256 elements: 2.03 B/param; 2.06 GB measured on
   1B). Which tensor the ~2 B per logit is has not been identified (a memory snapshot of one pure
   vs one AMP step at micro-batch 12 would show it). No E4 conclusion changes.

## 8. Conclusion and limitations
On one 24 GB RTX 4090 the largest trainable Pythia grows from **1B to 2.8B** by combining pure BF16
with fused or 8-bit AdamW (and checkpointing for headroom); keeping FP32 master weights, from **1B to
1.4B**, via fused AdamW (no accumulation) or 8-bit AdamW (with or without). The deciding term was
the optimizer step's 4 B/param temporary, then model state, never activations at micro-batch 1. The
fastest configuration is pure BF16 without checkpointing at global batch 24 (20,423 tok/s, MFU 0.77,
1.28× E3's best), at the cost of measurable loss drift; the fastest without drift is AMP + fused
AdamW (16,197 tok/s). Every throughput at global batch 24 was predicted within 1.7% and every peak
but one within 0.27 GB, before the run (all within 0.23 GB after refining the BF16-weight constants
on these runs). Limitations: one pod and one sequence length; correctness is
500 steps on 160M (drift over a full training run is larger); chunked cross-entropy, `fp16_amp` and
FP8 were not tested; the memory model's BF16-weight constants are fitted on E1/E4 (§7 point 9), and
the cause of the smaller loss footprint is not identified. Raw files (torch.profiler traces of four combinations) are not in the repository (`profiles/raw/` is gitignored); they are
archived on Google Drive: [E4 raw traces](https://drive.google.com/drive/folders/1fC-NM2ayghfWd6KQFPk7Ij-BAOiNWr64). To regenerate the profile figures from them, copy that folder to `profiles/raw/` and run `analyze.py`.
