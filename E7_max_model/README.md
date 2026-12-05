# E7 — Largest model with everything combined

> Status: **run 24 Nov 2026** (pod `cxugow1fr9kffr`, 4× A100 SXM 80 GB; prepared and run the same day).
> Sections 1–5 were written before the run; sections 6–8 from `results/` and `plots/` afterwards.

> Figures: the images in this README are in [`plots/`](plots/). The submitted ZIP leaves that folder out to stay under the 10 MB upload limit, so if they don't display, they are on Google Drive: [E7 plots](https://drive.google.com/drive/folders/1WRpEW0m79KqvwXq7oUD3EOUpLcXG2gS9).

## 1. Question
What is the largest Pythia model we can train on 24 GB GPUs when every technique is combined: mixed precision, full checkpointing, sharding (DDP → ZeRO-1 → FSDP grad-op → FSDP full) and CPU offload? What sets each configuration's limit, and what does the largest model cost in throughput?

Three sub-questions:
1. **Mode ladder at p = 4.** Largest model per sharding mode (same model, same cap, same pod).
2. **Max model vs GPU count.** FSDP full shards all model state (16/p B/param under AMP, 8/p in pure BF16), so the largest model should double with each doubling of p.
3. **Offload.** With weights, gradients and Adam state on the host, does the GPU still limit anything, and what does training 6.9B / 12B this way cost?

## 2. Hypothesis / prediction (written before running)
All numbers come from `common/memory_model.py` (multi-GPU terms refined after E5; held within 0.013 GB on E6's 38 A100 peaks). `uv run python E7_max_model/analyze.py --predict` regenerates them (`results/predictions.md`, `results/predictions_max.md`). Every GPU is capped at **24.6 GB** of caching-allocator memory, as in E6. BF16 AMP unless noted, full checkpointing, micro-batch 1, seq 2048, no accumulation, foreach AdamW (FSDP drops fused).

**Largest model per configuration** (peak GB per GPU; first predicted OOM in brackets):

| configuration | p = 1 | p = 2 | p = 4 |
|---|---|---|---|
| DDP | (1B, E4) | | **1B** 20.2 (1.4B: 28.3) |
| ZeRO-1 | | | **1.4B** 18.2 (2.8B: 34.6) |
| FSDP grad-op (≈ZeRO-2) | | | **2.8B** 15.7 (6.9B: 36.3) |
| FSDP full (ZeRO-3) | **1B** 20.2 (1.4B: 28.3) | **1.4B** 14.1 (2.8B: 27.8) | **2.8B** 13.9 (6.9B: 34.3) |
| FSDP full + pure BF16 | **1.4B** 14.1 (2.8B: 27.8) | **2.8B** 13.9 (6.9B: 34.3) | **6.9B** 17.1 (12B: 29.6) |
| FSDP full + CPU offload | **12B** 3.3 GPU / 190 GB host | | **12B** 3.3 GPU / 190 GB host |

Headlines:
- **p = 4: 1B (DDP) → 1.4B (ZeRO-1) → 2.8B (FSDP) → 6.9B (FSDP + pure BF16, no offload) → 12B (offload).** Single GPU: 1B (E0, FP32) → 2.8B (E4, pure BF16 + fused/8-bit AdamW).
- **The largest model doubles with p** for FSDP full: AMP 1B → 1.4B → 2.8B, pure BF16 1.4B → 2.8B → 6.9B. The bound is the sharded model state, 24.6·p/16 (AMP) and 24.6·p/8 (pure) billion parameters: 1.5 / 3.1 / 6.2 B and 3.1 / 6.2 / 12.3 B. Each largest fit is 45–66% of its bound: the next Pythia size is 2–2.5× larger, and activations, the logits, the gathered root (embeddings) and the foreach temporary take the rest. ZeRO-1 and grad-op sit below FSDP full because they keep replicated weights and gradients (ZeRO-1: 8 B/param + autocast copies) or the whole unsharded BF16 model (grad-op) on every GPU.
- **Every boundary has ≥ 3 GB of margin on both sides** (largest fit ≤ 20.2 GB, smallest OOM ≥ 27.8 GB), so each outcome tests the model, not fragmentation luck.
- **Where each OOM happens.** AdamW creates its state lazily in the first `optimizer.step()`, so step 0's forward and backward run without it. Every predicted OOM except ZeRO-1's comes **at step 0's optimizer step** (state + foreach temporary); ZeRO-1 at 2.8B runs out **in step 0's forward pass** (replicated weights and gradient buckets, 22.2 GB, plus autocast copies). Pure BF16 at 12B (p = 4) would hold its model state (23.7 GB) but not the foreach temporary or the end of backward.
- **Offload removes the GPU limit.** The GPU holds activations, the logits (1.45 GB) and the root's gathered parameters: **2.8 GB at 6.9B and 3.3 GB at 12B, at p = 1 as at p = 4.** 12B is the top of the Pythia family, so the ladder ends there; the limit becomes host RAM: 16 B/param of pinned FP32 state, **110 GB (6.9B) and 190 GB (12B) in total**, the same at any p (each rank holds 16/p). The pod needs ≥ 250 GB (E6's had 471 GB). On 471 GB the host-RAM bound is ~28B parameters under AMP ((471 − 4 × ~4 GB) / 16 B).
- **Pythia-12B on a single 24 GB GPU** with offload (p = 1): predicted 3.3 GB on the GPU.

**Throughput** (from E6's A100 measurements: FSDP full 1.4B at p = 4 = 0.226 s per step; offload 1B / 1.4B at p = 4 = 0.65 / 0.88 s and at p = 2 = 1.05 / 1.36 s, i.e. ~0.58 s per billion parameters at p = 4, mostly the CPU AdamW step and host copies):

| run | step (s) | tokens/s |
|---|---|---|
| FSDP full 2.8B, p = 4 | ~0.45 | ~18,000 |
| FSDP full + pure BF16 6.9B, p = 4 | ~0.9–1.1 | ~8,000 (MFU ~0.25) |
| offload 6.9B, p = 4 | ~4–5 | ~1,800 |
| offload 12B, p = 4 | ~7–8 | ~1,000 |
| offload 6.9B / 12B, p = 1 | ~10 / ~20 | ~200 / ~100 |

So offload trains 6.9B about **4–5× slower** than pure-BF16 FSDP on the same four GPUs, and the CPU sets the speed: the GPUs are idle most of each offload step (profile: GPU idle ≥ 70%).

**Host RAM measured vs predicted.** The offloaded state is 16 B/param; on top come each process's own RAM (~3–5 GB: Python, CUDA context, NCCL/gloo buffers) and pinned staging buffers. Prediction: container footprint ≈ offloaded state + 4 × ~4 GB at p = 4.

**Correctness.** (1) Pure BF16 under FSDP and FSDP + offload (gathers and the reduce-scatter in BF16) vs pure BF16 on one GPU: within a few times the noise floor of two identical single-GPU runs, as E5/E6's AMP FSDP runs were (3–6×). (2) Offload vs FSDP full at 2.8B, p = 4 (AdamW on the CPU vs the GPU, same FP32 math): at the floor.

## 3. Setup
4× A100 SXM 80 GB (Secure Cloud, NVLink; E6's pod type), each process capped at 24.6 GB of allocator memory (`memory_cap_gb`, what an RTX 4090's allocator reaches; see E6), so "fits" means "fits on 24 GB cards". `expandable_segments` on every run. Pod acceptance: `setup.sh --require multigpu,nvlink,offload --min-ram-gb 250`. NVLink only affects speed: no result here depends on the interconnect except throughput.
Hardware details: `hardware/<pod-type>/<pod-id>/` (linked from each result's `env.pod_id`).
Software: `runpod/pytorch:2.1.0-cu1281-torch291-ubuntu2404` (PyTorch 2.9.1, CUDA 12.8), versions in each result's `env`.

## 4. Method
- `configs/ladder.yaml`: **full runs, not a search** (E4's decision): each configuration runs its largest predicted-fitting rung and its first predicted-OOM rung (3 + 10 measured steps; offload 2 + 5), so both sides of every boundary are measured. One file for all GPU counts: `run.sh` calls it at p = 1, 2, 4 and the variant key `nproc_in` gives each p its own rungs. 22 runs.
- `configs/correctness.yaml`: the two paths new in E7 (pure BF16 under FSDP and offload; offload at 2.8B), 10 steps at global batch 4 with grad norms, against references and noise-floor repeats. 7 runs, first in the session.
- `configs/profile.yaml`: torch.profiler on the two ways to train 6.9B at p = 4 (pure-BF16 FSDP, AMP offload). 2 runs.
- **New measurements:** host RAM per run (`common/hostmem.py`: peak RSS per rank, and the container's memory sampled from before the build to the end); where an OOM happened (`[train] rank r: out of memory in <phase> at step <n>` in the log, also for multi-process runs, which write no result); a run killed by the kernel for lack of host RAM is recorded as `host_oom` (the cgroup's OOM-kill counter), not `failed`.
- Measurement protocol (the same in every experiment; top-level README, `common/train.py`). Peak memory overall and per phase, model-state bytes counted from the tensors (CPU and GPU), one fresh process per configuration. Timing never comes from profiled runs.

## 5. How to reproduce
```bash
bash setup.sh --require multigpu,nvlink,offload --min-ram-gb 250          # on the pod
NPROCS="1 2 4" bash E7_max_model/run.sh                                  # 31 runs, ~30 min measured (estimate 35–45)
```
`run.sh` records `nvidia-smi topo -m`, refuses a pod with less than 250 GB of host RAM (`HPC_ALLOW_LOW_RAM=1` overrides; the 12B offload runs would then end in `host_oom`), then runs correctness → ladder (p = 1, 2, 4) → profiles. Expected OOMs: `ddp_model1p4b_p4`, `zero1_model2p8b_p4`, `fsdp_grad_op_model6p9b_p4`, `fsdp_full_model{1p4b_p1,2p8b_p2,6p9b_p4}`, `fsdp_full_pure_model{2p8b_p1,6p9b_p2,12b_p4}`.
Analysis (on the Mac, after `bash scripts/pull_from_pod.sh <ip> <port> --raw`):
```bash
uv run python E7_max_model/analyze.py
uv run python report/build_figures.py       # report/figures/max_model_ladder.png: E0 → E4 → E7
```

## 6. Results
**Pod** `cxugow1fr9kffr` (Secure Cloud, US-MD-1): 4× A100 SXM 80 GB, NV12 between every pair, AMD EPYC 7742 host (7.5 µs per launch, 80 ns per loop step; 64 vCPU, 54 threads), **1 TB of RAM** (cgroup limit), BF16 251–260 TFLOP/s, 25 GB/s pinned H2D per GPU. A different host from E6's (Xeon 8470, 471 GB); the reproducibility check below shows it does not change the on-GPU results. Setup 108 s, acceptance (`multigpu,nvlink,offload`, ≥ 250 GB) passed. **All 31 runs completed** (none failed, no `host_oom`), ~30 min of run time; pod up ~45 min (balance $13.60 → $8.37 after termination).

**Largest model per configuration** (`results/max_model.md`, `plots/max_model.png`, `plots/max_vs_p.png`); every GPU capped at 24.6 GB:

| configuration | p | largest model | peak GB/GPU (pred) | first OOM | where it ran out (pred) | tokens/s | MFU |
|---|---|---|---|---|---|---|---|
| DDP | 4 | 1B | 20.26 (20.24) | 1.4B | optimizer, step 0 (same) | 43,927 | 0.22 |
| ZeRO-1 | 4 | 1.4B | 18.27 (18.21) | 2.8B | **forward, step 0** (same) | 33,161 | 0.24 |
| FSDP grad-op | 4 | 2.8B | 15.50 (15.65) | 6.9B | optimizer, step 0 (same) | 23,064 | 0.33 |
| FSDP full, AMP | 1 / 2 / 4 | **1B / 1.4B / 2.8B** | 20.26 / 14.17 / 13.90 (pred 0.02 lower each) | 1.4B / 2.8B / 6.9B | optimizer, step 0 (same) | 11,490 / 17,453 / 21,632 | 0.23 / 0.25 / 0.31 |
| FSDP full, pure BF16 | 1 / 2 / 4 | **1.4B / 2.8B / 6.9B** | 14.17 / 13.90 / 17.16 (pred 0.02 lower each) | 2.8B / 6.9B / 12B | optimizer, step 0 (same) | 10,544 / 11,939 / 11,700 | 0.31 / 0.34 / **0.40** |
| FSDP + CPU offload, AMP | 1 / 4 | **12B** (top of the family) | 5.11 / 5.74 (3.25) | — | — | 28.6 / 628 | 0.007 / 0.037 |

- **Every one of the 22 outcomes landed on the predicted side** (13 fit, 9 OOM), and **every OOM happened at the predicted moment**: eight at step 0's optimizer step, ZeRO-1 at 2.8B in step 0's forward pass. At each OOM PyTorch had 24.44–24.57 GB allocated and was asking for 15–67 MB more (the cap is 24.6).
- **On-GPU peaks: 8 of 9 within 0.07 GB** of the model (seven exactly +0.019 GB above, all at the optimizer step); FSDP grad-op −0.16 GB (E5: −0.16 too). Phase peaks of the configurations with 6.9B blocks run above the model in forward / backward by 0.44 / 0.65 GB (pure BF16, p = 4), below the optimizer-step peak, so the overall peak is unaffected (§7.4).
- **Pythia-12B trains on one GPU capped at 24.6 GB** (offload, p = 1): 5.1 GB on the GPU, 228 GB of host RAM, 72 s per step.

**CPU offload** (`results/offload.md`, `plots/offload.png`):

| model | configuration | p | GPU peak GB (pred) | host RAM GB: container Δ / Σ RSS (pred state) | step s | tokens/s |
|---|---|---|---|---|---|---|
| 6.9B | FSDP full + pure BF16 | 4 | 17.16 (17.14) | 3 / 7 (0) | **0.70** | **11,700** |
| 6.9B | offload | 1 | 3.74 (2.81) | 117 / 118 (110) | 36.5 | 56 |
| 6.9B | offload | 4 | 4.08 (2.81) | 119 / 123 (110) | 8.2 | 995 |
| 12B | offload | 1 | 5.11 (3.25) | 228 / 228 (190) | 71.7 | 29 |
| 12B | offload | 4 | 5.74 (3.25) | 229 / 234 (190) | 13.0 | 628 |

**Profiles at 6.9B, p = 4** (`results/profile*.md`): pure-BF16 FSDP 701 ms per step, GPU idle 1.5%, GEMMs 46% of kernel time, 95% of NCCL time overlapped, exposed communication 1.9%. Offload 8,890 ms per step: forward 0.84 s, backward 4.9 s, ~2.5 s with no GPU kernel (the CPU AdamW step), 0.67 s of the step-end loss all-reduce waiting for the slowest rank; GPU compute 0.65 s; H2D copies 2.0 s + D2H 1.2 s per step (~6–7 GB/s per GPU); GPU idle 49%, exposed communication 28% (4% overlapped).

**Correctness** (`results/correctness.md`, 10 steps, global batch 4):

| set | run | max \|Δloss\| | noise floor (repeat) |
|---|---|---|---|
| pure BF16, 160M, vs one GPU | FSDP full / FSDP + offload | 9.3e-5 / 1.2e-4 | 1.9e-4 |
| AMP, 2.8B, p = 4, vs FSDP full | FSDP + offload | 8.5e-4 | 1.3e-3 |

**Reproducibility across pods:** DDP 1B at p = 4 runs at 43,927 tok/s here and 44,220 on E6's pod (−0.7%), with identical peaks (20.255 GB).

## 7. Analysis
1. **The memory model called every boundary, and where each run breaks.** The model was not refitted for E7, and the configurations were new to it: pure BF16 under FSDP, models up to 12B, p = 1 FSDP, and offload above 1.4B. Even so, all 22 outcomes came out on the predicted side, and on-GPU peaks were within 0.07 GB (grad-op −0.16). The preparation added one piece of reasoning: AdamW creates its state lazily, so step 0's forward and backward run without it. That predicted the moment of all nine OOMs. Eight configurations hold their activations, root and gradients fine and fail only when the first `optimizer.step()` allocates Adam's moments plus the foreach `sqrt(v)` temporary. **Model state, not activations, is the wall at micro-batch 1 with full checkpointing.** The one exception is ZeRO-1 at 2.8B. It replicates weights and gradient buckets (8 B/param = 22.2 GB at 2.8B) and autocast's BF16 copies (5.3 GB), so it runs out in the first forward pass, before any optimizer state exists.
2. **The largest model grows linearly with p, as 16/p and 8/p predict.** For FSDP full it doubles from p = 1 to 2 to 4: AMP 1B → 1.4B → 2.8B, and pure BF16 1.4B → 2.8B → 6.9B (`plots/max_vs_p.png`). Each sits below its bound of 24.6·p/16 (or /8) billion parameters. The margin is set by the gap to the next Pythia size (2–2.5×), not by waste: the first OOM is always above the bound, and the largest fit below it. At p = 4 the modes rank the way their replicated bytes predict. DDP replicates 16 B/param (1B). ZeRO-1 shards only the optimizer, keeping 4 + 4 + 8/p B/param plus the autocast copies (1.4B). Grad-op keeps the whole BF16 model gathered from forward to backward (2.8B; it would reach 6.9B only with 36 GB). FSDP full shards everything (2.8B under AMP). Pure BF16 halves FSDP's bytes again, so **6.9B trains on four 24 GB GPUs without offload**.
3. **Pure BF16 + FSDP at 6.9B has the project's best MFU: 0.40 (11,700 tok/s).** I predicted ~8,000 tok/s and MFU ~0.25 from E6's 1.4B step time scaled by parameters. It is better for three reasons. 6.9B's GEMMs (h = 4096) are larger and run closer to the roof than 1B's (h = 2048). Pure BF16 drops autocast's casts. And the NCCL time per step (250 ms) is 95% hidden behind compute, leaving 1.9% exposed. That is better than E6's 12–17% for FSDP on 1B, because compute per gathered byte grows with h. The same job under AMP at 2.8B reaches MFU 0.31, and MFU rises with model size along the whole FSDP ladder (0.23 → 0.40).
4. **Offload: the GPU barely notices the model, and the model under-predicts by one block.** At p = 1 the GPU peak goes 3.7 → 5.1 GB from 6.9B to 12B, while host RAM goes 117 → 228 GB. **The gap to the model (+0.9 to +2.5 GB) is all in the backward phase and grows with block size.** It is one FSDP block's working set during backward: the gathered BF16 parameters, the BF16 and unsharded FP32 gradients for the reduce-scatter, and the prefetch of the next block. The multi-GPU memory model (refined after E5) dropped this term because at 1B / 1.4B (blocks of 50 M parameters) it never coincided with the peak. Offload removes everything else from the GPU, and 6.9B / 12B blocks hold 201 / 315 M parameters, so here it sets the peak. Subtracting the stored activations, the gathered root and one rematerialised layer from the measured backward peaks leaves **10 B per block parameter at p = 1 and 12 B at p = 4** (fitted on four points, not snapshot-verified). The same term shows in pure BF16 at 6.9B, p = 4 (backward +0.65 GB), where the optimizer step still sets the peak. Host RAM is 8–9 GB above the predicted 16 B/param at 6.9B and **39 GB (+20%) above it at 12B, at p = 1 and p = 4 alike**. So the extra scales with parameters, not processes. Its source (pinned-buffer rounding, CPU AdamW temporaries) is not identified.
5. **Offload costs 12× in throughput at 6.9B, and the CPU and the host link set the speed.** Offload at p = 4 runs at 995 tok/s against 11,700 for pure-BF16 FSDP on the same GPUs. I predicted 4–5×, from E6's offload at 1B / 1.4B (0.58 s per billion parameters at p = 4); measured is 1.2 s per billion. The profile shows where the time goes: GPU compute takes 0.65 s of an 8.9 s step. The rest is host↔device copies (3.2 s at ~6–7 GB/s per GPU, a quarter of the 25 GB/s measured one GPU at a time, with all four GPUs copying at once through one host), the CPU AdamW step (~2.5 s; 1.7 B parameters per rank on 13 threads), and NCCL kernels waiting on the slowest rank. Almost none of it overlaps (4% of communication). The estimate extrapolated E6's 1B / 1.4B offload runs, measured on a different host (Xeon 8470, 81 threads; here an EPYC 7742 with 54). E7 ran no small offload model on this host, so how much of the miss is the host and how much is model size (larger copies and AdamW per rank) is not separated; offload speed is host-dependent either way. **p = 1 → 4 speeds offload up 4.4× (6.9B) and 5.5× (12B), superlinear.** Four processes each run a quarter of the AdamW step on a quarter of the threads, and the single process apparently cannot use 54 threads as well. Four PCIe links also replace one.
6. **Correctness.** Pure BF16 under FSDP and under offload matches one GPU inside the noise floor (9e-5 / 1.2e-4 vs 1.9e-4). That is tighter than E5 / E6's AMP FSDP runs (3–6× the floor), because there FSDP's BF16 gathers changed the numerics, while pure BF16 is already BF16 everywhere on one GPU. Offload at 2.8B matches FSDP full inside the floor (8.5e-4 vs 1.3e-3): moving AdamW to the CPU changes where the math runs, not what it computes.

## 8. Conclusion and limitations
Combining every technique moves the largest trainable Pythia model on 24 GB GPUs from **1B (one GPU, FP32, E0)** to **2.8B (one GPU, pure BF16 + 8-bit or fused AdamW, E4)**, to **6.9B on four GPUs without offload (FSDP full + pure BF16, MFU 0.40)**, and to **12B with CPU offload, on one GPU or four**. The memory model predicted every boundary and the moment each configuration breaks: in all but one case, the first optimizer step, where Adam's state appears. Sharding grows the largest model linearly with p, and offload removes the GPU limit at a cost in throughput set by the host: 12× slower than pure-BF16 FSDP at 6.9B on four GPUs, and 56 tokens/s at 6.9B on one. The miss was the size of that cost (4–5× predicted), plus one block's backward working set (10–12 B per block parameter) that the model does not count and offload exposes. **It was deliberately not added to the model** (decided 24 Nov): no conclusion depends on it (offload uses 4–6 GB of the 24.6 GB budget and every fit / OOM call was right), the constant would rest on four points without a memory snapshot, and the measurements stand on their own; it is stated here as the model's known gap. Limitations: micro-batch 1 and no accumulation (FSDP + accumulation keeps unsharded FP32 gradients, `common/memory_model.py`, which would lower every FSDP rung). FSDP uses foreach AdamW, whose temporary sets several boundaries. 12B is the top of the Pythia family, so offload's own limit (host RAM: at the 19 B/param measured at 12B, ~50B parameters on this pod's 1 TB and ~24B on E6's 471 GB) is extrapolated, not measured. Pure BF16 drifts over long runs (E4: 26× the noise floor at 500 steps; here 10 steps). Throughput comes from a different host than E6's, and offload speed depends on it. Raw files (torch.profiler traces of pure-BF16 FSDP and CPU offload at Pythia-6.9B) are not in the repository (`profiles/raw/` is gitignored); they are archived on Google Drive: [E7 raw traces](https://drive.google.com/drive/folders/1upQDlSB-YffoQiW-eDLp-m0HxW-Cy2aR). To regenerate the profile figures from them, copy that folder to `profiles/raw/` and run `analyze.py`.
