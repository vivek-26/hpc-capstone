# E5 — Sharding (ZeRO / FSDP) and the scaling study

> Status: **run 24 Nov 2026** on one 4× RTX 4090 pod (`hu58t50afe96u7`): 93 runs + 8 profiles + 2 Nsight Systems
> reports, none failed (4 expected OOMs); the long-run validation was skipped for cost (§8). §2 is the
> prediction as written before the session (23 Nov); §6–8 are the results. The memory model was refined
> afterwards (§7.2); `results/` shows the refined model, §6 gives the as-run prediction in
> parentheses where it differs.

> Figures: the images in this README are in [`plots/`](plots/). The submitted ZIP leaves that folder out to stay under the 10 MB upload limit, so if they don't display, they are on Google Drive: [E5 plots](https://drive.google.com/drive/folders/1NyQ9o0qzKNXK7by1g-iQM0fJQt9D-Kr3).

## 1. Question
How does per-GPU memory fall with sharding, what does the extra communication cost, and how does training scale with GPU count?

## 2. Hypothesis / prediction (written before running, 23 Nov 2026)
All memory numbers come from the current `common/memory_model.py` (including the FSDP
accumulation term added for E5, 23 Nov); every result JSON stores the as-run prediction and
`analyze.py` recomputes it with the current model. Configuration everywhere: Pythia, seq 2048,
micro-batch 1, **BF16 AMP + full checkpointing**, foreach AdamW (FSDP has no fused AdamW here),
**`expandable_segments` on every run** (as E4, so OOM boundaries reflect memory, not fragmentation).

### 2.1 Per-GPU peak memory without accumulation (`memory.yaml`, GB)
| model | p | DDP | DDP + fused | ZeRO-1 | FSDP grad-op (~ZeRO-2) | FSDP full (ZeRO-3) | ZeRO-3 + offload (GPU / host per rank) |
|---|---|---|---|---|---|---|---|
| 1B | 2 | 20.24 | 19.38 | 15.33 | 10.12 | 10.12 | 2.39 / 8.09 |
| 1B | 4 | 20.24 | 19.38 | 13.31 | 6.84 | 5.43 | 2.39 / 4.05 |
| 1.4B | 2 | **28.29 OOM** | **26.70 OOM** | 21.04 | 14.15 | 14.15 | 2.46 / 11.32 |
| 1.4B | 4 | **28.29 OOM** | **26.70 OOM** | 18.21 | 8.92 | 7.07 | 2.46 / 5.66 |

- **DDP cannot train 1.4B on 24 GB GPUs, with or without fused AdamW; every sharded mode can.** This
  is E5's memory headline: the same model E4 could only fit with fused or 8-bit AdamW fits under
  ZeRO-1 with foreach AdamW and FP32 master weights.
- **Model state per GPU follows the ZeRO formulas** (`model_state.png`): 16 B/param for DDP,
  8 + 8/p for ZeRO-1 (12.14 / 10.12 GB on 1B at p = 2 / 4: only Adam's 8 B is sharded, the FP32
  weights and gradients stay replicated), 16/p for FSDP (8.09 / 4.05), 0 on the
  GPU with offload (16/p on the host).
- **Which moment sets the peak** (`results/phases.md`) changes with the mode. DDP: the optimizer
  step (persistent 16.19 + foreach temporary 4.05 = 20.24); with fused AdamW the forward peak
  (19.38), because DDP's gradient buckets (`gradient_as_bucket_view`) keep 4 B/param alive through
  forward and backward. So fused AdamW saves only 0.86 GB under DDP (4 GB on one GPU in E4).
  ZeRO-1: the forward peak (full gradients + sharded optimizer). FSDP at p = 2: the optimizer step
  (the sharded foreach temporary); on 1B at p = 4 the start of backward, where FSDP's own working
  set shows (the unsharded root — embeddings, 0.41 GB in BF16 — plus one gathered block, its
  prefetch and its gradients, ~0.4 GB). Offload: activations + logits + that working set only.
- **Part of "saved by sharding" vs DDP is the foreach temporary** (4 B/param on DDP, 4/p under
  ZeRO-1 / FSDP); the `ddp_fused` row separates it. Against `ddp_fused`, FSDP full saves 9.3 GB (p = 2)
  and 14.0 GB (p = 4) on 1B.
- FSDP's MixedPrecisionPolicy gathers BF16 parameters, so autocast makes no weight copies (1.82 GB
  on 1B in single-GPU AMP); the model counts none for FSDP. Expected error band: ±0.3 GB as in E2–E4;
  FSDP's real working set (NCCL buffers are outside PyTorch's allocator and not counted; compare
  `device_used_gb`) is the least-tested term.

### 2.2 Gradient accumulation under FSDP (strong / weak scaling memory, GB, 1B)
| run | p = 1 | p = 2 | p = 4 |
|---|---|---|---|
| strong DDP (k = 8 / 4 / 2) | 20.24 | 20.24 | 20.24 |
| strong FSDP full | 20.24 | **12.51** | **9.47** |
| strong FSDP full, reduce every micro-batch | 20.24 | 10.49 | 6.44 |
| strong FSDP grad-op | 20.24 | 13.92 | 10.88 |
| weak DDP / FSDP full (k = 4) | 20.24 | 20.24 / 12.51 | 20.24 / 9.47 |

**Prediction: FSDP does not shard the accumulated gradient.** FSDP2 skips the reduce-scatter on
non-final micro-batches (`set_requires_gradient_sync(False)`, the FSDP equivalent of `no_sync`) and
keeps every parameter's *unsharded* gradient, upcast to the reduce dtype (FP32): 4.05 GB on 1B at
any p, so the second micro-batch starts 4.05 GB higher (`results/scaling_memory.md`), not 4.05/p.
`strong_fsdp_full_reduce` (`fsdp_reduce_every_micro: true`) reduce-scatters every micro-batch
instead: gradients stay sharded (2.02 / 1.01 GB), at k× the reduce-scatter traffic (§2.3). This is
the same memory-for-communication trade as `no_sync` in DDP, which E3 showed costs nothing in
memory on one GPU.

### 2.3 Communication: bytes per step and the α-β model (`common/comm_model.py`)
Per optimizer step each rank puts on the bus (GB, Pythia-1B; buffer × the collective's (p−1)/p or
2(p−1)/p factor):

| mode | what is sent | k = 1, p = 2 / 4 | strong (k = 8/p), p = 2 / 4 | weak (k = 4), p = 2 / 4 |
|---|---|---|---|---|
| DDP | all-reduce of FP32 grads (4 B/param) once per step | 4.05 / 6.07 | 4.05 / 6.07 | 4.05 / 6.07 |
| ZeRO-1 | DDP's all-reduce + FP32 parameter broadcast after the step | 6.07 / 9.11 | — | — |
| FSDP grad-op | BF16 all-gather (fwd) per micro-batch + FP32 reduce-scatter | 3.04 / 4.55 | 6.1 / 6.1 | — |
| FSDP full | BF16 all-gather fwd + bwd per micro-batch + FP32 reduce-scatter | 3.84 / 5.76 | 9.3 / 8.5 | 9.3 / 13.9 |
| FSDP full, reduce every micro | + a reduce-scatter per micro-batch | — | 15.4 / 11.5 | — |

- **Without accumulation FSDP moves about the same bytes as DDP here (0.95×), not the textbook
  1.5×:** the lecture's figure assumes one dtype throughout; our gathers are BF16 and the reduce
  FP32, and the root's embeddings (20% of 1B's parameters) are not re-gathered in backward.
  **With accumulation FSDP moves 2.3× DDP's bytes (k = 4)**, because it re-gathers the parameters
  for every micro-batch while DDP communicates once per optimizer step. So accumulation, which
  raises DDP's compute-to-communication ratio k-fold (Week 5g p.86), does **not** do that for FSDP.
- Time = Σ (α + β·n) per collective, fitted on this pod's `comm_bench` (`results/comm_fit.md`).
  On RTX 4090s GPU-to-GPU traffic goes through host memory (P2P is normally unavailable; the NCCL
  transport is logged in `hardware/<pod>/comm_p<p>.log`). The bandwidth is not known before the
  session; as a placeholder, at 12 GB/s bus bandwidth DDP's all-reduce takes ~0.34 s (p = 2) —
  2.4× the forward+backward of one micro-batch (0.14 s, E3).

### 2.4 Scaling (`scaling_strong.yaml`, `scaling_weak.yaml`, Pythia-1B)
Step-time model: T(p) = compute + exposed communication, with compute = k·t_fb + (k−1)·t_add +
t_opt/s (E3: t_fb = 0.14 s per micro-batch, t_add = 13 ms, foreach t_opt = 81 ms, sharded s = p for
ZeRO / FSDP, 1 for DDP), and exposed communication between 0 (perfect overlap) and all of it.
With the 12 GB/s placeholder (replaced by the measured fit in `results/comm_model.md`):

| | p = 2: T (s) | efficiency | p = 4: T (s) | efficiency |
|---|---|---|---|---|
| strong DDP (T(1) = 1.29 s) | 0.68–1.02 | 0.64–0.95 | 0.51–0.88 | 0.37–0.64 |
| strong FSDP full | 0.77–1.41 | 0.46–0.83 | 0.71–1.02 | 0.32–0.46 |
| strong FSDP full, reduce every micro | 1.28–1.92 | 0.34–0.50 | 0.96–1.27 | 0.25–0.34 |
| strong FSDP grad-op | 0.64–1.15 | 0.56–1.0 | 0.51–0.82 | 0.39–0.64 |
| weak DDP (T(1) = 0.68 s) | 0.68–1.02 | 0.67–1.0 | 0.68–1.19 | 0.57–1.0 |
| weak FSDP full | 0.77–1.41 | 0.48–0.88 | 1.16–1.78 | 0.38–0.59 |

- **Main prediction: on host-routed PCIe, Pythia-1B is communication-bound once k is small.** At
  p = 4 in strong scaling (k = 2) every mode's communication is larger than its compute, so even
  perfect overlap cannot reach 50% efficiency for FSDP. DDP scales best: its traffic is fixed per
  optimizer step and overlaps with the last micro-batch's backward. FSDP's traffic grows with k, so
  weak scaling (k fixed at 4) degrades with p for FSDP but not for DDP.
- **Exposed communication will be far above the 5–10% target** (Week 5g p.93–94) for every mode at
  p = 4. What can never be overlapped: DDP's last bucket after the final backward, the optimizer
  step waiting for it, FSDP's first all-gather of each step and the last reduce-scatter.
- Karp–Flatt serial fraction e = (1/S − 1/p)/(1 − 1/p) (`results/scaling.md`): roughly constant e
  would mean a fixed serial part; e growing with p means the overhead grows with p (communication).
- Full checkpointing (as in the memory runs) adds ~14% of compute (E2), which makes communication
  look relatively cheaper; without it, efficiencies would be lower. A larger global batch would
  raise DDP's efficiency (fixed traffic, more compute) but not FSDP's (traffic ∝ k).
- ZeRO-3 + offload is CPU- and PCIe-bound: the FP32 AdamW step runs on the CPU (1B: 0.5 B params
  per rank at p = 2) and sharded parameters / gradients cross PCIe every micro-batch; expect
  seconds per step, ≥ 5× slower than FSDP full. Not modelled beyond that.

### 2.5 Correctness (`correctness.yaml`, Pythia-160M, 10 steps)
- FP32: DDP, ZeRO-1 and every FSDP mode match one GPU within the noise floor of two identical
  single-GPU runs (E2: ~1e-6; `corr_single_repeat`). Reduction order differs, so not bit-exact.
- BF16 AMP + full checkpointing: DDP and ZeRO-1 run exactly the single-GPU numerics (within its
  floor, `corr_bf16_single_repeat`). **FSDP will differ by more**: `MixedPrecisionPolicy` casts every
  parameter (embedding and LayerNorms included) to BF16, so the residual stream runs in BF16, where
  single-GPU autocast keeps it in FP32. Expected: loss differences of order 1e-3 (BF16 rounding),
  stable over 10 steps; to be measured, and a finding either way (FSDP mixed precision ≠ autocast).
- `corr_bf16_fsdp_full_reduce_p2` (reduce every micro-batch) matches `corr_bf16_fsdp_full_p2` within
  the floor (same math, different reduction schedule).

## 3. Setup
**4× RTX 4090** (p = 1, 2, 4 on one pod via `torchrun --nproc_per_node`), or 2× if 4× is out of
stock; Secure Cloud. Accepted with `setup.sh --require multigpu,offload --min-ram-gb 45`: PCIe
Gen 4 ×16 and ≥ 20 GB/s pinned H2D on every GPU, ≥ 2 GPUs, and RAM for the offload runs (1.4B
offload pins ~23 GB of host RAM in total, plus ~3–5 GB per process). First multi-GPU session:
also `smoke/run.sh` once. Pythia-1B / 1.4B (memory), 1B (scaling, profiles), 160M (correctness).
Hardware details: `hardware/<pod-type>/<pod-id>/` (calibration, `topo_session.txt`, `comm_p<p>.json`
and the NCCL transport log `comm_p<p>.log`), linked from each result's `env.pod_id`.
Software: `runpod/pytorch:2.1.0-cu1281-torch291-ubuntu2404` (PyTorch 2.9.1, CUDA 12.8, NCCL 2.27.5),
versions in each result's `env`.

## 4. Method
- `common/comm_bench.py` (all-reduce / all-gather / reduce-scatter, 8 KB–1 GB) at p = 2 (and 4),
  with `NCCL_DEBUG=INFO` to record the transport; α-β fits in `results/comm_fit.md`.
- `correctness.yaml` first (it doubles as the multi-GPU debug run): FP32 and BF16-AMP sets, each
  with a single-GPU reference and a noise-floor repeat.
- `memory.yaml`: 6 modes × {1B, 1.4B} at each p > 1, 5 warm-up + 20 measured steps, phase memory.
- `scaling_strong.yaml` (global batch 8, k = 8/p; DDP, FSDP full, FSDP full reduce-every-micro,
  FSDP grad-op) and `scaling_weak.yaml` (k = 4 per GPU; DDP, FSDP full), at p = 1, 2(, 4), **3
  repeats each** (where modes differ by a few percent); tables report the median of the repeats and their spread.
- Evidence, never timing: `profile.yaml` (torch.profiler, 3 active steps; one-micro-batch runs per
  mode + the strong-scaling configuration of DDP / FSDP / FSDP-reduce) → exposed communication;
  `nsys.yaml` (DDP vs FSDP timelines, `results/nsys.md`); `validation.yaml` (~5-minute FSDP run vs
  the 3 short repeats, `results/validation.md`).
- Every run: `expandable_segments` (verified from the live segments), fresh process, median and IQR
  of the measured steps, model-state bytes counted from the tensors (per rank in `per_rank`), GPU
  clocks / temperature / throttle reasons per rank (`common/telemetry.py`), $ per million tokens.
- A failed run does not stop the session; `run.sh` lists failures at the end (multi-GPU paths and
  CPU offload run on a GPU for the first time here).

## 5. How to reproduce
```bash
bash setup.sh --require multigpu,offload --min-ram-gb 45     # on the pod
NPROCS="1 2 4" bash E5_sharding_scaling/run.sh   # 4-GPU pod: 104 runs; ~2 h 50 min on host-routed 4090s
                                                 # (24 Nov: ~3 h of pod time incl. setup, ~$10.70)
NPROCS="1 2" bash E5_sharding_scaling/run.sh     # 2-GPU pod: 74 runs, ~1.5 h (~$2.7)
NPROCS="1 2 4" bash E5_sharding_scaling/run.sh --dry-run    # on the Mac: every run, nothing executed
```
Analysis (on the Mac, after `bash scripts/pull_from_pod.sh <ip> <port> --raw`):
```bash
uv run python E5_sharding_scaling/analyze.py
```
Outputs: `plots/memory_by_mode.png`, `model_state.png`, `strong_scaling.png`, `weak_scaling.png`,
`time_breakdown.png`; tables `results/memory.md`, `phases.md`, `scaling.md` (incl. Karp–Flatt),
`scaling_memory.md`, `comm_fit.md`, `comm_model.md`, `exposed_comm.md`, `correctness.md`, plus the
profiling, nsys and validation tables.

## 6. Results
**Pod** `hu58t50afe96u7` (Secure Cloud, EUR-IS-2): 4× RTX 4090, AMD EPYC 7452 (2 sockets, 62-thread
CPU quota, 1 TB RAM). Acceptance passed: 8.0 µs per launch, BF16 160.8–166.3 TFLOP/s, 942 GB/s,
PCIe Gen 4 ×16 with 21.1–23.9 GB/s pinned H2D on every GPU. The smoke test passed every check
(FlashAttention, GPU not CPU-starved). **Topology** (`hardware/4xRTX4090/hu58t50afe96u7/topo_session.txt`):
GPUs 0–1 hang off NUMA node 0 and GPUs 2–3 off node 1 (`SYS` between the pairs). **NCCL disables
P2P** between every pair ("P2P is disabled between connected GPUs", `comm_p2.log`) and uses the
`SHM/direct` transport (host shared memory), 4 channels at p = 2 and 2 at p = 4. Session 03:08–06:10
UTC, ~3 h of pod time (~$10.70); every run used `expandable_segments` (verified).
All clocks at 2,490–2,730 MHz (median 2,730), ≤ 65 °C; repeats of a configuration differ by ≤ 1.1%.

### 6.1 Collective bandwidth on this pod (`results/comm_fit.md`)
| p | collective | α (µs) | algorithm bw (GB/s) | **bus bw (GB/s)** |
|---|---|---|---|---|
| 2 | all-reduce | 57 | 3.75 | **3.75** |
| 2 | all-gather / reduce-scatter | 43 / 44 | 6.69 / 6.65 | **3.34 / 3.33** |
| 4 | all-reduce | 47 | 0.98 | **1.47** |
| 4 | all-gather / reduce-scatter | 47 / 51 | 1.69 / 1.74 | **1.27 / 1.30** |

**3.3–3.75 GB/s at p = 2 and 1.3–1.5 GB/s at p = 4**: 3–9× below the 12 GB/s placeholder of §2.3
and 15× below the 22 GB/s each GPU reaches to pinned host memory. Bandwidth is flat from 2 MB
to 512 MB, so this is the path, not message size.

### 6.2 Correctness (`results/correctness.md`; Pythia-160M, 10 steps, p = 4)
| set | run | max \|Δloss\| vs 1 GPU | max rel Δ grad-norm |
|---|---|---|---|
| FP32 | noise floor (`corr_single_repeat`) | 9.5e-7 | 4.7e-6 |
| FP32 | DDP, ZeRO-1, FSDP grad-op, FSDP full, FSDP offload | **9.5e-7 (all)** | 1.4e-6 – 5.1e-6 (offload 1.3e-3) |
| BF16 AMP + ckpt | noise floor (`corr_bf16_single_repeat`) | 4.1e-4 | 3.9e-3 |
| BF16 AMP + ckpt | DDP | 2.3e-4 | 2.1e-3 |
| BF16 AMP + ckpt | ZeRO-1 | 8.4e-4 | 7.6e-3 |
| BF16 AMP + ckpt | FSDP full / full + reduce every micro / grad-op / offload | 1.4e-3 / 1.3e-3 / 2.1e-3 / 1.5e-3 | 6e-3 – 1.6e-2 |

Every mode trains the same model as one GPU: in FP32 the loss matches to the last printed digit
(9.5e-7 is one FP32 ulp at loss ≈ 8), and all ten final losses agree (8.147200 vs 8.147199).

### 6.3 Per-GPU memory without accumulation (`results/memory.md`, `phases.md`, `plots/memory_by_mode.png`)
Peak allocated GB, as-run prediction in parentheses where it differs by > 0.05 GB:

| model | p | DDP | DDP + fused | ZeRO-1 | FSDP grad-op | FSDP full | ZeRO-3 + offload |
|---|---|---|---|---|---|---|---|
| 1B | 2 | 20.25 | 19.37 | 15.32 | 10.14 | 10.14 | 1.93 (2.39) |
| 1B | 4 | 20.25 | 19.37 | 13.30 | 6.47 (6.84) | **5.12** (5.43) | 1.93 (2.39) |
| 1.4B | 2 | **OOM** | **OOM** | 21.09 | 14.17 | 14.17 | 2.00 (2.46) |
| 1.4B | 4 | **OOM** | **OOM** | 18.27 | 8.56 (8.92) | **7.09** | 2.00 (2.46) |

- **DDP cannot train 1.4B on 24 GB, with or without fused AdamW; every sharded mode can**, as
  predicted. FSDP full cuts Pythia-1B from 20.25 to 5.12 GB per GPU at p = 4 (4.0×); offload to ~2 GB
  at any p.
- **Model state per GPU is exactly the ZeRO formulas** (`plots/model_state.png`, counted from the
  tensors): 16.19 GB (DDP), 12.14 / 10.13 (ZeRO-1, 8 + 8/p B/param), 8.09 / 4.05 (FSDP, 16/p), 0 on
  the GPU with offload (the optimizer state, 8/p B/param, on the host).
- **The as-run model was exact for DDP, ZeRO-1 and FSDP at p = 2 (≤ 0.06 GB)** and 0.3–0.46 GB high
  where FSDP's own working set sets the peak (offload; p = 4); refined in §7.2. With the refined model
  every one of the 20 no-accumulation peaks is within 0.16 GB (rms 0.06), forward peaks within
  0.07 GB and backward peaks within 0.16 GB.
- NCCL and the CUDA context take another 0.64–0.66 GB of device memory outside PyTorch's allocator
  (`device_used_gb` − `peak_reserved_gb`, every mode and p); under FSDP the allocator also reserves
  0.65–1.7 GB more than it allocates (gather buffers of changing size).

### 6.4 Memory with gradient accumulation (`results/scaling_memory.md`; Pythia-1B)
| run | p = 1 | p = 2 | p = 4 | 2nd micro-batch starts at (p = 2) |
|---|---|---|---|---|
| strong / weak DDP | **23.41 (20.24)** | **23.41 (20.24)** | **23.41 (20.24)** | **20.3 (16.2)** |
| strong / weak FSDP full | 20.25 | 12.03 (12.51) | 9.01 (9.47) | 10.1 (10.1) |
| strong FSDP full, reduce every micro | 20.25 | 10.11 (10.49) | 5.98 (6.44) | 8.11 (8.09) |
| strong FSDP grad-op | 20.25 | 13.62 (13.92) | 10.47 (10.88) | 10.1 (10.1) |

- **FSDP keeps the accumulated gradient unsharded, as predicted (new term, added 23 Nov):** the second
  micro-batch starts 4.05 GB above the sharded state at every p, not 4.05/p. Reducing every
  micro-batch keeps it sharded (8.11 GB at p = 2, 4.07 at p = 4) and saves 1.9 / 3.0 GB of peak.
- **DDP with accumulation was 3.2 GB higher than predicted, at every p** (one GPU included): the
  second micro-batch starts at 20.3 GB, exactly one extra 4.05 GB gradient copy (§7.2). Refined
  model: all 54 accumulation peaks within 0.16 GB (rms 0.06).

### 6.5 Scaling (`results/scaling.md`, `plots/strong_scaling.png`, `plots/weak_scaling.png`; Pythia-1B)
Median of 3 repeats (spread ≤ 1.1%); efficiency strong = T(1)/(p·T(p)), weak = T(1)/T(p):

| scaling | mode | T(1) s | p = 2: T s / efficiency | p = 4: T s / efficiency | Karp–Flatt e (p = 2 → 4) |
|---|---|---|---|---|---|
| strong (global batch 8) | DDP | 1.30 | 1.80 / **0.36** | 5.48 / **0.059** | 1.78 → 5.3 |
| strong | FSDP full | 1.30 | 3.78 / 0.17 | 8.12 / 0.040 | 4.8 → 8.0 |
| strong | FSDP full, reduce every micro | 1.43 | 5.66 / 0.13 | 10.94 / 0.033 | 6.9 → 9.9 |
| strong | FSDP grad-op | 1.23 | 2.51 / 0.24 | 5.67 / 0.054 | 3.1 → 5.8 |
| weak (k = 4 per GPU) | DDP | 0.69 | 1.81 / 0.38 | 5.77 / 0.12 | — |
| weak | FSDP full | 0.70 | 3.80 / 0.18 | 13.3 / 0.052 | — |

**Every multi-GPU configuration is slower than one GPU** (strong speedup 0.13–0.72). Throughput
in tokens/s falls from 12.6k on one GPU to 9.1k (DDP, p = 2) and 3.0k (DDP, p = 4). Karp–Flatt
e > 1 means the "serial" (communication) part alone is longer than the whole single-GPU step, and it
grows with p. Cost: $0.020 per million tokens on one GPU, $0.054 (DDP, p = 2) and $0.33 (p = 4).

### 6.6 Where the time goes (`results/exposed_comm.md`, `results/comm_model.md`, `results/nsys.md`, `plots/time_breakdown.png`)
torch.profiler, p = 4, Pythia-1B (rank 0, 3 steps; per step):

| run | step ms | compute ms | NCCL ms | overlapped | **exposed** | α-β prediction ms | NCCL / prediction |
|---|---|---|---|---|---|---|---|
| DDP, k = 1 | 5,260 | 240 | 5,120 | 2.2% | **95%** | 4,130 | 1.24 |
| ZeRO-1, k = 1 | 8,750 | 182 | 8,680 | 1.3% | 98% | 6,540 | 1.33 |
| FSDP grad-op, k = 1 | 4,210 | 191 | 4,160 | 3.5% | 95% | 3,530 | 1.18 |
| FSDP full, k = 1 | 5,420 | 206 | 5,390 | 3.4% | 96% | 4,480 | 1.20 |
| FSDP offload, k = 1 | 7,810 | 206 | 6,900 | 2.7% | 86% (+ 0.9 s GPU idle) | 4,480 | 1.54 |
| DDP, k = 2 (strong) | 5,450 | 391 | 5,170 | 2.4% | 93% | 4,130 | 1.25 |
| FSDP full, k = 2 (strong) | 8,070 | 396 | 8,020 | 4.4% | 95% | 6,640 | 1.21 |
| FSDP full + reduce, k = 2 | 10,846 | 397 | 10,813 | 3.4% | 96% | 8,960 | 1.21 |

Strong-scaling overhead T(p) − T(1)/p against the α-β prediction (no overlap): **1.04–1.12 at
p = 2, 1.13–1.25 at p = 4** for all four modes (`results/comm_model.md`). Nsight Systems (p = 2,
`results/nsys.md`): NCCL kernels are 72% of DDP's GPU time and 63% of FSDP full's; every collective
runs NCCL's **`RING_LL`** (low-latency) protocol, including DDP's bucket all-reduces (23 ms each).

## 7. Analysis
### 7.1 The interconnect decides everything (prediction: communication-bound; measured: far more so)
1. **Why the bandwidth is so low.** Without P2P, NCCL's SHM transport stages every chunk through a
   host-memory buffer: GPU → host → GPU, on two PCIe links and, at p = 4, across the socket
   interconnect (GPUs 0–1 and 2–3 are on different NUMA nodes, and the ring 0→1→2→3→0 crosses it
   twice). Every byte crosses PCIe twice (the sender's GPU → host, the receiver's host → GPU) with
   a synchronised hand-off through host memory in between; the measured 3.75 GB/s at p = 2 is 6× below
   the 22 GB/s one GPU reaches alone, and p = 4 loses another 2.5× (1.47 GB/s) to the cross-socket hops. NCCL's choice of the LL protocol for every message
   size is a likely contributor (LL sends 4 B of flag with every 4 B of data, so it uses at most half
   the link; NCCL normally switches to the `Simple` protocol for large messages). Not tested here:
   `NCCL_PROTO=Simple` and `NCCL_SHM_USE_CUDA_MEMCPY=1` are the first things E6 should measure.
2. **The α-β model predicts the step time from the benchmark alone.** Overhead = 1.04–1.12× the
   predicted communication at p = 2 and 1.13–1.25× at p = 4, for DDP, FSDP full, FSDP grad-op and
   FSDP reduce-every-micro alike, with no fitted parameter beyond `comm_bench`'s α and β. So the
   §2.3 byte counts are right, *including the two non-textbook claims*: FSDP without accumulation
   moves ~DDP's bytes (BF16 gathers, FP32 reduce), and FSDP with accumulation moves 2.3× DDP's
   (k = 4 weak scaling: FSDP full 13.3 s vs DDP 5.77 s at p = 4, 2.3×). FSDP grad-op, with 0.75× DDP's
   bus bytes at k = 1, is **faster than DDP** (1.13 vs 1.36 s at p = 2; 4.15 vs 5.32 s at p = 4).
3. **In training NCCL runs ~20% slower than in the benchmark at p = 4** (trace NCCL time /
   prediction 1.18–1.25; 1.04–1.12 at p = 2). Candidates: compute kernels and the optimizer sharing
   host-memory and PCIe bandwidth with the SHM staging, and DDP's many bucket-sized calls versus the
   benchmark's single buffer. ZeRO-1 (1.33×) is worse: it broadcasts parameters one tensor at a time
   (196 calls per step for 1B) after the step. Offload (1.54×) also moves the sharded state over the
   same PCIe links.
4. **There is no overlap to speak of: 1–4% of communication is hidden behind compute**, far from
   the 5–10% exposed-communication target (Week 5g p.93–94) — 86–98% is exposed. With 0.2–0.4 s of
   compute per step against 4–11 s of communication, overlap could hide at most 2–8% even if it
   were perfect, so the ordering of buckets and prefetches is irrelevant on this interconnect. What
   matters is bytes on the bus: grad-op < DDP ≈ FSDP full < ZeRO-1 < FSDP with accumulation.
5. **Strong vs weak scaling.** Weak DDP keeps its bytes per step fixed while compute stays at k = 4
   micro-batches per GPU, so its efficiency (0.38 / 0.12) is the best of all, and weak FSDP is
   2–2.3× worse because its gathers repeat every micro-batch. Karp–Flatt e grows with p in every
   mode (DDP 1.78 → 5.3), the signature of an overhead that grows with p, not of a fixed serial part.
6. **Prediction vs outcome (§2.4).** The predicted efficiency ranges (DDP 0.37–0.64 at p = 4) assumed
   12 GB/s; with the measured bandwidth the same model gives DDP 0.07 and FSDP full 0.05 at p = 4
   (no overlap), against 0.059 and 0.040 measured; the rest is NCCL's ~20% slowdown in training
   (point 3). The model was right; the placeholder bandwidth was 8× too optimistic for p = 4. The qualitative ranking was right too (DDP > FSDP grad-op >
   FSDP full > reduce-every-micro in strong scaling; weak FSDP degrades faster than weak DDP).

### 7.2 Memory: two refinements (fitted on this session)
7. **DDP + accumulation holds two copies of the gradients** (+4.05 GB on 1B; peak 23.41 vs 20.24
   predicted, at p = 1, 2 and 4). The harness zeroes gradients with `set_to_none=True`; under
   `no_sync` DDP's autograd hooks do not run, so the first micro-batch allocates fresh `.grad`
   tensors next to DDP's 4 B/param buckets, which stay allocated. Only the synchronising backward
   copies each gradient into its bucket and re-points `.grad` at the view. The second micro-batch
   starts at weights + Adam + buckets + gradients = 20.3 GB exactly. So `gradient_as_bucket_view`
   saves nothing once accumulation is on, unless gradients are zeroed in place
   (`set_to_none=False`, untested here; the harness keeps its behaviour so E0–E5 stay comparable).
   It matters for E6 / E7: DDP with accumulation needs 20 B/param, not 16.
8. **FSDP's peaks hold the root, not a block's working set, plus an end-of-backward moment.** The
   as-run model added one gathered block + prefetch + its unsharded gradients (8 B/param × 50 M) to
   both loss-time peaks; measured forward peaks are 0.45 GB lower on 1B and 1.4B alike, because the
   last block is resharded before the loss runs and the first is gathered only after the logits'
   gradient is freed. Separately, at p = 2 the backward peak was *under*-predicted by 0.7 / 1.5 GB
   (1B / 1.4B): it comes at the end of backward, when all sharded FP32 gradients exist and the root's
   gradients are being reduce-scattered, 1.03–1.06 GB above weights + optimizer + sharded gradients at
   both sizes and both p (both models share the same 206 M-parameter root). Modelled as 5 B per root
   parameter (the root's FP32 reduce-scatter input, 4 B, plus `embed_in`'s BF16 gradient); fitted, not
   yet seen in a memory snapshot. Offload never reaches it (gradients go to the host).
9. **Which moment sets the peak** (`results/phases.md`, refined model): DDP the optimizer step
   (foreach temporary), DDP + fused the forward (buckets), ZeRO-1 the forward, FSDP at p = 2 the
   sharded optimizer step, FSDP full at p = 4 the end of backward on 1B (still the optimizer step on
   1.4B), grad-op at p = 4 the start of
   backward (all parameters unsharded, 2 B/param), offload the start of backward (activations +
   logits + the unsharded root: 1.93 GB on 1B, almost independent of model size).

### 7.3 Correctness and mixed precision
10. **FSDP's mixed precision is not autocast, and it shows** (§2.5 prediction confirmed). In FP32 every
    mode is identical to one GPU to an ulp. In BF16, DDP stays inside the single-GPU noise floor
    (2.3e-4 vs 4.1e-4); ZeRO-1 is 2× the floor; every FSDP mode is 3–5× (1.3e-3 to 2.1e-3), because
    `MixedPrecisionPolicy` casts *every* parameter, LayerNorms and embeddings included, to BF16, where
    autocast keeps them in FP32. Over 10 steps the gap does not grow (final losses 8.1425–8.1446);
    whether it does over a long run is an E7 question. Reducing every micro-batch changes nothing
    (1.3e-3 vs 1.4e-3), as it should. Offload's FP32 grad-norm differs by 1.3e-3 (CPU vs GPU AdamW
    and norm arithmetic) with the loss still identical.

### 7.4 What this means for E6 and E7
11. **On host-routed 4090s, sharding buys memory and costs time; never speed.** The memory story is
    exactly the ZeRO story (1.4B fits only when sharded; 5.1 GB per GPU at p = 4), but training 1B on
    4 GPUs is 4.2× slower than on one. For this project's question — the largest model that fits — the
    4090 pod is fine; for throughput, only GPUs with a real interconnect (E6: A100 SXM with NVLink)
    can show scaling. The E6 comparison now has a measured baseline: 3.75 / 1.47 GB/s bus bandwidth.
12. **CPU offload** keeps ~2 GB on each GPU at any model size; its cost here is mostly the same NCCL
    traffic plus 0.9 s per step of GPU idle while AdamW runs on the CPU (1B, p = 4): 2.1× FSDP full's
    step at p = 2, 1.2× at p = 4. That makes it the E7 route for 6.9B (≈ 110 GB of host RAM, 16 B/param).

## 8. Conclusion and limitations
Sharding does what the ZeRO formulas say, to within 0.06 GB for model state and, after two
refinements, within 0.16 GB for every one of 74 peak measurements: FSDP full cuts Pythia-1B from
20.25 to 5.12 GB per GPU on four GPUs, and Pythia-1.4B, which DDP cannot fit, trains under every
sharded mode. But on RTX 4090s, which have no P2P, NCCL moves data through host memory at 3.75 GB/s
(p = 2) and 1.47 GB/s (p = 4), so communication is 86–98% of every multi-GPU step and every
configuration is slower than one GPU (strong-scaling efficiency 0.03–0.36). A two-parameter α-β
model fitted on a 3-minute collective benchmark predicts the scaling overhead within 4–25% for every
mode, which makes the ranking a matter of bytes on the bus: FSDP grad-op (BF16 gathers) beats DDP,
and FSDP with accumulation moves 2.3× DDP's bytes.

Limitations: one pod, one topology (2 sockets; another 4090 host could place all four GPUs on one
socket and differ at p = 4); NCCL's protocol and SHM settings were left at their defaults (the LL
protocol is a suspected factor, untested); the long-run validation (`validation.yaml`, ~20 min) was
skipped to save cost, so steadiness over minutes rests on the ≤ 1.1% spread of three repeats and the
stable clocks; profiles cover p = 4 only and rank 0; the FSDP end-of-backward constant is fitted, not
traced to tensors in a snapshot; DDP's double gradient copy is inferred from exact byte counts, not a
snapshot. The exposed-communication numbers were first computed with each profiler step counted twice
(CPU and GPU step marks); fixed in `common/trace_analysis.py` and recomputed from the raw traces
before this write-up. Raw files (torch.profiler traces per mode and rank, Nsight Systems reports) are not in the repository (`profiles/raw/` is gitignored); they are
archived on Google Drive: [E5 raw traces](https://drive.google.com/drive/folders/16dshtCr468N7L3Egn78BHFtOUY9Pi0hE). To regenerate the profile figures from them, copy that folder to `profiles/raw/` and run `analyze.py`.
