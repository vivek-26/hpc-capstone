# E6 — PCIe vs NVLink: the same sharded job on two interconnects

> Status: **run 24 Nov 2026** on one 4× A100 SXM 80 GB pod (`xz60d4jibj3lac`): all 104 runs + 8 profiles +
> 2 Nsight Systems reports + the 300-step validation run completed, none failed (4 expected OOMs). §2 is the
> prediction as written before the session (prepared the same morning); §6–8 are the results.
> The 4090 side of every comparison is E5 (pod `hu58t50afe96u7`, 24 Nov).

> Figures: the images in this README are in [`plots/`](plots/). The submitted ZIP leaves that folder out to stay under the 10 MB upload limit, so if they don't display, they are on Google Drive: [E6 plots](https://drive.google.com/drive/folders/1cSBpdJSA4qRxdht7ZMr2jyes0v2TRHL-).

## 1. Question
E5 found that on RTX 4090s, which have no P2P and send traffic through host memory, every multi-GPU
configuration is slower than one GPU. Does the *same* sharded job (same configurations, same code, same
24 GB memory budget) scale when the GPUs talk over NVLink (A100 SXM), and does the α-β model, fitted only
on each pod's collective benchmark, explain the difference?

## 2. Hypothesis / prediction (written before running, 24 Nov 2026)
E6 runs **E5's configurations unchanged** (`tests/test_e6.py` checks that every run matches E5's), on
4× A100 SXM 80 GB. Each process's caching allocator is capped at **24.6 GB** (`memory_cap_gb`, §3).
That is what a 4090's allocator can reach: 25.25 GB total, minus the 0.64–0.66 GB of CUDA context and
NCCL that E5 measured outside the allocator. So the **4090 side of every comparison is E5's
measurements** (pod `hu58t50afe96u7`), paired run by run. Configuration everywhere: Pythia-1B / 1.4B
(160M for correctness), seq 2048, micro-batch 1, BF16 AMP + full checkpointing, foreach AdamW,
`expandable_segments`. Numbers below come from `uv run python E6_interconnect/analyze.py --predict`
(`results/predictions.md`).

### 2.1 Collective bandwidth (`comm_bench`, `results/interconnect_comm.md`, `plots/comm_busbw.png`)
| | PCIe via host (E5, measured) | NVLink (prediction) | ratio |
|---|---|---|---|
| bus bandwidth, p = 2 | 3.75 (all-reduce) / 3.3 (gather, scatter) GB/s | ~200 GB/s | ~55× |
| bus bandwidth, p = 4 | 1.47 / 1.3 GB/s | ~200 GB/s | ~135× |
| latency α | 43–57 µs | ~10–25 µs | 2–5× |
| NCCL transport (`comm_p<p>.log`) | `SHM/direct` (P2P disabled) | P2P over NVLink (`P2P/CUMEM` or `P2P/IPC`) | |

- A100 SXM has 12 NVLink-3 links per GPU (300 GB/s per direction). NCCL's ring typically reaches
  ~200–240 GB/s of bus bandwidth on large messages. The **placeholder is 200 GB/s and α = 25 µs for
  every collective**; the measured fit replaces it in every table after the session.
- **Bandwidth should not fall from p = 2 to p = 4** on NVLink: every pair has its own links (NVSwitch
  or a full NV# mesh; `setup.sh` refuses a pod without NVLink between every pair). E5's 4090s lost 2.5×
  at p = 4 to two crossings of the socket interconnect.
- **Unlike E5's flat curve, NVLink bandwidth should grow with message size up to ~64–256 MB**:
  latency is no longer negligible against transfer time. A 25 MB DDP bucket takes ~0.2 ms to transfer
  at p = 4, so α is ~10% of it.

### 2.2 Memory (`results/memory_vs.md`): the same as E5
The memory model has no hardware term, and the cap reproduces a 4090's budget. **Prediction: every
peak within ±0.1 GB of E5's measurement, and the same outcomes.**
- DDP (with or without fused AdamW) OOMs at 1.4B (28.3 / 26.7 GB predicted); every sharded mode fits.
- FSDP full on 1B: 10.12 GB at p = 2 and 5.08 GB at p = 4 (E5 measured 10.14 / 5.12).
- The tightest run is DDP with accumulation (strong and weak scaling): 23.42 GB, 1.2 GB under the cap.

Differences, if any, can come from FlashAttention or cuBLAS workspaces on sm80. NCCL's buffers sit
outside the allocator, so `device_used − reserved` may exceed E5's 0.65 GB with NVLink's extra channels.
That would not count against the cap, and the A100 has 80 GB.

### 2.3 Scaling (`results/scaling_vs.md`, `plots/strong_scaling_vs.png`, `plots/weak_scaling_vs.png`)
Step-time model (as E5 §2.4): T(p) = compute + exposed communication, where
compute = k·t_fb + (k−1)·t_add + t_opt/s, with s = p for ZeRO / FSDP and s = 1 for DDP.

The A100 terms are estimated from E3's 4090 terms:
- **t_fb = 0.085 s** (range 0.075–0.095), from the GEMM ceiling (~167 → ~280 TFLOP/s) and HBM
  bandwidth (0.94 → ~1.7 TB/s) for the memory-bound part.
- **t_add = 6 ms.**
- **t_opt = 40 ms.**

So T(1) = 0.76 s for strong scaling (k = 8; 4090: 1.30 s) and 0.40 s for weak scaling (k = 4).
Communication comes from α-β with the placeholder.

| scaling | mode | p = 2: comm / compute | p = 2: efficiency | p = 4: comm / compute | p = 4: efficiency | E5 measured at p = 4 |
|---|---|---|---|---|---|---|
| strong | DDP | 0.06 | 0.90–0.96 | 0.16 | **0.76–0.88** | 0.059 |
| strong | FSDP full | 0.13 | 0.89–1.0 | 0.24 | **0.83–1.0** | 0.040 |
| strong | FSDP full, reduce every micro | 0.22 | 0.83–1.0 | 0.32 | 0.77–1.0 | 0.033 |
| strong | FSDP grad-op | 0.09 | 0.93–1.0 | 0.17 | 0.88–1.0 | 0.054 |
| weak (k = 4) | DDP | 0.06 | 0.94–1.0 | 0.09 | 0.92–1.0 | 0.12 |
| weak | FSDP full | 0.13 | 0.93–1.0 | 0.20 | 0.90–1.0 | 0.052 |

(Ranges: no overlap … perfect overlap. A sharded mode can exceed 1.0 because its AdamW step is divided
by p: by up to ~2% in strong scaling and ~8% in weak scaling, where the step is 10% of T(1).)

- **Main prediction: on NVLink the job scales; strong-scaling efficiency at p = 4 rises from
  0.03–0.06 to ~0.8–1.0 (15–25×).** Communication drops from 11–29× the compute (E5, p = 4) to
  0.16–0.32×. The bytes on the bus are identical, because the job is identical (`results/predictions.md`).
- **The mode ranking changes.** On PCIe the ranking followed bytes on the bus (grad-op < DDP ≈ FSDP
  full < reduce-every-micro). On NVLink, communication is small and compute decides. **FSDP should
  match or beat DDP**: it shards the AdamW step (DDP repeats the full 40 ms on every GPU, 16% of its
  p = 4 step) and moves BF16 parameters. Reduce-every-micro remains the slowest FSDP mode.
- **Weak scaling ≥ 0.9 for both modes** (E5: 0.12 / 0.05). FSDP's per-micro-batch gathers still cost
  2.3× DDP's bytes, but that now means 73 ms against 34 ms, not 11 s against 4 s.
- **Karp–Flatt e should be small (~0.02–0.1) and roughly constant in p** (E5: 1.8 → 5.3, i.e. > 1).
  The remaining serial part is mostly DDP's replicated optimizer step and the last bucket/reduce-scatter
  that cannot overlap.
- Uncertainty: t_fb on the A100 (±12%) moves every efficiency by a few hundredths. Running NCCL kernels
  occupies SMs and HBM bandwidth, which slows overlapped compute by a few %. That is the part of
  communication the α-β model cannot see.

### 2.4 Where the time goes (`results/exposed_comm_vs.md`, `results/comm_model_vs.md`, `results/nsys.md`)
- **E5: 86–98% of every step was exposed communication** (1–4% overlapped). **E6: at most 6–25% even
  with no overlap**, and with overlap (DDP's buckets during the last backward, FSDP's prefetch)
  **~3–10% exposed at p = 4**. That would be the first configuration in this project to meet the
  lecture's ≤ 5–10% target.
- **Strong-scaling overhead T(p) − T(1)/p over the α-β prediction.** E5 measured 1.04–1.25: no overlap,
  plus NCCL ~20% slower in training. E6 prediction: **below 1, ~0.3–0.8**. For the first time overlap
  hides part of the communication, so the no-overlap α-β time is an upper bound, not an estimate.
- In Nsight Systems (`nsys.yaml`, p = 2), NCCL should no longer use the `RING_LL` protocol for large
  messages (expected: `LL128` or `Simple`; LL uses at most half the link). NCCL kernels should be a
  few % of GPU time, not 63–72%.

### 2.5 Network roofline (`plots/network_roofline.png`, `results/network_roofline.md`)
Communication intensity I = model FLOPs per step per GPU ÷ bytes each GPU puts on the bus per step
(Pythia-1B: 6.26 GFLOP per token, model FLOPs). Attainable rate = min(one-GPU rate, bus bandwidth × I).
- **The knee is at I* = one-GPU rate ÷ bus bandwidth.**
  - PCIe: ~79 TFLOP/s ÷ 3.3 / 1.47 GB/s ≈ 24,000 / 54,000 FLOP/B.
  - NVLink: ~135 TFLOP/s ÷ ~200 GB/s ≈ 700 FLOP/B.
- E5's and E6's runs share the same intensities, ~1,400–13,000 FLOP/B (e.g. strong DDP at p = 4:
  4,096 tokens × 6.26 GFLOP ÷ 6.07 GB ≈ 4,200). **Prediction: every E5 point lies left of its knee
  (bandwidth-bound, on the dotted no-overlap curve, as measured); every E6 point lies right of its knee
  (compute-bound, close to the one-GPU rate).** One picture explains the whole E5/E6 contrast.

### 2.6 Correctness (`results/correctness.md`)
As E5:
- FP32: every mode matches one GPU within the noise floor (~1e-6).
- BF16: DDP within the floor; ZeRO-1 ~2×; FSDP 3–5× the floor (`MixedPrecisionPolicy` casts every
  parameter to BF16).

NCCL may pick a different algorithm on NVLink (tree instead of ring) and so a different reduction
order. That changes the result by no more than the floor.

## 3. Setup
- **Hardware:** 4× A100 SXM 80 GB (NVLink), Secure Cloud (~$8.76/hr, 24 Nov). p = 1, 2, 4 on one pod
  via `torchrun --nproc_per_node`.
- **Acceptance:** `setup.sh --require multigpu,nvlink,offload --min-ram-gb 45`. It requires:
  - an `NV#` path between **every** GPU pair in `nvidia-smi topo -m` (new for E6; a PCIe-only A100
    pod passes every other check);
  - PCIe Gen 4 ×16 and ≥ 20 GB/s pinned H2D on every GPU, and RAM for the offload runs;
  - a host CPU ≤ 20 µs per launch.

  `run.sh` checks NVLink again from `topo_session.txt` and stops if it is missing
  (`HPC_ALLOW_NO_NVLINK=1` overrides).
- **Smoke test:** this is the first A100 pod, so run `bash smoke/run.sh` once. Pythia-1B (head dim 256)
  should get FlashAttention on sm80.
- **Memory cap:** `memory_cap_gb: 24.6` → `torch.cuda.set_per_process_memory_fraction(24.6e9 / total)`.
  It is recorded in each result (`memory_cap`). The original draft's `memory_fraction: 0.3` would have
  allowed 25.5 GB: 0.9 GB more than a 4090, enough to move an OOM boundary. The cap covers the
  allocator only; the CUDA context and NCCL buffers are outside it, as they are on the 4090.
- **Hardware details:** `hardware/<pod-type>/<pod-id>/`: calibration (incl. `topology`),
  `topo_session.txt`, `comm_p<p>.json`, and the NCCL transport log `comm_p<p>.log`.
- **Software:** `runpod/pytorch:2.1.0-cu1281-torch291-ubuntu2404` (PyTorch 2.9.1, CUDA 12.8,
  NCCL 2.27.5), as every other pod.

## 4. Method
- **Collectives and transport:** NVLink check, `comm_bench` at p = 2 and 4 with `NCCL_DEBUG=INFO`.
- **Runs:** the E5 sweep, run for run (104 runs at p = 1, 2, 4):
  - correctness: FP32 and BF16 sets with noise floors;
  - memory: 6 modes × {1B, 1.4B} at p = 2, 4;
  - strong scaling (4 modes) and weak scaling (2 modes) at p = 1, 2, 4, 3 repeats each;
  - 8 profiles, 2 Nsight Systems reports, and a 300-step validation run.

  Same protocol: fresh process, warm-up discarded, median and IQR, per-rank telemetry.
- **Analysis:** `analyze.py` first runs E5's analysis on the A100 results (tables titled
  "E6 (A100 NVLink)"). Then it pairs every A100 run with E5's run of the same name: collectives, scaling,
  exposed communication, α-β overhead, memory, and the network roofline.
- **What to compare:** efficiencies, exposed fractions and overhead/prediction ratios, **not raw step
  times**. The A100 also computes ~1.7× faster, which by itself makes communication relatively more
  expensive.
- **Failures:** a failed run does not stop the session; `run.sh` lists failures at the end.

## 5. How to reproduce
```bash
bash setup.sh --require multigpu,nvlink,offload --min-ram-gb 45   # on the pod
bash smoke/run.sh                                                 # first A100 pod only (~4 min)
NPROCS="1 2 4" bash E6_interconnect/run.sh      # 104 runs; ~1 h estimated (§2.3 step times + ~15 s per run)
NPROCS="1 2 4" bash E6_interconnect/run.sh --dry-run   # on the Mac: every run, nothing executed
```
Analysis (on the Mac, after `bash scripts/pull_from_pod.sh <ip> <port> --raw`):
```bash
uv run python E6_interconnect/analyze.py --predict   # §2 table (results/predictions.md), any time
uv run python E6_interconnect/analyze.py
```

## 6. Results
**Pod** `xz60d4jibj3lac` (Secure Cloud): 4× A100-SXM4-80GB, Intel Xeon Platinum 8470, 96 vCPU (81-thread quota),
471 GB RAM. Acceptance (`multigpu,nvlink,offload`) passed in 102 s of setup: 5.9 µs per launch, 65 ns per loop
step; BF16 269.6–271.7 TFLOP/s (86–87% of the 312 datasheet), HBM copy 1,758–1,761 GB/s, PCIe Gen 4 ×16 with
25.8–26.5 GB/s pinned H2D. **Topology: `NV12` between every pair, all four GPUs on one NUMA node.** Smoke test:
every check passed, incl. FlashAttention on sm80 (`flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel`). Sweep
09:36–10:18 UTC (42 min; estimate ~1 h), pod ~50 min (~$7.5). Every run used `expandable_segments` and the
24.6 GB cap (`memory_cap.fraction` 0.2891 of 85.09 GB, verified in each result). Clocks 1,410 MHz throughout,
≤ 63 °C, no throttle reasons.

### 6.1 Collective bandwidth (`results/interconnect_comm.md`, `plots/comm_busbw.png`)
| p | collective | PCIe α µs | PCIe bus bw GB/s | NVLink α µs | **NVLink bus bw GB/s** (fit; peak at 512 MB–1 GB) | NVLink / PCIe |
|---|---|---|---|---|---|---|
| 2 | all-reduce | 57 | 3.75 | 21 | **157** (178) | 42× |
| 2 | all-gather / reduce-scatter | 43 / 44 | 3.34 / 3.33 | 20 / 21 | **119 / 144** (138 / 165) | 36× / 43× |
| 4 | all-reduce | 47 | 1.47 | 24 | **177** (201) | 120× |
| 4 | all-gather / reduce-scatter | 47 / 51 | 1.27 / 1.30 | 20 / 21 | **156 / 167** (185 / 204) | 123× / 128× |

NCCL transport `P2P/CUMEM/read` on every link, **24 channels** (E5: `SHM/direct`, 2–4 channels). Bandwidth
*rises* from p = 2 to p = 4 and keeps growing with message size up to 512 MB–1 GB; E5's was flat from ~1 MB.

### 6.2 Memory (`results/memory_vs.md`)
**All 38 measured peaks (memory runs at p = 2, 4; strong and weak scaling at p = 1, 2, 4) equal E5's to within
0.013 GB** (37 of them within 0.005 GB; the exception is FSDP full on 1B at p = 4, 5.13 vs 5.12), and the same four runs OOM (DDP and DDP + fused at 1.4B, p = 2 and 4). The tightest run,
DDP + accumulation, peaks at 23.41 GB on both GPUs. The A100 uses 0.5–0.6 GB more device memory outside
the allocator (`device_used_gb`; NCCL's 24 channels and P2P buffers), which the cap does not count.

### 6.3 Correctness (`results/correctness.md`; Pythia-160M, 10 steps, p = 4)
| set | run | max \|Δloss\| vs 1 GPU | max rel Δ grad-norm |
|---|---|---|---|
| FP32 | noise floor; DDP, ZeRO-1, FSDP grad-op / full / offload | **9.5e-7 (all)** | 1.0e-7 – 2.0e-7 (offload 1.2e-3) |
| BF16 AMP + ckpt | noise floor (`corr_bf16_single_repeat`) | 3.4e-4 | 2.3e-3 |
| BF16 AMP + ckpt | DDP / ZeRO-1 | 2.1e-4 / 1.2e-4 | 1.4e-3 / 8.5e-4 |
| BF16 AMP + ckpt | FSDP full / full + reduce / grad-op / offload | 2.2e-3 / 2.1e-3 / 2.1e-3 / 2.1e-3 | 1.1e-3 – 3.8e-3 |

As E5: FP32 identical to one GPU (one ulp), DDP and ZeRO-1 inside the BF16 floor, FSDP ~6× the floor
(`MixedPrecisionPolicy` casts every parameter to BF16).

### 6.4 Scaling (`results/scaling_vs.md`, `results/scaling.md`, `plots/strong_scaling_vs.png`, `plots/weak_scaling_vs.png`)
Median of 3 repeats (spread ≤ 2.8%); efficiency strong = T(1)/(p·T(p)), weak = T(1)/T(p):

| scaling | mode | T(1) s | p = 2: T / eff | **p = 4: T / eff** | predicted eff at p = 4 | E5 eff at p = 4 | Karp–Flatt e (p = 2 → 4) |
|---|---|---|---|---|---|---|---|
| strong | DDP | 1.025 | 0.548 / 0.94 | 0.308 / **0.83** | 0.76–0.88 | 0.059 | 0.069 → 0.067 |
| strong | FSDP full | 1.041 | 0.562 / 0.93 | 0.292 / **0.89** | 0.83–1.0 | 0.040 | 0.080 → 0.041 |
| strong | FSDP full, reduce every micro | 1.132 | 0.587 / 0.96 | 0.297 / **0.95** | 0.77–1.0 | 0.033 | 0.037 → 0.017 |
| strong | FSDP grad-op | 0.984 | 0.519 / 0.95 | 0.273 / **0.90** | 0.88–1.0 | 0.054 | 0.055 → 0.036 |
| weak (k = 4) | DDP | 0.536 | 0.548 / 0.98 | 0.552 / **0.97** | 0.92–1.0 | 0.12 | — |
| weak | FSDP full | 0.550 | 0.566 / 0.97 | 0.543 / **1.01** | 0.90–1.0 | 0.052 | — |

**Every measured efficiency lies inside its predicted range.** Speedup at p = 4: 3.3× (DDP) to 3.6× (FSDP
grad-op), against 0.13–0.24× on E5's 4090s (slower than one GPU). Throughput on 4 GPUs 53–60k tokens/s (one
A100: 16k; E5 at p = 4: 1.5–3.0k). Cost **$0.040–0.046 per million tokens on 4 A100s** vs $0.037–0.042 on one (E5:
$0.020 on one 4090, $0.33 on four). Validation (`results/validation.md`): a 300-step FSDP run at p = 2 is
within 0.9% of the 20-step repeats with no drift (−0.5%), same peak, constant 1,410 MHz.

### 6.5 Where the time goes (`results/exposed_comm_vs.md`, `results/comm_model_vs.md`, `results/nsys.md`)
torch.profiler, p = 4, rank 0 (per step):

| run | step ms | compute ms | NCCL ms | **overlapped** (E5) | **exposed of step** (E5) |
|---|---|---|---|---|---|
| DDP, k = 1 | 189 | 178 | 43 | **90%** (2%) | **2.2%** (95%) |
| ZeRO-1, k = 1 | 184 | 147 | 85 | 68% (1%) | 15% (98%) |
| FSDP grad-op, k = 1 | 172 | 127 | 38 | 47% (4%) | 12% (95%) |
| FSDP full, k = 1 | 186 | 145 | 92 | 66% (3%) | 17% (96%) |
| FSDP offload, k = 1 | 600 | 132 | 145 | 46% (3%) | 13% + 390 ms GPU idle (86%) |
| DDP, k = 2 (strong) | 355 | 303 | 128 | 67% (2%) | 12% (93%) |
| FSDP full, k = 2 (strong) | 362 | 273 | 142 | 64% (4%) | 14% (95%) |
| FSDP full + reduce, k = 2 | 361 | 275 | 166 | 66% (3%) | 16% (96%) |

Strong-scaling overhead T(p) − T(1)/p over the α-β prediction (no overlap): FSDP full 0.53 / 0.58, grad-op
0.54 / 0.69, reduce-every-micro 0.17 / 0.19 (p = 2 / 4); DDP **1.21 / 1.36**. E5: 1.04–1.25 for every mode.
Nsight Systems (p = 2): NCCL kernels 15% of DDP's GPU time, 19% of FSDP's (E5: 72% / 63%); every training
collective still runs **`RING_LL`**.

### 6.6 Network roofline (`plots/network_roofline.png`, `results/network_roofline.md`)
At the same communication intensities (1,400–12,700 model FLOPs per bus byte), E5's points sit on their
no-overlap curves, 3–60× below the 4090's one-GPU rate (79 TFLOP/s), and E6's sit at 69–99 TFLOP/s, at or just
under the A100's one-GPU rate (99 TFLOP/s): every E6 point is right of NVLink's knee (99 TFLOP/s ÷ 144–167 GB/s
≈ 600–700 FLOP/B), every E5 point left of PCIe's (24,000 / 61,000 FLOP/B).

## 7. Analysis
### 7.1 Predictions vs outcome
1. **The headline held: the same job scales on NVLink.** Strong-scaling efficiency at p = 4 went from
   0.03–0.06 to 0.83–0.95 (15–29×), weak from 0.05–0.12 to 0.97–1.01, every value inside the §2.3 range;
   memory and correctness were identical to E5, as predicted. Nothing about the job changed: the bytes on the
   bus per step are E5's (4–15 GB per GPU), and each pod's own `comm_bench` explains the difference. On the
   4090s communication was 11–29× the compute at p = 4; on NVLink it is 0.13–0.30×.
2. **The bandwidth placeholder was close; the compute estimate was not.** Measured NVLink bus bandwidth was
   119–177 GB/s (fit) against the 200 GB/s placeholder, α 20–24 µs against 25. But one A100 runs this job only
   **1.27× faster than a 4090** (T(1) 1.02 vs 1.30 s), not ~1.7× (predicted 0.76 s). The profiles show why
   (per k = 1 step, 4090 → A100): GEMMs 1.34–1.41× faster (the A100's GEMMs reach ~88% of its 270 TFLOP/s
   ceiling at one 2048-token sequence, the 4090's ~100% of 167), elementwise 1.6× (HBM), but **FlashAttention
   at head dimension 256, autocast's copy/cast kernels and LayerNorm run at the same speed on both** (0.6–1.0×).
   Those are ~28% of the compute on Pythia-1B (DDP k = 1: 49 of 178 ms), and they do not scale with the datasheet. With the measured
   terms (t_fb = 0.114 s, t_opt = 46 ms) and the measured α-β fits, the model brackets every efficiency again,
   with narrower ranges (e.g. DDP p = 4: 0.79–0.90, measured 0.83). The slower compute *helps* scaling (more
   compute to hide the same communication), which is why the efficiencies sit in the upper half of the ranges.
3. **The mode ranking flipped, as predicted, and for the predicted reason.** On PCIe the order followed bytes on
   the bus (grad-op > DDP > FSDP full > reduce-every-micro in efficiency). On NVLink it is reduce-every-micro ≈
   grad-op ≈ FSDP full > DDP, and in absolute time at p = 4 FSDP grad-op (273 ms) < FSDP full (292) ≈
   reduce-every-micro (297) < DDP (308). DDP is the only mode that runs the full 46 ms AdamW step on every GPU
   (FSDP's sharded step: 11.6 ms at p = 4). This is also why **DDP's overhead exceeds its no-overlap
   communication prediction (1.21 / 1.36)** while every FSDP mode is below it: the "ideal" T(1)/p divides the
   optimizer by p, DDP does not. Subtracting the replicated step (46 ms × (1 − 1/p) = 23 / 35 ms) leaves
   12 / 17 ms, 0.42 / 0.46 of the predicted communication — the same overlap level as FSDP.
   (Reduce-every-micro's 0.95 is partly a slower reference: at p = 1 its extra per-micro-batch reductions cost
   9%; in absolute time it ties FSDP full.)
4. **Overlap appeared, but exposed communication is above the 5–10% target except for DDP at k = 1.**
   Predicted ~3–10% exposed at p = 4; measured 2.2% for DDP (90% of its NCCL time hidden behind backward) but
   12–17% for ZeRO-1 and every FSDP configuration, and 12–16% in the strong-scaling configuration (k = 2).
   Communication is now 47–90% overlapped (E5: 1–4%), so the no-overlap α-β time is an upper bound, as predicted
   (overhead / prediction 0.17–0.69). What stays exposed in FSDP: the first all-gather of each step (nothing to
   overlap with), the last reduce-scatter before the optimizer, and NCCL kernels slowing the compute they overlap
   (NCCL's 24 channels occupy SMs: traced NCCL time is 1.1–4× the α-β transfer time, versus 1.2–1.5× on the
   4090s). FSDP's per-block gathers in backward also leave the GPU idle 9–38 ms per step (CPU-side scheduling of
   ~17 gathers per micro-batch), visible as idle time rather than communication.
5. **One prediction was wrong: the NCCL protocol.** Every training collective still ran `RING_LL` (Nsight
   Systems), as on the 4090s; LL128 / Simple were expected for large messages. The benchmark reaches 178–204
   GB/s on 512 MB–1 GB messages, but training sends DDP's 25 MB buckets and FSDP's per-block shards, where NCCL's
   tuner keeps LL. Not tested: forcing `NCCL_PROTO=Simple` (it would mainly shorten the exposed tail; at
   0.13–0.30× of compute the gain is bounded by a few %).
6. **Karp–Flatt e = 0.017–0.08, roughly constant or falling with p** (E5: 1.8 → 5.3, growing). A small, fixed
   serial part — the unsharded/unoverlapped work — rather than an overhead that grows with p. Predicted 0.02–0.1.
7. **Network roofline: one picture for E5 and E6.** The same jobs, at the same 1,400–12,700 FLOP/B, sit left of
   the PCIe knee (bandwidth-bound, on the dotted no-overlap curves: no overlap on the 4090s) and right of the
   NVLink knee (compute-bound). The knee moved ~40–90× to the left; the workload did not move at all.

### 7.2 What this means for the project
8. **Sharding is a memory technique on any interconnect, and a throughput technique only on a fast one.**
   E5 and E6 measured identical memory (to 0.013 GB) under the same 24.6 GB budget: FSDP full fits Pythia-1B in
   5.1 GB per GPU and makes 1.4B trainable where DDP OOMs. What the interconnect decides is whether that costs
   time: on host-routed 4090s 4 GPUs were 4.2× slower than one; on NVLink 3.3–3.6× faster. For E7 (largest
   model), NVLink makes the multi-GPU configurations practical in time, not only in memory.
9. **Cost.** At p = 4, $0.040–0.046 per million tokens on A100s, close to one A100 ($0.037–0.042) because
   efficiency is 0.83–1.0. One 4090 ($0.020) is still the cheapest per token for a 1B model that fits on one
   GPU; 4090s in parallel are the most expensive ($0.33).

## 8. Conclusion and limitations
The same 104-run sharding study, run unchanged on 4× A100 SXM with each process capped at a 4090's 24.6 GB,
reproduced E5's memory (38 peaks within 0.013 GB, the same 4 OOMs) and E5's correctness, and turned E5's scaling inside out:
strong-scaling efficiency at four GPUs rose from 0.03–0.06 to 0.83–0.95 and weak scaling to 0.97–1.01. The
cause is the interconnect alone — collective bandwidth 36–43× higher at p = 2 and 120–128× at p = 4 (NCCL P2P
over NV12 links instead of staging through host memory) — and the α-β model fitted on each pod's 3-minute
collective benchmark predicted the change before the session. With communication small, overlap starts to
matter (47–90% hidden, E5: 1–4%) and the ranking of modes flips from "fewest bytes" to "least replicated
compute": FSDP beats DDP because it shards the optimizer step. The miss was compute: one A100 runs Pythia-1B
only 1.27× faster than a 4090, because FlashAttention at head dimension 256, casts and normalisation do not
speed up with the A100's datasheet.

Limitations: one pod per interconnect, with different GPUs (efficiencies and fractions are compared, not step
times); the 24.6 GB cap limits the allocator, not bandwidth or caches; NCCL at its defaults on both pods (`RING_LL`
everywhere; E5's 4090 `NCCL_PROTO=Simple` / SHM check is still open, E5 README §8); full checkpointing adds ~14%
compute on both sides, which flatters efficiency; profiles cover p = 4, rank 0; the NVLink placeholder and the
A100 compute terms were estimates (stated in §2, replaced by measurements here). Raw files (torch.profiler traces per mode and rank, Nsight Systems reports) are not in the repository (`profiles/raw/` is gitignored); they are
archived on Google Drive: [E6 raw traces](https://drive.google.com/drive/folders/1ShdcRKqnqeuzujfwWYPvF6j1XPREzGuC). To regenerate the profile figures from them, copy that folder to `profiles/raw/` and run `analyze.py`.
