# hpc-capstone

HPC Capstone Project, IIT Bombay ePGD. **Option 6: Memory-efficient training of large neural networks.**

> How large a model can we train on a fixed GPU memory budget, and how much throughput do we
> give up to get there? Every technique's memory saving is predicted from first principles,
> measured, and the gap explained.

Techniques: mixed precision (FP16/BF16 AMP, BF16 + FP32 master weights, pure BF16),
activation checkpointing (full, selective), gradient accumulation, ZeRO-1 / FSDP (ZeRO-2/3)
with CPU offload, and 8-bit Adam. Model family: Pythia (160M → 6.9B, randomly initialised;
memory and speed do not depend on weight values). Data: WikiText-103, pre-tokenized.
Hardware: Runpod Secure Cloud (RTX 4090, A100 SXM). Each experiment's question, prediction, method,
results and analysis are in its own `E*/README.md`; the write-up is in `report/`.

## Repository layout

```
common/            shared harness (every experiment measures the same way)
  train.py         one configuration -> one result JSON (timing, memory, MFU/HFU, losses)
  sweep.py         runs an experiment YAML, each run in a fresh process; resumable
  model.py         Pythia on the meta device, deterministic init, checkpointing wrappers, causal SDPA (FlashAttention)
  precision.py     precision modes, autocast, GradScaler, master weights, 8-bit Adam
  parallel.py      DDP, ZeRO-1, FSDP2 (grad-op / full / CPU offload)
  memory_model.py  analytical memory predictions
  metrics.py       memory accounting, FLOPs, MFU / HFU
  profiling.py     NVTX + record_function ranges, torch.profiler, CUDA memory snapshots, nsys capture range
  profile_analysis.py  trace -> GPU time by category / phase, data-loading check, operator roofline
  snapshot_analysis.py memory snapshot -> persistent vs transient timeline, largest allocations at the peak
  telemetry.py     nvidia-smi clocks / temperature / power / throttling sampled during every run
  profile_report.py  plots + tables from the profiling evidence (called by every analyze.py)
  trace_analysis.py  exposed communication from profiler traces
  calibrate.py     per-pod hardware calibration + acceptance check
  comm_bench.py    collective bandwidth benchmark (alpha-beta model)
  threads.py       CPU threads from the pod's real allocation (cgroup quota / RUNPOD_CPU_COUNT)
  data.py, prepare_data.py   deterministic batches from a uint16 memmap
  analysis.py      shared plotting / table helpers for analyze.py scripts
E0_baseline/ ... E7_max_model/   one folder per experiment:
  README.md        question, prediction, setup, method, reproduce, results, analysis, conclusion
  configs/*.yaml   sweeps (see common/sweep.py for the format)
  run.sh           runs the experiment on a pod
  analyze.py       results/ -> plots/ + results/*.md (run on the Mac)
  results/         one JSON per run (+ logs/, probes/); profiles/ small traces (raw/ gitignored)
hardware/          per pod type and pod ID: specs, topology, calibration, collective bandwidth
report/            the report (main.typ + sections/, built by build.sh), build_figures.py (cross-experiment figures), slides/
scripts/           capture_hardware, push/pull code & results, sync to volume, stop pod, pod_env.sh
smoke/             GPU smoke test for a new pod type (run.sh + pass/fail check)
setup.sh           pod bootstrap (packages, data, nsys, threads, calibration)
tests/             CPU tests of the harness (pytest)
```

## Local setup (Mac)

```bash
uv sync --all-extras          # Python 3.12, torch 2.9.1 (CPU/MPS), transformers, analysis tools
uv run pytest                 # CPU tests: precision/checkpointing/accumulation/sharding equivalence
uv run python -m common.memory_model --set precision=fp32      # predictions table
uv run python -m common.prepare_data --out data/wikitext103_pythia.bin   # ~50M tokens, once
```

Quick local smoke run of any experiment on a tiny model (no GPU):

```bash
uv run python -m common.sweep E2_checkpointing/configs/correctness.yaml \
  --set model=tiny data=synthetic device=cpu seq_len=128 measure_steps=3
```

## On a Runpod pod

One session, step by step (deploy, set up, smoke test, run, save, stop, analyse), is the command
list below; what each session found is recorded in that experiment's README (§6–8).

Pods: `runpod/pytorch:2.1.0-cu1281-torch291-ubuntu2404`, Secure Cloud, container disk 40 GB
(50 GB multi-GPU), no pod volume, global volume `hpc_data` mounted at `/workspace`, port 22/tcp.

```bash
# From the Mac: copy the working tree to the pod (direct TCP SSH details from the console)
export HPC_SSH_KEY=~/.runpod/ssh/runpodctl-ssh-key
bash scripts/push_to_pod.sh <pod-ip> <ssh-port>

# On the pod
cd /root/hpc-capstone
bash setup.sh                           # exit 2 = pod rejected (slow CPU, PCIe, RAM): redeploy
bash setup.sh --require multigpu        # E5 on 4090s (also rejects pods without PCIe Gen 4 x16)
bash smoke/run.sh                       # first session on a new pod type: PASS/FAIL of every GPU path
tmux new -d -s run 'bash E0_baseline/run.sh > /root/run_E0.log 2>&1'   # resumable; loads the env itself
bash scripts/sync_to_volume.sh          # durable copy of results on the volume

# From the Mac: pull results (small files), terminate the pod, analyse
bash scripts/pull_from_pod.sh <pod-ip> <ssh-port>
uv run python E0_baseline/analyze.py
uv run python report/build_figures.py
```

Upload the tokenized dataset to the volume once (from a running pod; the volume refuses
`rsync -a`/`scp -p` metadata, so write in place):
`rsync -r --inplace -e "ssh -p <port> -i $HPC_SSH_KEY" data/wikitext103_pythia.* root@<ip>:/workspace/data/`.

## Measurement protocol

Short steady-state runs: 10 warm-up steps discarded, median and IQR of 30 measured steps with a
device synchronisation per step; peak memory overall and per phase; model-state bytes counted
from the tensors; MFU and HFU against the datasheet peak and the pod's own calibrated peak;
correctness by exact comparison on identical batches and identical initial weights; one fresh
process per configuration. Every result records the git commit and the Runpod pod ID.

## Profiling evidence

Profiling runs live in separate configs (`profile.yaml`, `nsys.yaml`, `evidence.yaml`) whose results go to
`results/profiling/` or `results/nsys/`, so they never mix with timing results. Each raw output is
summarised **on the pod** right after it is written, and only the small summary comes back with
`pull_from_pod.sh` (raw files stay in `profiles/raw/` and on the volume):

| Raw output (gitignored) | Summary (committed) | Contents |
|---|---|---|
| torch.profiler trace | `profiles/<run>_rank<r>.profile.json` | GPU ms per step by kernel category and by phase (data / forward / backward / optimizer); GPU idle and the data-loading check; exposed communication; operator roofline (FLOPs and bytes from recorded shapes vs the pod's calibrated ceilings, the replacement for Nsight Compute, which Runpod blocks) |
| CUDA memory snapshot | `profiles/<run>_rank<r>.memtimeline.json` (+ `raw/*.memviz.html` viewer) | allocated memory over time, persistent vs transient, largest allocations at the peak |
| `.nsys-rep` | `profiles/nsys/<run>_*.csv` | `nsys stats`: kernels, CUDA API, memcpy, NVTX ranges |

Every run also samples `nvidia-smi` during the run (clocks, temperature, power, throttle reasons;
Nsight's GPU-metrics sampling is blocked on Runpod). Long validation runs (`E2/E5 configs/validation.yaml`)
check that 30-step measurements hold over ~5 minutes. `analyze.py` turns all of this into
`plots/profile_*.png`, `plots/roofline_*.png`, `plots/memory_timeline_*.png`, `plots/validation_*.png` and
`results/profile*.md`, `results/memory_timeline.md`, `results/nsys.md`, `results/validation.md`.
Re-summarise a raw file by hand with `python -m common.profile_analysis <trace>` or
`python -m common.snapshot_analysis <pickle>`.
