"""Shared harness for the memory-efficient training capstone.

Every experiment folder (E0_* ... E7_*) imports from here, so all experiments
measure time, memory and correctness in exactly the same way.

Modules
-------
config        RunConfig dataclass and YAML/JSON loading.
threads       Detect the pod's real CPU allocation (cgroup quota / RUNPOD_CPU_COUNT / affinity).
env           Record the software and hardware environment of a run.
data          Deterministic batches from a pre-tokenized memmap (or synthetic tokens).
prepare_data  Tokenize WikiText-103 into the memmap (run once, on the Mac).
model         Pythia model construction (meta-device init, deterministic weights, checkpointing).
precision     Precision modes, autocast, gradient scaling and optimizers.
parallel      DDP, ZeRO-1, FSDP2 (ZeRO-2/3, CPU offload) wrapping.
metrics       Memory accounting, FLOP counting, MFU/HFU.
profiling     torch.profiler, NVTX ranges, memory snapshots, nsys capture range.
trace_analysis  Exposed-communication analysis of profiler traces.
memory_model  Analytical memory predictions.
train         Runs one configuration and writes one result JSON.
sweep         Runs every variant of an experiment config, each in a fresh process.
calibrate     Per-pod hardware calibration and acceptance check.
comm_bench    Collective-communication bandwidth benchmark (torch.distributed / NCCL).
analysis      Helpers shared by every analyze.py.
"""
