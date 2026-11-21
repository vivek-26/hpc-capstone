# Hardware descriptions

One folder per pod type, then per Runpod pod ID: `hardware/<pod-type>/<pod-id>/`.
Written on the pod by `setup.sh` (via `scripts/capture_hardware.sh` and `common/calibrate.py`)
and pulled to the Mac with `scripts/pull_from_pod.sh`.

| File | Content |
|---|---|
| `nvidia-smi-q.txt`, `nvidia-smi.txt` | GPU, driver, clocks, power, ECC, PCIe |
| `nvidia-smi-topo.txt` | GPU interconnect: `NV#` = NVLink, `PHB`/`SYS` = PCIe through the host |
| `lscpu.txt`, `free.txt`, `df.txt`, `mounts.txt` | host CPU, memory, disks, the `/workspace` volume |
| `runpod_env.txt` | the pod's allocation (`RUNPOD_CPU_COUNT`, `RUNPOD_MEM_GB`, GPU count) |
| `cpu_allocation.txt` | cgroup CPU quota and the thread count chosen (`common/threads.py`) |
| `software.txt` | image tag, Python, PyTorch, CUDA, cuDNN, NCCL, transformers, nvcc, nsys |
| `calibration.json` | per-pod ceilings: matmul TFLOP/s, memory bandwidth, CPU↔GPU bandwidth, PCIe under load, acceptance result |
| `comm_p<N>.json` | collective bandwidth at N GPUs (`common/comm_bench.py`, multi-GPU pods) |

Results link here through `env.pod_id` and `env.pod_type` in every result JSON.

## Pods characterised before the experiments (21 Nov 2026)

| | Pod 1 | Pod 2 |
|---|---|---|
| GPU | 1× RTX 4090 24 GB | 1× RTX 4090 24 GB |
| Host CPU | AMD EPYC 75F3 | Intel Xeon Gold 6133 |
| cgroup | v1 | v2, quota 13.6 CPUs |
| RAM limit | 62 GB | 50 GB |
| BF16 matmul | 161 TFLOP/s | 167.5 TFLOP/s |
| GPU memory copy | 916 GB/s | 915 GB/s |
| Pinned CPU→GPU | 24 GB/s (PCIe Gen 4 ×16) | 3.1 GB/s (PCIe Gen 3 ×4) |

The 8× difference in CPU↔GPU bandwidth is why every pod is calibrated and checked (`common/calibrate.py`).
