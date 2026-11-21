"""Record the environment a run executed in: code version, pod, hardware, software."""

from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=10, cwd=REPO_ROOT).stdout.strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        return None


def git_info() -> dict[str, Any]:
    commit = _run(["git", "rev-parse", "HEAD"])
    if commit:
        dirty = bool(_run(["git", "status", "--porcelain", "--untracked-files=no"]))
        return {"git_commit": commit, "git_dirty": dirty}
    # On pods the tree is rsynced without .git; scripts/push_to_pod.sh records the commit here.
    marker = REPO_ROOT / ".git_commit"
    if marker.exists():
        text = marker.read_text().strip()
        return {"git_commit": text.removesuffix("-dirty") or None, "git_dirty": text.endswith("-dirty")}
    return {"git_commit": os.environ.get("HPC_GIT_COMMIT"), "git_dirty": None}


def pod_type(gpu_name: str | None = None, gpu_count: int | None = None) -> str:
    """Short label such as ``1xRTX4090`` or ``4xA100-SXM4-80GB``."""
    import torch

    if gpu_name is None:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if gpu_count is None:
        env = os.environ.get("RUNPOD_GPU_COUNT")
        gpu_count = int(env) if env else (torch.cuda.device_count() if torch.cuda.is_available() else 0)
    short = gpu_name.replace("NVIDIA", "").replace("GeForce", "").replace(" ", "").strip()
    return f"{gpu_count}x{short}" if gpu_count else short


def collect(local_rank: int = 0) -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        **git_info(),
        "pod_id": os.environ.get("RUNPOD_POD_ID"),
        "pod_type": None,
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cpu_threads_per_process": torch.get_num_threads(),
        "runpod_cpu_count": os.environ.get("RUNPOD_CPU_COUNT"),
        "runpod_mem_gb": os.environ.get("RUNPOD_MEM_GB"),
        "calibration_file": os.environ.get("HPC_CALIBRATION"),
        # caching-allocator settings in force (e.g. expandable_segments:True); None = PyTorch default
        "pytorch_alloc_conf": os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    }
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(local_rank)
        info.update(
            gpu_name=props.name,
            gpu_mem_gb=round(props.total_memory / 1e9, 2),
            gpu_count=torch.cuda.device_count(),
            cudnn=torch.backends.cudnn.version(),
            nccl=".".join(map(str, torch.cuda.nccl.version())) if hasattr(torch.cuda, "nccl") else None,
        )
        info["pod_type"] = pod_type(props.name)
        query = ("--query-gpu=driver_version,clocks.sm,clocks.max.sm,temperature.gpu,"
                 "power.limit,pcie.link.gen.current,pcie.link.width.current")
        smi = _run(["nvidia-smi", query, "--format=csv,noheader",
                    f"--id={local_rank}"])
        info["nvidia_smi"] = smi
    else:
        info["pod_type"] = f"cpu-{platform.machine()}"
    return info
