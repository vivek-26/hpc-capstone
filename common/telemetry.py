"""GPU clocks, temperature and power sampled *during* a run (so short runs cannot be flattered by a cool GPU).

Nsight's GPU-metrics sampling is blocked inside Runpod containers, so ``nvidia-smi``
in loop mode stands in for it: one background ``nvidia-smi --query-gpu ... -lms <interval>``
process per rank writes CSV lines to a log file, and the run's result JSON gets a summary per
window (warm-up vs measured steps): SM clock (median / min / max), temperature, power,
utilisation and any clock-throttle reasons. A short run that finishes before the GPU heats up
would show higher clocks than a long one; this is what the long validation runs check.

Overhead: one extra process waking every ``interval_ms``; nothing runs in the training process.
"""

from __future__ import annotations

import datetime as dt
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Any

BASE_FIELDS = ["timestamp", "clocks.sm", "clocks.max.sm", "clocks.mem", "temperature.gpu", "power.draw",
               "utilization.gpu", "pstate"]
# The throttle-reason field was renamed in newer drivers; use whichever this driver supports.
THROTTLE_FIELDS = ["clocks_event_reasons.active", "clocks_throttle_reasons.active"]
THROTTLE_BITS = {
    0x1: "gpu_idle", 0x2: "applications_clocks_setting", 0x4: "sw_power_cap", 0x8: "hw_slowdown",
    0x10: "sync_boost", 0x20: "sw_thermal_slowdown", 0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown", 0x100: "display_clock_setting",
}
TS_FORMAT = "%Y/%m/%d %H:%M:%S.%f"
MAX_SAMPLES_KEPT = 3000


def decode_throttle(mask: int) -> list[str]:
    return [name for bit, name in THROTTLE_BITS.items() if mask & bit]


def _num(v: str) -> float | None:
    try:
        return float(v)
    except ValueError:
        return None


def parse_csv(text: str, fields: list[str]) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --format=csv,noheader,nounits`` lines into dicts (bad lines skipped)."""
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(fields):
            continue
        try:
            ts = dt.datetime.strptime(parts[0], TS_FORMAT)
        except ValueError:
            continue
        row: dict[str, Any] = {"time": ts}
        for f, v in zip(fields[1:], parts[1:]):
            if f == "pstate":
                row[f] = v
            elif f in THROTTLE_FIELDS:
                try:
                    row["throttle"] = int(v, 16)
                except ValueError:
                    row["throttle"] = None
            else:
                row[f] = _num(v)
        rows.append(row)
    return rows


def _stats(vals: list[float]) -> dict[str, float] | None:
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"median": statistics.median(vals), "mean": statistics.fmean(vals), "min": min(vals), "max": max(vals)}


def summarize(rows: list[dict[str, Any]], marks: dict[str, dt.datetime]) -> dict[str, Any]:
    """Summaries for the warm-up and measured windows, plus a downsampled time series.

    ``marks`` holds local wall-clock times ``measure_start`` and ``measure_end`` (same clock as
    nvidia-smi's timestamp field). Sample times in the series are seconds since measure_start.
    """
    start, end = marks.get("measure_start"), marks.get("measure_end")
    windows: dict[str, list[dict[str, Any]]] = {"warmup": [], "measure": [], "all": rows}
    for r in rows:
        if start and r["time"] < start:
            windows["warmup"].append(r)
        elif start and (end is None or r["time"] <= end):
            windows["measure"].append(r)
    out: dict[str, Any] = {"n_samples": len(rows)}
    for name, rs in windows.items():
        if not rs:
            continue
        masks = {r.get("throttle") for r in rs if r.get("throttle")}
        reasons = sorted({n for m in masks for n in decode_throttle(m)} - {"gpu_idle"})
        out[name] = {
            "n": len(rs),
            "sm_clock_mhz": _stats([r.get("clocks.sm") for r in rs]),
            "sm_clock_max_mhz": next((r.get("clocks.max.sm") for r in rs if r.get("clocks.max.sm")), None),
            "mem_clock_mhz": _stats([r.get("clocks.mem") for r in rs]),
            "temperature_c": _stats([r.get("temperature.gpu") for r in rs]),
            "power_w": _stats([r.get("power.draw") for r in rs]),
            "utilization_pct": _stats([r.get("utilization.gpu") for r in rs]),
            "pstates": sorted({r.get("pstate") for r in rs if r.get("pstate")}),
            "throttle_reasons": reasons,
        }
    origin = start or (rows[0]["time"] if rows else None)
    step = max(1, len(rows) // MAX_SAMPLES_KEPT)
    out["series_fields"] = ["t_s", "sm_clock_mhz", "temperature_c", "power_w", "utilization_pct"]
    out["series"] = [
        [round((r["time"] - origin).total_seconds(), 3), r.get("clocks.sm"), r.get("temperature.gpu"),
         r.get("power.draw"), r.get("utilization.gpu")]
        for r in rows[::step]
    ] if origin else []
    return out


class GpuTelemetry:
    """Background ``nvidia-smi`` sampler for one GPU (a no-op without CUDA or nvidia-smi)."""

    def __init__(self, enabled: bool, device, log_path: Path, interval_ms: int = 500):
        self.enabled = (bool(enabled) and getattr(device, "type", "cpu") == "cuda"
                        and shutil.which("nvidia-smi") is not None)
        self.device = device
        self.log_path = Path(log_path)
        self.interval_ms = interval_ms
        self.proc: subprocess.Popen | None = None
        self.fields: list[str] = []
        self.marks: dict[str, dt.datetime] = {}
        self._fh = None

    def _gpu_id(self) -> str:
        """nvidia-smi --id must name the *physical* GPU; CUDA_VISIBLE_DEVICES renumbers them."""
        import torch

        props = torch.cuda.get_device_properties(self.device)
        uuid = getattr(props, "uuid", None)
        if uuid:
            s = str(uuid)
            return s if s.startswith("GPU-") else f"GPU-{s}"
        return str(self.device.index or 0)

    def _throttle_field(self, gpu: str) -> str | None:
        for f in THROTTLE_FIELDS:
            q = subprocess.run(["nvidia-smi", f"--query-gpu={f}", "--format=csv,noheader", f"--id={gpu}"],
                               check=False, capture_output=True, text=True, timeout=10)
            if q.returncode == 0 and q.stdout.strip().startswith("0x"):
                return f
        return None

    def start(self) -> None:
        if not self.enabled:
            return
        try:
            gpu = self._gpu_id()
            self.fields = BASE_FIELDS + [f for f in [self._throttle_field(gpu)] if f]
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.log_path, "w")  # noqa: SIM115 - stays open for the sampler's lifetime
            self.proc = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={','.join(self.fields)}", "--format=csv,noheader,nounits",
                 f"--id={gpu}", f"--loop-ms={self.interval_ms}"],
                stdout=self._fh, stderr=subprocess.DEVNULL)
        except Exception as err:  # noqa: BLE001 - telemetry must never break a run
            print(f"[telemetry] disabled: {err}")
            self.enabled = False

    def mark(self, label: str) -> None:
        self.marks[label] = dt.datetime.now()

    def stop(self) -> dict[str, Any] | None:
        if not self.enabled or self.proc is None:
            return None
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.proc = None
        if self._fh:
            self._fh.close()
        try:
            rows = parse_csv(self.log_path.read_text(errors="replace"), self.fields)
            out = summarize(rows, self.marks)
            out["fields"] = self.fields
            out["interval_ms"] = self.interval_ms
            out["log"] = str(self.log_path)
            return out
        except Exception as err:  # noqa: BLE001
            return {"error": str(err)}
