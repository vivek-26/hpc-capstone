"""Turn a CUDA memory snapshot into a small timeline JSON.

The snapshot pickle (``torch.cuda.memory._dump_snapshot``) is the source for the "one training
step" memory slide, but it is large and normally viewed by hand at pytorch.org/memory_viz. This
module extracts what the report needs, on the pod, right after the snapshot is taken:

* allocated memory over time, split into **persistent** allocations (never freed inside the
  snapshot window: weights and optimizer state) and **transient** ones (activations,
  temporaries, and gradients, which ``zero_grad(set_to_none=True)`` frees every step);
* the peak, when it happens, and the largest live allocations at the peak, each labelled with the
  first Python frame outside torch that allocated it (e.g. the logits in the LM head).

``common/profile_report.py`` plots the timeline on the Mac. A self-contained HTML version of the
interactive viewer is also written next to the pickle (``*.memviz.html``), so no upload is needed.

    python -m common.snapshot_analysis E0_baseline/profiles/raw/snapshot_410m_rank0.snapshot.pickle
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Any

MAX_POINTS = 3000
GB = 1e9


def _where(frames: list[dict] | None) -> str:
    """First Python frame outside torch's own files, e.g. 'modeling_gpt_neox.py:123 forward'."""
    frames = frames or []
    for f in frames:
        fn = str(f.get("filename", ""))
        if fn.endswith(".py") and "/torch/" not in fn and "\\torch\\" not in fn:
            return f"{Path(fn).name}:{f.get('line')} {f.get('name')}"
    for f in frames:
        fn = str(f.get("filename", ""))
        if fn.endswith(".py"):
            return f"{Path(fn).name}:{f.get('line')} {f.get('name')}"
    return str(frames[0].get("name", "?"))[:80] if frames else "?"


def summarize(snap: dict[str, Any], device: int = 0, max_points: int = MAX_POINTS) -> dict[str, Any]:
    traces = snap.get("device_traces") or []
    events = traces[device] if device < len(traces) else []
    actions = {e.get("action") for e in events}
    free_actions = {"free_completed"} if "free_completed" in actions else {"free_requested", "free"}

    # pass 1: which allocations are still live at the end of the window (persistent)?
    live: dict[int, int] = {}
    net = 0
    for i, e in enumerate(events):
        a = e.get("action")
        if a == "alloc":
            live[e["addr"]] = i
            net += e["size"]
        elif a in free_actions and e.get("addr") in live:
            live.pop(e["addr"])
            net -= e["size"]
    persistent_idx = set(live.values())

    end_alloc = sum(b.get("size", 0) for seg in snap.get("segments", []) if seg.get("device", device) == device
                    for b in seg.get("blocks", []) if str(b.get("state", "")).startswith("active"))
    # Allocations made before recording started (or dropped from the ring buffer) appear only in
    # the end-of-window segment state; treat that difference as a persistent baseline.
    baseline = max(0, end_alloc - net) if end_alloc else 0

    t0 = next((e["time_us"] for e in events if "time_us" in e), None)
    unit = "ms" if t0 is not None else "event"
    cur = pers = baseline
    points: list[tuple[float, int, int]] = []
    peak, peak_i, peak_t = baseline, -1, 0.0
    for i, e in enumerate(events):
        a = e.get("action")
        if a == "alloc":
            cur += e["size"]
            if i in persistent_idx:
                pers += e["size"]
        elif a in free_actions:
            cur -= e.get("size", 0)
        else:
            continue
        t = (e["time_us"] - t0) / 1e3 if unit == "ms" and "time_us" in e else float(i)
        points.append((t, cur, pers))
        if cur > peak:
            peak, peak_i, peak_t = cur, i, t

    # downsample, keeping the maximum of each bin so the peak survives
    step = max(1, math.ceil(len(points) / max_points))
    series = []
    for s in range(0, len(points), step):
        chunk = points[s:s + step]
        t, c, p = max(chunk, key=lambda x: x[1])
        series.append([round(t, 3), round(c / GB, 4), round(p / GB, 4)])

    # largest live allocations at the peak
    alive: dict[int, tuple[int, int]] = {}
    for i, e in enumerate(events[: peak_i + 1]):
        a = e.get("action")
        if a == "alloc":
            alive[e["addr"]] = (i, e["size"])
        elif a in free_actions:
            alive.pop(e.get("addr"), None)
    top = sorted(alive.values(), key=lambda x: -x[1])[:12]
    pers_at_peak = baseline + sum(sz for i, sz in alive.values() if i in persistent_idx)
    return {
        "device": device,
        "n_events": len(events),
        "time_unit": unit,
        "baseline_bytes": baseline,
        "peak_bytes": peak,
        "peak_t": peak_t,
        "persistent_at_peak_bytes": pers_at_peak,
        "transient_at_peak_bytes": peak - pers_at_peak,
        "persistent_end_bytes": pers,
        "end_allocated_bytes": end_alloc or cur,
        "series_fields": ["t", "allocated_gb", "persistent_gb"],
        "series": series,
        "top_at_peak": [{"size_mb": sz / 1e6, "persistent": i in persistent_idx, "where": _where(events[i].get("frames"))}
                        for i, sz in top],
    }


def write_outputs(snap: dict[str, Any], device: int, summary_path: Path, html_path: Path | None = None) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summarize(snap, device), indent=1))
    if html_path is not None:
        try:
            from torch.cuda import _memory_viz

            html_path.write_text(_memory_viz.trace_plot(snap, device=device))
        except Exception as err:  # noqa: BLE001 - the viewer is a convenience only
            print(f"[snapshot] HTML viewer not written: {err}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pickle")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    p = Path(args.pickle)
    with open(p, "rb") as f:
        snap = pickle.load(f)
    name = p.name.removesuffix(".snapshot.pickle")
    folder = p.parent.parent if p.parent.name == "raw" else p.parent
    out = folder / f"{name}.memtimeline.json"
    write_outputs(snap, args.device, out, p.with_name(f"{name}.memviz.html"))
    s = json.loads(out.read_text())
    print(f"-> {out}: peak {s['peak_bytes'] / GB:.2f} GB (persistent {s['persistent_at_peak_bytes'] / GB:.2f} GB, "
          f"transient {s['transient_at_peak_bytes'] / GB:.2f} GB)")


if __name__ == "__main__":
    main()
