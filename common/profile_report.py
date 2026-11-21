"""Plots and tables from the profiling evidence of one experiment (run on the Mac).

Every ``E*/analyze.py`` calls ``all_reports(EXP)``. Each part is skipped when its inputs are
missing, so this is safe to run at any stage:

* ``profile_report``        profiles/*_rank0.profile.json   (common/profile_analysis.py)
    plots/profile_categories.png  GPU ms per step by kernel category, per profiled run
    plots/profile_phases.png      GPU ms per step by phase (data / forward / backward / optimizer)
    plots/roofline_<run>.png      operator roofline against the pod's calibrated ceilings
    results/profile.md            summary incl. GPU idle and the data-loading check
    results/profile_ops.md        top operators per run with intensity, achieved TFLOP/s and GB/s
* ``memory_timeline_report`` profiles/*_rank0.memtimeline.json (common/snapshot_analysis.py)
    plots/memory_timeline_<run>.png, results/memory_timeline.md
* ``nsys_report``           profiles/nsys/*.csv (``nsys stats``, written by common/sweep.py)
    results/nsys.md               top kernels and NVTX ranges per run
* ``validation_report``     results/validation/*.json (long runs: short-run validity, GPU heating)
    plots/validation_<run>.png, results/validation.md
"""

from __future__ import annotations

import json
import statistics
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import analysis as A
from .profile_analysis import CATEGORIES, PHASES

CAT_COLORS = dict(zip(CATEGORIES, A.PALETTE + ["#4a4a46", "#b8b7b0", "#7a5c3e", "#d0cfc9"]))
PHASE_COLORS = {"data": A.PALETTE[3], "forward": A.PALETTE[0], "backward": A.PALETTE[1],
                "optimizer": A.PALETTE[2], "other": "#b8b7b0"}
IDLE_COLOR = "#e4e3df"


def _label(path: Path, suffix: str) -> str:
    return path.name.removesuffix(suffix).removesuffix("_rank0").removeprefix("prof_")


def _load(folder: Path, pattern: str) -> list[tuple[Path, dict]]:
    out = []
    for p in sorted(folder.glob(pattern)):
        try:
            out.append((p, json.loads(p.read_text())))
        except json.JSONDecodeError:
            print(f"warning: unreadable {p}")
    return out


def find_result(exp_dir: Path, name: str) -> dict | None:
    for p in sorted((exp_dir / "results").rglob(f"{name}.json")):
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            pass
    return None


# ----------------------------------------------------------------------------------------------
# torch.profiler summaries
# ----------------------------------------------------------------------------------------------
def _peak_key(dtype: str, meta: dict) -> str:
    if dtype in ("bf16", "fp16"):
        return dtype
    if dtype == "fp32":
        return "tf32" if meta.get("allow_tf32") else "fp32"
    prec = meta.get("precision", "bf16_amp")
    return "fp16" if prec == "fp16_amp" else ("fp32" if prec == "fp32" else "bf16")


def roof_ceilings(summary: dict) -> tuple[dict[str, float], float | None, str]:
    """(peak TFLOP/s per dtype, bandwidth GB/s, source label): calibrated first, else datasheet."""
    c = summary.get("ceilings") or {}
    for src in ("calibrated", "datasheet"):
        d = c.get(src) or {}
        if d.get("matmul_tflops") and d.get("hbm_gbps"):
            return dict(d["matmul_tflops"]), float(d["hbm_gbps"]), src
    return {}, None, "none"


def ops_table(summary: dict) -> pd.DataFrame:
    meta = summary.get("meta") or {}
    peaks, bw, _src = roof_ceilings(summary)
    rows = []
    for o in summary.get("ops", []):
        r = dict(o)
        if o.get("kind") in ("gemm", "attention"):  # older summaries took the first kernel's category
            r["category"] = o["kind"]
        ai = o.get("intensity")
        key = _peak_key(o.get("dtype", ""), meta)
        peak = peaks.get(key)
        if ai and peak and bw:
            roof = min(peak, ai * bw / 1e3)
            r["roof_tflops"] = roof
            r["pct_of_roof"] = 100 * o["achieved_tflops"] / roof if roof else None
            r["bound"] = "compute" if ai >= peak * 1e3 / bw else "memory"
        rows.append(r)
    return pd.DataFrame(rows)


def _stacked_barh(plt, labels: list[str], parts: list[tuple[str, list[float], str]], xlabel: str, title: str):
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(labels) + 1.8))
    left = np.zeros(len(labels))
    for name, vals, color in parts:
        v = np.nan_to_num(np.array(vals, dtype=float))
        if not v.any():
            continue
        ax.barh(labels, v, left=left, color=color, label=name, edgecolor=A.SURFACE, linewidth=1)
        left += v
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    return fig


def profile_report(exp_dir: Path, plt) -> None:
    files = _load(exp_dir / "profiles", "*_rank0.profile.json")
    if not files:
        return
    runs = [(_label(p, ".profile.json"), s) for p, s in files]
    labels = [r for r, _ in runs]
    has_idle = any(s.get("gpu_idle_ms_per_step") is not None for _, s in runs)
    unit = "GPU" if any(s.get("mode") == "gpu" for _, s in runs) else "CPU (local test)"

    parts = [(c, [s.get("categories_ms", {}).get(c, 0.0) for _, s in runs], CAT_COLORS[c]) for c in CATEGORIES]
    if has_idle:
        parts.append(("GPU idle", [s.get("gpu_idle_ms_per_step") or 0.0 for _, s in runs], IDLE_COLOR))
    A.savefig(_stacked_barh(plt, labels, parts, f"{unit} ms per step",
                            "Where the time goes: kernel categories (profiled steps)"), exp_dir, "profile_categories")

    phase_names = PHASES + ["other"]
    parts = [(ph, [s.get("phases_ms", {}).get(ph, 0.0) for _, s in runs], PHASE_COLORS[ph]) for ph in phase_names]
    if has_idle:
        parts.append(("GPU idle", [s.get("gpu_idle_ms_per_step") or 0.0 for _, s in runs], IDLE_COLOR))
    A.savefig(_stacked_barh(plt, labels, parts, f"{unit} ms per step",
                            "Where the time goes: training phases (kernels by launching phase)"),
              exp_dir, "profile_phases")

    rows = []
    for label, s in runs:
        cats = s.get("categories_ms") or {}
        d = s.get("data") or {}
        rows.append({
            "run": label, "step_ms": s.get("step_ms"), "device_ms": s.get("device_time_ms_per_step"),
            "busy_ms": s.get("gpu_busy_ms_per_step"),
            "idle_pct": 100 * s["gpu_idle_frac"] if s.get("gpu_idle_frac") is not None else None,
            "data_ms": d.get("ms_per_step"), "idle_in_data_ms": d.get("gpu_idle_during_data_ms_per_step"),
            "idle_in_data_pct": 100 * d["gpu_idle_during_data_frac_of_step"]
            if d.get("gpu_idle_during_data_frac_of_step") is not None else None,
            "top_category": max(cats, key=cats.get) if cats else None,
            "gemm_pct": 100 * cats.get("gemm", 0) / s["device_time_ms_per_step"] if s.get("device_time_ms_per_step") else None,
            "exposed_comm_pct": 100 * s["comm"]["exposed_comm_frac_of_step"]
            if (s.get("comm") or {}).get("exposed_comm_frac_of_step") is not None else None,
            "attributed_pct": 100 * s["attributed_frac"] if s.get("attributed_frac") is not None else None,
        })
    A.write_table(pd.DataFrame(rows), exp_dir, "profile",
                  ["run", "step_ms", "device_ms", "busy_ms", "idle_pct", "data_ms", "idle_in_data_ms",
                   "idle_in_data_pct", "top_category", "gemm_pct", "exposed_comm_pct", "attributed_pct"],
                  ["run", "step ms", "kernel ms", "GPU busy ms", "GPU idle %", "data ms", "GPU idle in data ms",
                   "idle in data % of step", "top category", "GEMM % of kernel time", "exposed comm %",
                   "kernel time attributed to ops %"],
                  title=f"{exp_dir.name}: profiled steps (data-loading check: 'GPU idle in data' should be ~0)")

    # phase x category table
    lines = [f"### {exp_dir.name}: kernel time by phase and category (ms per step)\n"]
    for label, s in runs:
        pc = s.get("phase_categories_ms") or {}
        df = pd.DataFrame(pc).reindex(CATEGORIES).fillna(0.0)
        df = df[[c for c in phase_names if c in df.columns]]
        df = df.loc[(df.sum(axis=1) > 0)]
        df.insert(0, "category", df.index)
        lines += [f"\n**{label}**\n", A.markdown_table(df, df.columns), ""]
    (exp_dir / "results" / "profile_phases.md").write_text("\n".join(lines) + "\n")

    # operator roofline: tables + one plot per run
    lines = [f"### {exp_dir.name}: top operators (operator roofline; bytes are compulsory traffic, a lower bound)\n"]
    for label, s in runs:
        t = ops_table(s)
        if t.empty:
            continue
        t["pct_time"] = 100 * t["frac_of_device_time"]
        t["gflop_per_call"] = t["flops_per_call"] / 1e9
        cols = ["op", "shapes", "dtype", "main_phase", "calls_per_step", "ms_per_step", "pct_time", "intensity",
                "achieved_tflops", "achieved_gbps", "pct_of_roof", "bound"]
        heads = ["op", "input shapes", "dtype", "phase", "calls/step", "ms/step", "% kernel time", "FLOP/byte",
                 "TFLOP/s", "GB/s", "% of roof", "bound"]
        present = [(c, h) for c, h in zip(cols, heads) if c in t.columns]
        _peaks, _bw, src = roof_ceilings(s)
        cover = 100 * (s.get("ops_coverage_frac") or 0)
        lines += [f"\n**{label}** (ceilings: {src}; {cover:.0f}% of kernel time shown)\n",
                  A.markdown_table(t.head(20), [c for c, _ in present], [h for _, h in present]), ""]
        _roofline_plot(plt, exp_dir, label, s, t)
    (exp_dir / "results" / "profile_ops.md").write_text("\n".join(lines) + "\n")
    print(f"  table {A.rel(exp_dir / 'results' / 'profile_ops.md')}")


def _roofline_plot(plt, exp_dir: Path, label: str, s: dict, t: pd.DataFrame) -> None:
    t = t.dropna(subset=["intensity", "achieved_tflops"])
    t = t[(t["intensity"] > 0) & (t["achieved_tflops"] > 0)]
    if t.empty:
        return
    peaks, bw, src = roof_ceilings(s)
    meta = s.get("meta") or {}
    fig, ax = plt.subplots(figsize=(8, 5))
    xs = np.logspace(np.log10(max(t["intensity"].min() / 3, 1e-2)), np.log10(max(t["intensity"].max() * 3, 1e3)), 200)
    if bw:
        keys = sorted({_peak_key(d, meta) for d in t["dtype"]} & set(peaks))
        for i, k in enumerate(keys):
            roof = np.minimum(peaks[k], xs * bw / 1e3)
            ax.plot(xs, roof, color=A.INK_2, linewidth=1.5, linestyle="-" if i == 0 else "--")
            ax.text(xs[-1], peaks[k] * 1.08, f"{k} peak {peaks[k]:.0f} TFLOP/s", ha="right", fontsize=8, color=A.INK_2)
        ax.text(xs[0] * 1.3, xs[0] * 1.3 * bw / 1e3 * 1.6, f"{bw:.0f} GB/s", rotation=0, fontsize=8, color=A.INK_2)
    total = t["ms_per_step"].sum()
    for cat, g in t.groupby("category"):
        ax.scatter(g["intensity"], g["achieved_tflops"], s=30 + 900 * g["ms_per_step"] / total,
                   color=CAT_COLORS.get(cat, A.PREDICTED), edgecolor=A.SURFACE, linewidth=1.2, alpha=0.9,
                   label=cat, zorder=3)
    for _, r in t.nlargest(6, "ms_per_step").iterrows():
        ax.annotate(r["op"].replace("aten::", "").replace("_scaled_dot_product_", "sdpa_")[:28],
                    (r["intensity"], r["achieved_tflops"]), textcoords="offset points", xytext=(5, 4), fontsize=7,
                    color=A.INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / byte, compulsory traffic)")
    ax.set_ylabel("achieved TFLOP/s")
    ax.set_title(f"Operator roofline: {label} (ceilings: {src}; marker area = time share)", fontsize=10)
    ax.text(0.01, 0.01, "Points above the bandwidth line: small tensors served from L2 cache (72 MB on an RTX 4090),\n"
            "faster than DRAM. Bytes = compulsory traffic (inputs read once, output written once).",
            transform=ax.transAxes, fontsize=7, color=A.INK_2, va="bottom")
    ax.legend(fontsize=8, loc="lower right")
    A.savefig(fig, exp_dir, f"roofline_{label}")


# ----------------------------------------------------------------------------------------------
# memory snapshot timelines
# ----------------------------------------------------------------------------------------------
def memory_timeline_report(exp_dir: Path, plt) -> None:
    files = _load(exp_dir / "profiles", "*_rank0.memtimeline.json")
    if not files:
        return
    rows, lines = [], [f"### {exp_dir.name}: largest live allocations at the memory peak\n"]
    for p, m in files:
        name = p.name.removesuffix(".memtimeline.json").removesuffix("_rank0")
        series = np.array(m.get("series") or [], dtype=float)
        if series.size == 0:
            continue
        res = find_result(exp_dir, name) or {}
        state = res.get("model_state_bytes") or {}
        w_opt = ((state.get("params") or {}).get("cuda", 0) + (state.get("optimizer") or {}).get("cuda", 0)) / 1e9
        grads = (state.get("grads") or {}).get("cuda", 0) / 1e9
        fig, ax = plt.subplots(figsize=(9, 4))
        t, alloc, pers = series[:, 0], series[:, 1], series[:, 2]
        ax.fill_between(t, 0, pers, color=A.PALETTE[0], alpha=0.85, step="post",
                        label="persistent (weights + optimizer state)")
        ax.fill_between(t, pers, alloc, color=A.PALETTE[1], alpha=0.75, step="post",
                        label="transient (activations, gradients, temporaries)")
        if w_opt:
            ax.axhline(w_opt, color=A.INK, linestyle="--", linewidth=1)
            ax.text(t[0], w_opt * 1.01, f"measured weights + optimizer {w_opt:.2f} GB", fontsize=8, va="bottom")
        ax.axhline(m["peak_bytes"] / 1e9, color=A.INK_2, linestyle=":", linewidth=1)
        ax.text(t[-1], m["peak_bytes"] / 1e9 * 1.01, f"peak {m['peak_bytes'] / 1e9:.2f} GB", ha="right", fontsize=8,
                va="bottom")
        ax.set_xlabel("time (ms)" if m.get("time_unit") == "ms" else "allocator event #")
        ax.set_ylabel("GB allocated")
        ax.set_title(f"CUDA memory over the first steps: {name}")
        ax.legend(fontsize=8, loc="upper left")
        A.savefig(fig, exp_dir, f"memory_timeline_{name}")
        rows.append({"run": name, "peak_gb": m["peak_bytes"] / 1e9,
                     "persistent_gb": m["persistent_at_peak_bytes"] / 1e9,
                     "transient_gb": m["transient_at_peak_bytes"] / 1e9, "weights_opt_gb": w_opt or None,
                     "grads_gb": grads or None, "baseline_gb": m.get("baseline_bytes", 0) / 1e9})
        top = pd.DataFrame(m.get("top_at_peak") or [])
        if not top.empty:
            lines += [f"\n**{name}**\n", A.markdown_table(top, ["size_mb", "persistent", "where"],
                                                         ["MB", "persistent", "allocated at"]), ""]
    if rows:
        A.write_table(pd.DataFrame(rows), exp_dir, "memory_timeline",
                      ["run", "peak_gb", "persistent_gb", "transient_gb", "weights_opt_gb", "grads_gb", "baseline_gb"],
                      ["run", "peak GB", "persistent at peak GB", "transient at peak GB",
                       "measured weights + optimizer GB", "measured grads GB", "unrecorded baseline GB"],
                      title=f"{exp_dir.name}: memory snapshot summary")
        with open(exp_dir / "results" / "memory_timeline.md", "a") as f:
            f.write("\n" + "\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------------------
# nsys stats CSVs
# ----------------------------------------------------------------------------------------------
def _col(df: pd.DataFrame, *keys: str) -> str | None:
    for k in keys:
        for c in df.columns:
            if k.lower() in str(c).lower():
                return c
    return None


def nsys_report(exp_dir: Path) -> None:
    folder = exp_dir / "profiles" / "nsys"
    kern = sorted(folder.glob("*_cuda_gpu_kern_sum.csv"))
    if not kern:
        return
    lines = [f"### {exp_dir.name}: Nsight Systems summaries (`nsys stats`, measured steps only)\n"]
    for k in kern:
        run = k.name.removesuffix("_cuda_gpu_kern_sum.csv")
        try:
            df = pd.read_csv(k)
        except (pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        tot, inst, avg, name, pct = (_col(df, "Total Time"), _col(df, "Instances"), _col(df, "Avg"),
                                     _col(df, "Name"), _col(df, "Time (%)", "Time"))
        if not (tot and name):
            continue
        df = df.sort_values(tot, ascending=False).head(15).copy()
        df["total_ms"] = df[tot] / 1e6
        df["avg_us"] = df[avg] / 1e3 if avg else None
        df["kernel"] = df[name].astype(str).str.slice(0, 90)
        lines += [f"\n**{run}: top kernels**\n",
                  A.markdown_table(df, [pct, "total_ms", inst, "avg_us", "kernel"],
                                   ["% GPU time", "total ms", "instances", "avg µs", "kernel"]), ""]
        nv = folder / f"{run}_nvtx_sum.csv"
        if nv.exists():
            try:
                n = pd.read_csv(nv)
            except (pd.errors.ParserError, pd.errors.EmptyDataError):
                n = pd.DataFrame()
            rng, ntot, ninst, navg = _col(n, "Range"), _col(n, "Total Time"), _col(n, "Instances"), _col(n, "Avg")
            if rng and ntot:
                n = n.sort_values(ntot, ascending=False).copy()
                n["total_ms"] = n[ntot] / 1e6
                n["avg_ms"] = n[navg] / 1e6 if navg else None
                lines += [f"\n**{run}: NVTX ranges (CPU-side duration)**\n",
                          A.markdown_table(n, [rng, ninst, "avg_ms", "total_ms"],
                                           ["range", "instances", "avg ms", "total ms"]), ""]
    out = exp_dir / "results" / "nsys.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"  table {A.rel(out)}")


# ----------------------------------------------------------------------------------------------
# long-run validation (short-run validity, GPU heating)
# ----------------------------------------------------------------------------------------------
def _median(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def _pct(a: float | None, b: float | None) -> float | None:
    return 100 * (a / b - 1) if a is not None and b else None


def _short_runs(exp_dir: Path, name: str) -> list[dict]:
    out = []
    for p in sorted((exp_dir / "results").glob("*.json")):
        stem = p.stem
        if stem == name or (stem.startswith(name + "_r") and stem[len(name) + 2:].isdigit()):
            r = json.loads(p.read_text())
            if r.get("status") == "ok":
                out.append(r)
    return out


def validation_rows(exp_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for p, r in _load(exp_dir / "results" / "validation", "*.json"):
        if r.get("status") != "ok":
            rows.append({"run": p.stem, "status": r.get("status")})
            continue
        st = r.get("step_times_s") or []
        ref_name = A._get(r, "config.tags.compare_to")
        short = _short_runs(exp_dir, ref_name) if ref_name else []
        short_med = _median([A._get(s, "timing.median_s") for s in short if A._get(s, "timing.median_s")])
        short_peak = _median([A._get(s, "memory.peak_allocated_gb") for s in short
                              if A._get(s, "memory.peak_allocated_gb") is not None])
        tel = r.get("gpu_telemetry") or {}
        series = np.array([x for x in tel.get("series") or [] if x[1] is not None], dtype=float) \
            if tel.get("series") else np.empty((0, 5))
        meas = series[series[:, 0] >= 0] if series.size else series
        clk_first = float(np.median(meas[meas[:, 0] <= 30, 1])) if meas.size and (meas[:, 0] <= 30).any() else None
        clk_last = float(np.median(meas[meas[:, 0] >= meas[:, 0].max() - 30, 1])) if meas.size else None
        long_med = _median(st)
        first100, last100 = _median(st[:100]), _median(st[-100:])
        row = {
            "run": p.stem, "status": "ok", "compare_to": ref_name, "n_short_runs": len(short),
            "steps": len(st), "duration_s": sum(st),
            "short_median_s": short_med, "long_first30_median_s": _median(st[:30]), "long_median_s": long_med,
            "long_vs_short_pct": _pct(long_med, short_med), "drift_pct": _pct(last100, first100),
            "short_peak_gb": short_peak, "long_peak_gb": A._get(r, "memory.peak_allocated_gb"),
            "clock_first30s_mhz": clk_first, "clock_last30s_mhz": clk_last,
            "clock_change_pct": _pct(clk_last, clk_first),
            "temp_max_c": A._get(tel, "measure.temperature_c.max"),
            "throttle": ",".join(A._get(tel, "measure.throttle_reasons") or []) or None,
        }
        ok_time = all(v is not None and abs(v) <= 2.0 for v in (row["long_vs_short_pct"], row["drift_pct"]))
        ok_mem = (row["short_peak_gb"] is None or row["long_peak_gb"] is None
                  or abs(row["long_peak_gb"] - row["short_peak_gb"]) <= max(0.05, 0.01 * row["short_peak_gb"]))
        row["verdict"] = "short runs OK" if ok_time and ok_mem else "CHECK"
        row["_steps"], row["_series"], row["_short_iqr"] = st, series, _median(
            [A._get(s, "timing.iqr_s") for s in short if A._get(s, "timing.iqr_s") is not None])
        rows.append(row)
    return rows


def validation_report(exp_dir: Path, plt) -> None:
    rows = validation_rows(exp_dir)
    if not rows:
        return
    for row in rows:
        st = row.get("_steps")
        if not st:
            continue
        series = row["_series"]
        n_panels = 3 if series.size else 1
        fig, axes = plt.subplots(n_panels, 1, figsize=(9, 2.4 * n_panels + 0.6), sharex=True, squeeze=False)
        axes = axes[:, 0]
        t = np.cumsum(st)
        ms = np.array(st) * 1e3
        roll = pd.Series(ms).rolling(25, min_periods=1, center=True).median()
        axes[0].plot(t, ms, color=A.PALETTE[0], alpha=0.25, linewidth=0.8, label="step time")
        axes[0].plot(t, roll, color=A.PALETTE[0], linewidth=2, label="rolling median (25 steps)")
        if row["short_median_s"]:
            sm = row["short_median_s"] * 1e3
            axes[0].axhline(sm, color=A.INK, linestyle="--", linewidth=1, label="short-run median")
            if row["_short_iqr"]:
                half = row["_short_iqr"] * 1e3 / 2
                axes[0].axhspan(sm - half, sm + half, color=A.PREDICTED, alpha=0.25, label="short-run IQR")
        axes[0].set_ylabel("step ms")
        axes[0].legend(fontsize=8, ncol=2)
        if series.size:
            axes[1].plot(series[:, 0], series[:, 1], color=A.PALETTE[2])
            axes[1].set_ylabel("SM clock MHz")
            axes[2].plot(series[:, 0], series[:, 2], color=A.PALETTE[7])
            axes[2].set_ylabel("GPU °C")
        axes[-1].set_xlabel("seconds since the first measured step")
        title = f"Long-run validation: {row['run']} vs {row['compare_to']} ({row['verdict']})"
        axes[0].set_title(title)
        A.savefig(fig, exp_dir, f"validation_{row['run']}")
    A.write_table(pd.DataFrame(rows), exp_dir, "validation",
                  ["run", "compare_to", "n_short_runs", "steps", "duration_s", "short_median_s",
                   "long_first30_median_s", "long_median_s", "long_vs_short_pct", "drift_pct", "short_peak_gb",
                   "long_peak_gb", "clock_first30s_mhz", "clock_last30s_mhz", "clock_change_pct", "temp_max_c",
                   "throttle", "verdict"],
                  ["long run", "short run", "# short runs", "steps", "seconds", "short median s",
                   "long: first 30 steps s", "long median s", "long vs short %", "drift (last vs first 100) %",
                   "short peak GB", "long peak GB", "clock first 30 s MHz", "clock last 30 s MHz", "clock change %",
                   "max °C", "throttle reasons", "verdict"],
                  title=f"{exp_dir.name}: do short runs give the right answer? (pass = within 2%)")


# ----------------------------------------------------------------------------------------------
def all_reports(exp_dir: str | Path) -> None:
    exp_dir = Path(exp_dir)
    (exp_dir / "results").mkdir(parents=True, exist_ok=True)
    mpl = A.style()
    plt = mpl.pyplot
    for fn in (lambda: profile_report(exp_dir, plt), lambda: memory_timeline_report(exp_dir, plt),
               lambda: nsys_report(exp_dir), lambda: validation_report(exp_dir, plt)):
        try:
            fn()
        except Exception:  # noqa: BLE001 - one bad evidence file must not stop the experiment's analysis
            traceback.print_exc()
        plt.close("all")
