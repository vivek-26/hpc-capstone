"""E0 analysis: where does memory go in the naive FP32 baseline, and where is the OOM wall?

    uv run python E0_baseline/analyze.py

Outputs:
  plots/memory_breakdown.png  measured state (params / grads / optimizer) + activations & other,
                              next to the analytical prediction, per model size
  plots/phase_memory.png      allocated memory at the start and peak of forward / backward / optimizer
  results/summary.md          table incl. OOM status, step time, MFU, $ per million tokens, clocks
  + profiling evidence (common/profile_report.py): memory timeline of one step, profiler breakdown
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import analysis as A
from common import profile_report as R

EXP = Path(__file__).resolve().parent


def main() -> None:
    R.all_reports(EXP)  # profiling evidence, memory timelines, nsys, long-run validation
    df = A.load_results(EXP)
    if df.empty:
        print("no results yet")
        return
    df = df[df["name"].str.startswith("pythia")]
    df = df.set_index("model").loc[A.model_order(df["model"])].reset_index()
    mpl = A.style()
    plt = mpl.pyplot

    # ---------------- memory breakdown: measured vs predicted -----------------------------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(df))
    w = 0.38
    parts = [("params_gb", "weights"), ("grads_gb", "gradients"), ("optim_gb", "optimizer state")]
    bottom = np.zeros(len(df))
    for i, (col, label) in enumerate(parts):
        vals = df[col].fillna(0).to_numpy()
        ax.bar(x - w / 2, vals, w, bottom=bottom, color=A.PALETTE[i], label=label,
               edgecolor=A.SURFACE, linewidth=1.5)
        bottom += vals
    oom = (df["status"] == "oom").to_numpy()
    other = (df["peak_alloc_gb"].fillna(0) - bottom).clip(lower=0).to_numpy()
    ax.bar((x - w / 2)[~oom], other[~oom], w, bottom=bottom[~oom], color=A.PALETTE[3],
           label="activations + transients", edgecolor=A.SURFACE, linewidth=1.5)
    if oom.any():  # an OOM run has no state breakdown: show only what was allocated when it failed
        ax.bar((x - w / 2)[oom], df["peak_alloc_gb"].fillna(0).to_numpy()[oom], w, color=A.SURFACE,
               edgecolor=A.INK_2, hatch="///", linewidth=1, label="allocated when it ran out of memory")
    ax.bar(x + w / 2, df["pred_peak_gb"], w, color=A.PREDICTED, label="predicted peak (§5)",
           edgecolor=A.SURFACE, linewidth=1.5)
    ax.axhline(24, color=A.INK_2, linestyle="--", linewidth=1)
    ax.text(len(df) - 0.5, 24.3, "24 GB (RTX 4090)", ha="right", va="bottom", fontsize=8, color=A.INK_2)
    for i, r in df.iterrows():
        if r["status"] == "oom":
            ax.text(i - w / 2, 1, "OOM", ha="center", va="bottom", fontsize=9, color=A.INK, rotation=90)
    ax.set_xticks(x, [f"{m}\n{p:.2f}B" if p else m for m, p in zip(df["model"], df["params_b"])])
    ax.set_ylabel("GB per GPU (peak allocated)")
    ax.set_title("FP32 + AdamW baseline: measured memory vs prediction")
    ax.legend(ncol=2, loc="upper left")
    A.savefig(fig, EXP, "memory_breakdown")

    # ---------------- per-phase memory -------------------------------------------------------
    ok = A.ok(df)
    if not ok.empty and ok["fwd_peak_gb"].notna().any():
        fig, ax = plt.subplots(figsize=(8, 4))
        cols = [("fwd_start_gb", "before forward"), ("fwd_peak_gb", "forward peak"),
                ("bwd_peak_gb", "backward peak"), ("opt_peak_gb", "optimizer peak")]
        xx = np.arange(len(ok))
        for i, (c, label) in enumerate(cols):
            ax.bar(xx + (i - 1.5) * 0.2, ok[c], 0.2, color=A.PALETTE[i], label=label,
                   edgecolor=A.SURFACE, linewidth=1)
        ax.scatter(xx + 1.5 * 0.2, ok["pred_opt_step_gb"], marker="_", s=220, color=A.INK, zorder=3,
                   label="predicted optimizer-step peak")
        ax.set_xticks(xx, ok["model"])
        ax.set_ylabel("GB allocated")
        ax.set_title("Memory by training phase (first measured step)")
        ax.legend(ncol=2)
        A.savefig(fig, EXP, "phase_memory")

    A.write_table(
        df, EXP, "summary",
        ["model", "params_b", "status", "peak_alloc_gb", "pred_peak_gb", "opt_peak_gb", "pred_opt_step_gb",
         "params_gb", "grads_gb", "optim_gb",
         "median_s", "cv", "tokens_per_s", "mfu_datasheet", "mfu_calibrated", "usd_per_mtok", "sm_clock_median_mhz",
         "temp_max_c"],
        ["model", "params (B)", "status", "peak alloc GB", "predicted GB", "optimizer-step peak GB",
         "predicted optimizer-step GB", "weights GB", "grads GB",
         "optimizer GB", "step s (median)", "CV", "tokens/s", "MFU (datasheet)", "MFU (calibrated)", "$ / M tokens",
         "SM clock MHz", "max °C"],
        title="E0: FP32 baseline, seq 2048, micro-batch 1",
    )


if __name__ == "__main__":
    main()
