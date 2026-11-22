"""E1 analysis: what does each precision mode save, what does it cost, and is it correct?

    uv run python E1_precision/analyze.py

Outputs:
  plots/peak_memory.png     peak allocated memory per mode (bars) with the prediction (grey tick)
  plots/model_state.png     measured weights / grads / optimizer bytes per mode
  plots/throughput.png      tokens/s per mode
  plots/correctness.png     |loss - FP32 loss| per step (200-step runs)
  plots/drift.png           loss curves over 1,000 steps
  results/summary.md, results/correctness.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import analysis as A
from common import profile_report as R

EXP = Path(__file__).resolve().parent
MODES = ["fp32", "fp32_tf32", "fp16_amp", "bf16_amp", "bf16_master", "bf16_pure"]
COLOR_KEY = {"fp32_tf32": "fp32"}


def grouped_bars(plt, df, value: str, ylabel: str, title: str, pred: str | None = None):
    models = A.model_order(df["model"])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.8 / len(MODES)
    for i, mode in enumerate(MODES):
        sub = df[df["variant"] == mode].set_index("model")
        xs = np.arange(len(models)) + (i - (len(MODES) - 1) / 2) * w
        vals = [sub[value].get(m, np.nan) if m in sub.index else np.nan for m in models]
        color = A.color_for(COLOR_KEY.get(mode, mode))
        hatch = "//" if mode == "fp32_tf32" else None
        ax.bar(xs, vals, w, color=color, label=mode, hatch=hatch, edgecolor=A.SURFACE, linewidth=1)
        if pred:
            pv = [sub[pred].get(m, np.nan) if m in sub.index else np.nan for m in models]
            ax.scatter(xs, pv, marker="_", s=180, color=A.INK_2, zorder=3,
                       label="predicted" if i == 0 else None)
        for x, m in zip(xs, models):
            if m in sub.index and sub.loc[m, "status"] == "oom":
                ax.text(x, 0.5, "OOM", rotation=90, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(models)), models)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(ncol=4, fontsize=8)
    return fig


def main() -> None:
    R.all_reports(EXP)  # profiling evidence, memory timelines, nsys, long-run validation
    df = A.load_results(EXP)
    if df.empty:
        print("no results yet")
        return
    mpl = A.style()
    plt = mpl.pyplot

    ms = df[df["variant"].isin(MODES)].copy()
    if not ms.empty:
        A.savefig(grouped_bars(plt, ms, "peak_alloc_gb", "GB per GPU (peak allocated)",
                               "Peak memory by precision mode (seq 2048, micro-batch 1)", "pred_peak_gb"),
                  EXP, "peak_memory")
        ms["state_gb"] = ms[["params_gb", "grads_gb", "optim_gb"]].sum(axis=1, min_count=1)
        A.savefig(grouped_bars(plt, ms, "state_gb", "GB (weights + grads + optimizer)",
                               "Model state by precision mode: AMP does not shrink it", "pred_persistent_gb"),
                  EXP, "model_state")
        A.savefig(grouped_bars(plt, A.ok(ms), "tokens_per_s", "tokens / s",
                               "Throughput by precision mode"), EXP, "throughput")
        ms = A.add_tradeoff(ms, "fp32", ["model"])
        A.write_table(
            ms.sort_values(["model", "variant"]), EXP, "summary",
            ["model", "variant", "status", "peak_alloc_gb", "pred_peak_gb", "params_gb", "grads_gb", "optim_gb",
             "median_s", "cv", "tokens_per_s", "mfu_datasheet", "mfu_calibrated", "mem_saved_gb", "tput_change_pct",
             "tradeoff", "usd_per_mtok"],
            ["model", "mode", "status", "peak GB", "pred GB", "weights GB", "grads GB", "optim GB",
             "step s", "CV", "tokens/s", "MFU (datasheet)", "MFU (calibrated)", "GB saved vs FP32",
             "throughput Δ % vs FP32", "trade-off", "$ / M tokens"],
            title="E1: precision modes",
        )

    for prefix, ref, fname, title in (("corr_", "corr_fp32", "correctness", "200 steps"),
                                      ("drift_", "drift_fp32", "drift", "1,000 steps")):
        sub = df[df["name"].str.startswith(prefix) & (df["status"] == "ok")]
        if sub.empty:
            continue
        cmp = A.loss_comparison(sub, ref)
        A.write_table(cmp, EXP, fname, ["name", "steps", "max_abs_loss_diff", "max_rel_gradnorm_diff", "final_loss"],
                      ["run", "steps", "max abs Δloss vs FP32", "max rel Δ grad-norm", "final loss"],
                      title=f"E1 correctness vs FP32 ({title})")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
        ref_l = sub[sub["name"] == ref]["losses"].iloc[0] if (sub["name"] == ref).any() else None
        for _, r in sub.iterrows():
            mode = r["name"].removeprefix(prefix)
            c = A.color_for(mode)
            ax1.plot(r["losses"], color=c, label=mode, linewidth=1.5)
            if ref_l is not None and r["name"] != ref:
                n = min(len(ref_l), len(r["losses"]))
                ax2.plot(np.abs(np.array(r["losses"][:n]) - np.array(ref_l[:n])), color=c, label=mode,
                         linewidth=1.5)
        ax1.set_ylabel("training loss")
        ax1.set_title(f"Loss by precision mode ({title}, identical batches)")
        ax1.legend(ncol=3)
        ax2.set_ylabel("|loss − FP32 loss|")
        ax2.set_yscale("log")
        ax2.set_xlabel("step")
        A.savefig(fig, EXP, fname)


if __name__ == "__main__":
    main()
