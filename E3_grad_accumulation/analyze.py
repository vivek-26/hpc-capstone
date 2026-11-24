"""E3 analysis: what accumulation costs in memory, and what the micro-batch buys in throughput.

    uv run python E3_grad_accumulation/analyze.py

Outputs:
  plots/memory.png       peak memory vs micro-batch, with accumulation (global batch 24) and without
                         (global batch = micro-batch); dashed = memory-model prediction
  plots/throughput.png   tokens/s vs micro-batch, with and without accumulation
  results/summary.md            every sweep / control run
  results/accumulation_cost.md  same micro-batch with vs without accumulation: Δ peak, Δ tokens/s
  results/phases.md             first vs second micro-batch of a step (the second runs on top of
                                the first one's gradients), measured vs predicted
  results/correctness.md        k micro-batches vs one batch of k, with the run-to-run noise floor
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import analysis as A
from common import profile_report as R

EXP = Path(__file__).resolve().parent
GLOBAL_BATCH = 24
XS = [1, 2, 3, 4, 6]
OOM_AT_GB = 24.7  # allocated when runs ran out of memory on this 25.3 GB (23.5 GiB) card (E0, E2)
# variant -> (checkpointing, accumulation?)
SERIES = {
    "ckpt_full": ("full", True), "no_ckpt": ("none", True),
    "noacc_full": ("full", False), "noacc_none": ("none", False),
}
# Throughput predicted in README section 2 (before the run) from E2's step times:
# step = k * t_fb(mb) + (k - 1) * 13 ms (gradient add) + 81 ms (AdamW), k = 24 / mb
PRED_TPS = {("full", 1): 13200, ("full", 2): 14600, ("full", 3): 14900, ("full", 4): 15100, ("none", 1): 15900}
LABEL = {
    "ckpt_full": f"full ckpt, accumulation to {GLOBAL_BATCH}", "no_ckpt": f"no ckpt, accumulation to {GLOBAL_BATCH}",
    "noacc_full": "full ckpt, no accumulation", "noacc_none": "no ckpt, no accumulation",
}


def predicted(ck: str, accum: bool, mb: int) -> float:
    from common import memory_model
    from common.config import RunConfig

    cfg = RunConfig(model="pythia-1b", precision="bf16_amp", seq_len=2048, micro_batch=mb, checkpointing=ck,
                    global_batch_seqs=GLOBAL_BATCH if accum else None)
    return memory_model.predict(cfg, 1).peak / 1e9


def memory_plot(df, plt) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for v, (ck, accum) in SERIES.items():
        c = A.color_for(ck)
        s = df[df["variant"] == v].sort_values("micro_batch")
        if s.empty:
            continue
        style = {"linestyle": "-", "marker": "o"} if accum else {"linestyle": ":", "marker": "o",
                                                                  "markerfacecolor": "none"}
        okd = A.ok(s)
        ax.plot(okd["micro_batch"], okd["peak_alloc_gb"], color=c, label=LABEL[v], **style)
        xs = sorted(set(s["micro_batch"].dropna().astype(int)))  # this series' own micro-batches (incl. OOM)
        ax.plot(xs, [predicted(ck, accum, m) for m in xs], "--", color=c, linewidth=1.0, alpha=0.6)
        for _, r in s[s["status"] == "oom"].iterrows():
            ax.scatter([r["micro_batch"]], [OOM_AT_GB + 0.4], marker="x", color=c, s=55)
    xs_run = A.ok(df[df["variant"] == "ckpt_full_xs"])
    if not xs_run.empty:
        ax.scatter(xs_run["micro_batch"], xs_run["peak_alloc_gb"], marker="*", s=110, color=A.color_for("full"),
                   label="full ckpt, accumulation, expandable_segments", zorder=5)
        frag = df[(df["variant"] == "ckpt_full") & (df["status"] == "oom")
                  & df["micro_batch"].isin(xs_run["micro_batch"])]
        for _, r in frag.iterrows():  # default allocator OOMed, the same run fits with expandable_segments
            ax.annotate("default allocator: OOM\n(fragmentation); fits with\nexpandable_segments",
                        (r["micro_batch"], OOM_AT_GB + 0.4), xytext=(r["micro_batch"] + 0.25, 26.6), fontsize=7,
                        color=A.color_for("full"),
                        arrowprops={"arrowstyle": "-", "color": A.color_for("full"), "linewidth": 0.8})
    ax.axhline(OOM_AT_GB, color=A.INK_2, linestyle=":", linewidth=1)
    ax.text(max(XS), OOM_AT_GB - 0.15, f"OOM limit (~{OOM_AT_GB} GB allocated)", ha="right", va="top",
            fontsize=8, color=A.INK_2)
    ax.set_ylim(15, 28)
    ax.set_xticks(XS)
    ax.set_xlabel(f"micro-batch (sequences of 2048 tokens); accumulation steps = {GLOBAL_BATCH} / micro-batch")
    ax.set_ylabel("GB per GPU (peak allocated)")
    ax.set_title("Pythia-1B, BF16 AMP: peak memory with and without gradient accumulation\n"
                 "x = OOM, dashed = prediction (accumulation keeps 4 B/param of gradients alive)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    A.savefig(fig, EXP, "memory")


def throughput_plot(df, plt) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for v, (ck, accum) in SERIES.items():
        okd = A.ok(df[df["variant"] == v]).sort_values("micro_batch")
        if okd.empty:
            continue
        style = {"linestyle": "-", "marker": "o"} if accum else {"linestyle": ":", "marker": "o",
                                                                  "markerfacecolor": "none"}
        ax.plot(okd["micro_batch"], okd["tokens_per_s"], color=A.color_for(ck), label=LABEL[v], **style)
    xs_run = A.ok(df[df["variant"] == "ckpt_full_xs"])
    if not xs_run.empty:
        ax.scatter(xs_run["micro_batch"], xs_run["tokens_per_s"], marker="*", s=110, color=A.color_for("full"),
                   label="full ckpt, accumulation, expandable_segments", zorder=5)
    px = list(PRED_TPS)
    ax.scatter([m for _, m in px], [PRED_TPS[k] for k in px], marker="_", s=260, linewidths=2, color=A.PREDICTED,
               label="predicted before the run (with accumulation)", zorder=4)
    ax.set_xticks(XS)
    ax.set_xlabel("micro-batch (sequences of 2048 tokens)")
    ax.set_ylabel("tokens / s")
    ax.set_title("Throughput vs micro-batch: accumulation amortises the optimizer step; a larger\n"
                 "micro-batch cuts per-micro-batch fixed costs (weight casts, gradient adds), not GEMM time",
                 fontsize=10)
    ax.legend(fontsize=8)
    A.savefig(fig, EXP, "throughput")


def accumulation_cost(df) -> None:
    rows = []
    for ck, acc_v, no_v in (("full", "ckpt_full", "noacc_full"), ("none", "no_ckpt", "noacc_none")):
        acc = df[df["variant"] == acc_v].set_index("micro_batch")
        xs = A.ok(df[df["variant"] == acc_v.replace("ckpt_full", "ckpt_full_xs")]).set_index("micro_batch") \
            if acc_v == "ckpt_full" else acc.iloc[0:0]
        no = df[df["variant"] == no_v].set_index("micro_batch")
        for mb in sorted(set(acc.index) & set(no.index)):
            a, n = acc.loc[mb], no.loc[mb]
            alloc = "default"
            if a["status"] == "oom" and mb in xs.index:  # fragmentation: use the expandable_segments run
                a, alloc = xs.loc[mb], "expandable_segments"
            both_ok = a["status"] == "ok" and n["status"] == "ok"
            rows.append({
                "checkpointing": ck, "micro_batch": mb, "grad_accum": a["grad_accum"], "allocator": alloc,
                "status_accum": a["status"], "status_noacc": n["status"],
                "peak_noacc": n["peak_alloc_gb"], "peak_accum": a["peak_alloc_gb"],
                "d_peak": a["peak_alloc_gb"] - n["peak_alloc_gb"] if both_ok else None,
                "pred_d_peak": a["pred_peak_gb"] - n["pred_peak_gb"],
                "tps_noacc": n["tokens_per_s"], "tps_accum": a["tokens_per_s"],
                "d_tps_pct": 100 * (a["tokens_per_s"] / n["tokens_per_s"] - 1) if both_ok else None,
            })
    if not rows:
        return
    import pandas as pd
    A.write_table(pd.DataFrame(rows), EXP, "accumulation_cost",
                  ["checkpointing", "micro_batch", "grad_accum", "allocator", "status_noacc", "status_accum", "peak_noacc",
                   "peak_accum", "d_peak", "pred_d_peak", "tps_noacc", "tps_accum", "d_tps_pct"],
                  ["ckpt", "micro-batch", "accum (w/)", "allocator (w/)", "status w/o", "status w/", "peak GB w/o accum",
                   "peak GB w/ accum", "Δ peak GB", "pred Δ GB", "tokens/s w/o", "tokens/s w/", "Δ tokens/s %"],
                  title=f"E3: what accumulation costs at the same micro-batch (global batch {GLOBAL_BATCH} vs "
                        "micro-batch)")


def phases(df) -> None:
    """First micro-batch (no gradients yet) vs second (on top of the first one's gradients)."""
    acc = A.ok(df[df["variant"].isin(["ckpt_full", "no_ckpt", "ckpt_full_xs"])]).copy()
    acc = acc.dropna(subset=["fwd_accum_peak_gb"]) if "fwd_accum_peak_gb" in acc else acc.iloc[0:0]
    if acc.empty:
        return
    acc["d_fwd_start"] = acc["fwd_accum_start_gb"] - acc["fwd_start_gb"]
    # prediction: micro-batch 1 = same config without live gradients
    acc["pred_fwd_first"] = acc["pred_fwd_gb"] - acc["pred_grads_live_gb"]
    acc["pred_bwd_first"] = acc["pred_bwd_gb"] - acc["pred_grads_live_gb"]
    A.write_table(acc.sort_values(["variant", "micro_batch"]), EXP, "phases",
                  ["variant", "micro_batch", "fwd_start_gb", "fwd_accum_start_gb", "d_fwd_start", "pred_grads_live_gb",
                   "fwd_peak_gb", "pred_fwd_first", "fwd_accum_peak_gb", "pred_fwd_gb",
                   "bwd_peak_gb", "pred_bwd_first", "bwd_accum_peak_gb", "pred_bwd_gb", "opt_peak_gb", "pred_opt_step_gb"],
                  ["variant", "mb", "fwd start #1", "fwd start #2", "Δ start", "pred grads",
                   "fwd peak #1", "pred", "fwd peak #2", "pred", "bwd peak #1", "pred", "bwd peak #2", "pred",
                   "opt peak", "pred"],
                  title="E3: first vs second micro-batch of a step (GB). #2 runs on top of #1's gradients")


def main() -> None:
    R.all_reports(EXP)  # profiling evidence, memory timelines, nsys, long-run validation
    df = A.load_results(EXP)
    if df.empty:
        print("no results yet")
        return
    mpl = A.style()
    plt = mpl.pyplot
    sw = df[df["variant"].isin(list(SERIES) + ["ckpt_full_xs"])]
    if not sw.empty:
        memory_plot(sw, plt)
        throughput_plot(sw, plt)
        accumulation_cost(sw)
        phases(sw)
        A.write_table(
            sw.sort_values(["variant", "micro_batch"]), EXP, "summary",
            ["variant", "micro_batch", "grad_accum", "alloc_conf", "status", "peak_alloc_gb", "pred_peak_gb",
             "peak_reserved_gb", "median_s", "cv", "tokens_per_s", "mfu_datasheet", "hfu_datasheet", "usd_per_mtok"],
            ["variant", "micro-batch", "accum", "alloc conf", "status", "peak GB", "pred GB", "reserved GB",
             "step s", "CV", "tokens/s", "MFU", "HFU", "$ / M tokens"],
            title="E3: gradient accumulation, Pythia-1B BF16 AMP, seq 2048",
        )
    corr = df[df["name"].str.startswith("corr_") & (df["status"] == "ok")]
    if not corr.empty:
        cmp = A.loss_comparison(corr, "corr_mb8_ga1")
        if not cmp.empty:
            cmp["what"] = cmp["name"].map(
                lambda n: "reference" if n == "corr_mb8_ga1" else
                "noise floor (identical config, re-run)" if n.endswith("_repeat") else "accumulation")
            A.write_table(cmp, EXP, "correctness",
                          ["name", "what", "steps", "max_abs_loss_diff", "max_rel_gradnorm_diff"],
                          ["run", "what", "steps", "max abs Δloss vs 8×1", "max rel Δ grad-norm"],
                          title="E3 correctness: accumulation equals one large batch (compare with the noise floor)")


if __name__ == "__main__":
    main()
