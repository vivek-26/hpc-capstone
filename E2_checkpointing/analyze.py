"""E2 analysis: memory bought by recomputation, and its throughput price.

    uv run python E2_checkpointing/analyze.py

Outputs:
  plots/memory_vs_batch.png     peak memory vs micro-batch per variant (measured solid, predicted dashed)
  plots/slowdown.png            step time relative to no checkpointing (micro-batch 1)
  plots/mfu_hfu.png             MFU vs HFU per variant: recomputation shows up as HFU > MFU
  plots/max_batch.png           largest micro-batch that fits, and tokens/s at that batch
  results/summary.md, results/max_batch.md, results/correctness.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import analysis as A
from common import profile_report as R

EXP = Path(__file__).resolve().parent
VARIANTS = ["none", "attn", "every4", "every2", "full"]
ORDER = VARIANTS  # colour follows the variant


CKPT = {"none": {"checkpointing": "none"}, "attn": {"checkpointing": "attn"},
        "every4": {"checkpointing": "every_k", "ckpt_every": 4},
        "every2": {"checkpointing": "every_k", "ckpt_every": 2}, "full": {"checkpointing": "full"}}
OOM_AT_GB = 24.7  # allocated when E0's 1.4B run ran out of memory on this 25.3 GB (23.5 GiB) card


def load_extra() -> list[dict]:
    """Extra runs outside the sweep (results/extra/), allocator checks:
    * frag_every{4,2}_mb3_expandable (E2 pod): meant to use expandable_segments, but set
      PYTORCH_ALLOC_CONF, which torch 2.9.1 ignores for it (found in the E3 session): default-allocator re-runs;
    * frag_every4_mb3_default / _xs, frag_every2_mb4_xs (E3 pod): default allocator vs
      expandable_segments applied and verified by the harness (``allocator`` in each result).
    ``invalid_alloc_conf/`` holds a duplicate no-op run and is not read."""
    import json
    return [json.loads(p.read_text()) for p in sorted((EXP / "results" / "extra").glob("*.json"))]


def memory_vs_batch(df, plt) -> None:
    """Peak memory vs micro-batch per variant: 30-step runs (sweep + max-batch benchmarks) solid,
    2-step search probes hollow, first OOM as x; dashed = memory-model prediction."""
    from common import memory_model
    from common.config import RunConfig
    from common.model import count_params

    probes = A.load_results(EXP, probes=True)
    pc = count_params("pythia-1b")
    xs = [1, 2, 3, 4, 6, 8]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for k, v in enumerate(VARIANTS):
        c = A.color_for(v, ORDER)
        dx = (k - 2) * 0.06  # small horizontal offset so overlapping markers stay visible
        pred = [memory_model.predict(RunConfig(model="pythia-1b", precision="bf16_amp", seq_len=2048,
                                               micro_batch=m, **CKPT[v]), 1, pc).peak / 1e9 for m in xs]
        ax.plot(xs, pred, "--", color=c, linewidth=1.1, alpha=0.75)
        runs = df[(df["variant"].isin([v, f"max_{v}"])) & ~df["name"].str.startswith("corr_")]
        okr = A.ok(runs).sort_values("micro_batch").drop_duplicates("micro_batch")
        ax.plot(okr["micro_batch"] + dx, okr["peak_alloc_gb"], "-o", color=c, label=v, markersize=6)
        pr = probes[probes["variant"] == f"max_{v}"] if not probes.empty else probes
        if not pr.empty:
            pok = A.ok(pr)
            pok = pok[~pok["micro_batch"].isin(okr["micro_batch"])]
            ax.scatter(pok["micro_batch"] + dx, pok["peak_alloc_gb"], facecolors="none", edgecolors=c, s=40)
        ooms = list(runs[(runs["status"] == "oom") & ~runs["name"].str.endswith("__max")]["micro_batch"])
        frag = runs[(runs["status"] == "oom") & runs["name"].str.endswith("__max")]
        for _, r in frag.iterrows():  # probe fit, 40-step benchmark did not: allocator fragmentation
            ax.annotate("fits 2 steps,\nOOM at step 3\n(fragmentation)", (r["micro_batch"] + dx, 23.3),
                        xytext=(r["micro_batch"] - 0.95, 23.9), fontsize=7, color=c,
                        arrowprops={"arrowstyle": "-", "color": c, "linewidth": 0.8})
        if not pr.empty:
            ooms += list(pr[pr["status"] == "oom"]["micro_batch"])
        if ooms:
            m0 = min(ooms)
            ax.scatter([m0 + dx], [OOM_AT_GB + 0.4], marker="x", color=c, s=55)
            if pred[xs.index(m0)] < OOM_AT_GB:  # predicted to fit, yet out of memory
                ax.annotate("predicted to fit (23.75 GB); OOM\neven with expandable_segments\n(peak ≥ 23.91 GB)",
                            (m0 + dx, OOM_AT_GB + 0.4), xytext=(m0 + 0.3, 26.2), fontsize=7, color=c,
                            arrowprops={"arrowstyle": "-", "color": c, "linewidth": 0.8})
    ax.axhline(OOM_AT_GB, color=A.INK_2, linestyle=":", linewidth=1)
    ax.text(8, OOM_AT_GB - 0.15, "OOM limit (~24.7 GB allocated)", ha="right", va="top", fontsize=8, color=A.INK_2)
    ax.set_ylim(19.5, 30)
    ax.set_xticks(xs)
    ax.set_xlabel("micro-batch (sequences of 2048 tokens)")
    ax.set_ylabel("GB per GPU (peak allocated)")
    ax.set_title("Pythia-1B, BF16 AMP: peak memory vs micro-batch\n"
                 "solid = 30-step runs, hollow = 2-step probes, x = first OOM, dashed = prediction", fontsize=10)
    ax.legend(ncol=5, loc="upper left", fontsize=8)
    A.savefig(fig, EXP, "memory_vs_batch")


def main() -> None:
    R.all_reports(EXP)  # profiling evidence, memory timelines, nsys, long-run validation
    df = A.load_results(EXP)
    if df.empty:
        print("no results yet")
        return
    mpl = A.style()
    plt = mpl.pyplot
    sw = df[df["variant"].isin(VARIANTS) & ~df["name"].str.startswith(("corr_", "max_"))]

    if not sw.empty:
        memory_vs_batch(df, plt)

        mb1 = A.ok(sw[sw["micro_batch"] == 1]).set_index("variant").reindex(VARIANTS).dropna(subset=["median_s"])
        if "none" in mb1.index:
            base = mb1.loc["none", "median_s"]
            fig, ax = plt.subplots(figsize=(7, 3.8))
            rel = mb1["median_s"] / base
            ax.bar(mb1.index, rel, color=[A.color_for(v, ORDER) for v in mb1.index], edgecolor=A.SURFACE)
            for i, (v, val) in enumerate(rel.items()):
                ax.text(i, val + 0.01, f"{val:.2f}×", ha="center", va="bottom", fontsize=9)
            ax.axhline(1.0, color=A.INK_2, linewidth=1)
            ax.set_ylabel("step time / no checkpointing")
            ax.set_title("Recomputation cost (micro-batch 1)")
            A.savefig(fig, EXP, "slowdown")

            fig, ax = plt.subplots(figsize=(7, 3.8))
            x = np.arange(len(mb1))
            ax.bar(x - 0.2, mb1["mfu_datasheet"], 0.4, color=A.PALETTE[0], label="MFU (6N)", edgecolor=A.SURFACE)
            ax.bar(x + 0.2, mb1["hfu_datasheet"], 0.4, color=A.PALETTE[1], label="HFU (incl. recompute)",
                   edgecolor=A.SURFACE)
            ax.set_xticks(x, mb1.index)
            ax.set_ylabel("fraction of datasheet peak")
            ax.set_title("MFU vs HFU: recomputed FLOPs are work the model did not need")
            ax.legend()
            A.savefig(fig, EXP, "mfu_hfu")

        sw = A.add_tradeoff(sw, "none", ["micro_batch"])
        A.write_table(
            sw.sort_values(["variant", "micro_batch"]), EXP, "summary",
            ["variant", "micro_batch", "status", "peak_alloc_gb", "pred_peak_gb", "pred_activations_gb",
             "median_s", "cv", "tokens_per_s", "mfu_datasheet", "hfu_datasheet", "mem_saved_gb", "tput_change_pct",
             "gb_per_pct_lost", "usd_per_mtok"],
            ["variant", "micro-batch", "status", "peak GB", "pred GB", "pred activations GB", "step s", "CV",
             "tokens/s", "MFU", "HFU", "GB saved vs none", "throughput Δ %", "GB saved per % throughput lost",
             "$ / M tokens"],
            title="E2: activation checkpointing, Pythia-1B BF16 AMP",
        )

    searches = A.load_searches(EXP)
    if not searches.empty:
        best = df[df["name"].str.endswith("__max")].copy()
        best["variant"] = best["variant"].str.removeprefix("max_")
        searches["variant"] = searches["variant"].str.removeprefix("max_")
        merged = searches.merge(best[["variant", "tokens_per_s", "peak_alloc_gb", "mfu_datasheet"]],
                                on="variant", how="left")
        merged = merged.set_index("variant").reindex([v for v in VARIANTS if v in set(merged["variant"])]).reset_index()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
        cols = [A.color_for(v, ORDER) for v in merged["variant"]]
        ax1.bar(merged["variant"], merged["max_fit"], color=cols, edgecolor=A.SURFACE)
        ax1.set_title("Largest micro-batch on 24 GB")
        ax1.set_ylabel("micro-batch")
        ax2.bar(merged["variant"], merged["tokens_per_s"].fillna(0), color=cols, edgecolor=A.SURFACE)
        for x in load_extra():  # a probe that fit but whose 40-step benchmark hit fragmentation
            if x["config"]["name"] != "frag_every4_mb3_expandable":  # same pod as the sweep (see load_extra)
                continue
            v = (x["config"].get("tags") or {}).get("compare_to", "").removeprefix("max_").removesuffix("__max")
            tps = (x.get("throughput") or {}).get("tokens_per_s")
            if v in list(merged["variant"]) and tps and merged.set_index("variant").loc[v, "tokens_per_s"] != \
                    merged.set_index("variant").loc[v, "tokens_per_s"]:  # NaN: the benchmark OOMed
                i = list(merged["variant"]).index(v)
                ax2.bar([i], [tps], color=cols[i], edgecolor=cols[i], fill=False, hatch="///")
                ax2.text(i, 12000 + (tps - 12000) * 0.5, "OOM in 2\nof 3 default\nallocator\nruns; shown:\nthe run that\ncompleted",
                         ha="center", va="center", fontsize=6.5, color=A.INK_2,
                         bbox={"facecolor": A.SURFACE, "edgecolor": "none", "pad": 1.5})
        ax2.set_ylim(12000, 15000)
        ax2.set_title("Throughput at that micro-batch")
        ax2.set_ylabel("tokens / s")
        A.savefig(fig, EXP, "max_batch")
        A.write_table(merged, EXP, "max_batch", ["variant", "max_fit", "peak_alloc_gb", "tokens_per_s", "mfu_datasheet"],
                      ["variant", "max micro-batch", "peak GB", "tokens/s", "MFU"], title="E2: largest micro-batch")

    corr = df[df["name"].str.startswith("corr_") & (df["status"] == "ok")]
    if not corr.empty:
        cmp = A.loss_comparison(corr, "corr_none")
        A.write_table(cmp, EXP, "correctness", ["name", "steps", "max_abs_loss_diff", "max_rel_gradnorm_diff"],
                      ["run", "steps", "max abs Δloss vs none", "max rel Δ grad-norm"],
                      title="E2 correctness: checkpointing must not change the math")


if __name__ == "__main__":
    main()
