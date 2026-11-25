"""E4 analysis: what each combination of techniques costs in memory, the largest model it trains,
and the memory vs throughput Pareto frontier at a realistic global batch.

    uv run python E4_composition/analyze.py

Run sets (``tags.set`` in each YAML):
  gb1          pareto.yaml      micro-batch 1, no accumulation, Pythia-1B -> 6.9B: memory ladder
  gb24         throughput.yaml  global batch 24 by accumulation at micro-batch 1: fair throughput
  maxbatch     maxbatch.yaml    1B, global batch 24, largest micro-batch per combination
  correctness  correctness.yaml Pythia-160M, 500 steps, every run vs BF16 AMP + foreach AdamW

Outputs:
  plots/ladder.png              which model each combination trains (peak GB per cell, OOM cells),
                                without and with accumulation: "max trainable size, before -> after"
  plots/pareto.png              peak memory vs tokens/s per model size, without (top) and with
                                accumulation (bottom); line = Pareto frontier, x = OOM
  plots/memory_model.png        measured vs predicted peak for every run (out-of-sample test)
  plots/best_throughput.png     1B, global batch 24: micro-batch 1 vs the largest micro-batch
  plots/correctness.png         loss difference to the reference per step, with the noise floor
  results/summary_gb1.md, summary_gb24.md   every run, trade-off vs BF16 AMP (foreach)
  results/max_model.md, max_model.csv       largest model per combination (read by report/)
  results/fused_vs_accumulation.md          same combination with and without accumulation
  results/memory_model.md                   prediction error, OOM boundary agreement
  results/max_batch.md, results/correctness.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import analysis as A
from common import profile_report as R

EXP = Path(__file__).resolve().parent
OOM_AT_GB = 24.7  # allocated when runs ran out of memory on this card (E0, E2, E3)
GLOBAL_BATCH = 24
LADDER = ["pythia-1b", "pythia-1.4b", "pythia-2.8b", "pythia-6.9b"]
PARETO_MODELS = ["pythia-1b", "pythia-1.4b", "pythia-2.8b"]

# combination -> label, in the order used by every table and figure
COMBOS = {
    "fp32": "FP32",
    "amp": "AMP",
    "amp_ckpt": "AMP+ckpt",
    "pure_ckpt": "pure+ckpt",
    "amp_fused": "AMP+fused",
    "amp_ckpt_fused": "AMP+ckpt+fused",
    "master_ckpt_fused": "master+ckpt+fused",
    "pure_fused": "pure+fused",
    "pure_ckpt_fused": "pure+ckpt+fused",
    "amp_ckpt_8bit": "AMP+ckpt+8bit",
    "pure_8bit": "pure+8bit",
    "pure_ckpt_8bit": "pure+ckpt+8bit",
}
# encodings: colour = optimizer, marker = precision, hollow marker = full checkpointing
OPT_COLOR = {"foreach": A.PALETTE[0], "fused": A.PALETTE[1], "8bit": A.PALETTE[2]}
PREC_MARKER = {"fp32": "s", "bf16_amp": "o", "bf16_master": "D", "bf16_pure": "^"}

# Throughput predicted in README section 2 before the run (Pythia-1B), from E1-E3 step times:
# step = k * t_fb + (k - 1) * t_add + t_opt   (k = 1 without accumulation, 24 with)
PRED_TPS = {
    "gb1": {"fp32": 5180, "amp": 10450, "amp_ckpt": 9210, "pure_ckpt": 13050, "amp_fused": 13600,
            "amp_ckpt_fused": 11600, "master_ckpt_fused": 12340, "pure_fused": 17360, "pure_ckpt_fused": 14950,
            "amp_ckpt_8bit": 12300, "pure_8bit": 18120, "pure_ckpt_8bit": 15520},
    "gb24": {"fp32": 6240, "amp": 15860, "amp_fused": 16090, "amp_ckpt": 13210, "amp_ckpt_fused": 13380,
             "amp_ckpt_8bit": 13420, "pure_fused": 19580, "pure_ckpt_fused": 16570, "pure_8bit": 19620,
             "pure_ckpt_8bit": 16600},
}
# correctness run that stands for each (precision, optimizer) pair; foreach AMP is the reference
CORR_RUN = {("bf16_amp", "fused"): "corr_amp_fused", ("bf16_amp", "8bit"): "corr_amp_8bit",
            ("bf16_pure", "fused"): "corr_pure_fused", ("bf16_pure", "foreach"): "corr_pure_fused",
            ("bf16_pure", "8bit"): "corr_pure_8bit"}
REFERENCE = "corr_amp"


def combo_of(variant: str) -> str:
    for prefix in ("gb24_", "mb_", "prof_"):
        variant = variant.removeprefix(prefix)
    return variant


def opt_kind(r) -> str:
    if r.get("optimizer") == "adamw8bit":
        return "8bit"
    return "fused" if bool(r.get("fused_adam")) else "foreach"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["combo"] = df["variant"].fillna("").map(combo_of)
    df["set"] = df["tag_set"] if "tag_set" in df else None
    df["opt"] = df.apply(opt_kind, axis=1)
    df["label"] = df["combo"].map(lambda c: COMBOS.get(c, c))
    df["combo_rank"] = df["combo"].map(lambda c: list(COMBOS).index(c) if c in COMBOS else 99)
    df["model_rank"] = df["model"].map(lambda m: LADDER.index(m) if m in LADDER else -1)
    return df


# ----------------------------------------------------------------------------------------------
# correctness
# ----------------------------------------------------------------------------------------------
def correctness(df: pd.DataFrame, plt) -> dict[str, float]:
    """Loss vs the reference; returns {run name: max |Δloss|} and the noise floor under 'floor'."""
    corr = df[(df["set"] == "correctness") & (df["status"] == "ok")]
    if corr.empty:
        return {}
    cmp = A.loss_comparison(corr, REFERENCE)
    if cmp.empty:
        return {}
    floor = cmp.loc[cmp["name"] == f"{REFERENCE}_repeat", "max_abs_loss_diff"]
    floor_v = float(floor.iloc[0]) if len(floor) else float("nan")
    cmp["x_noise_floor"] = cmp["max_abs_loss_diff"] / floor_v if floor_v and floor_v > 0 else float("nan")
    cmp["what"] = cmp["name"].map({REFERENCE: "reference (BF16 AMP, foreach AdamW)",
                                   f"{REFERENCE}_repeat": "noise floor (identical re-run)",
                                   "corr_amp_fused": "fused AdamW", "corr_amp_8bit": "8-bit AdamW",
                                   "corr_pure_fused": "pure BF16, fused AdamW",
                                   "corr_pure_8bit": "pure BF16, 8-bit AdamW"})
    A.write_table(cmp, EXP, "correctness",
                  ["name", "what", "steps", "max_abs_loss_diff", "x_noise_floor", "max_rel_gradnorm_diff", "final_loss"],
                  ["run", "what", "steps", "max |Δloss| vs reference", "× noise floor", "max rel Δ grad-norm",
                   "final loss"],
                  title="E4 correctness: Pythia-160M, 500 steps, vs BF16 AMP + foreach AdamW")
    ref = corr[corr["name"] == REFERENCE].iloc[0]["losses"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, (_, r) in enumerate(corr[corr["name"] != REFERENCE].iterrows()):
        n = min(len(r["losses"]), len(ref))
        d = np.array(r["losses"][:n]) - np.array(ref[:n])
        w = 20  # moving average: per-step losses are noisy, drift is the signal
        sm = np.convolve(d, np.ones(w) / w, mode="valid") if n > w else d
        repeat = r["name"].endswith("_repeat")
        ax.plot(np.arange(len(sm)) + (w - 1 if n > w else 0), sm, linewidth=1.5,
                color=A.PREDICTED if repeat else A.PALETTE[i % len(A.PALETTE)],
                linestyle=":" if repeat else "-", label=("noise floor: " if repeat else "") + r["name"])
    ax.axhline(0, color=A.INK_2, linewidth=0.8)
    ax.set_xlabel("step")
    ax.set_ylabel("loss − reference loss (20-step mean)")
    ax.set_title("Pythia-160M: do fused / 8-bit AdamW and pure BF16 train like BF16 AMP + AdamW?", fontsize=10)
    ax.legend(fontsize=8)
    A.savefig(fig, EXP, "correctness")
    out = dict(zip(cmp["name"], cmp["max_abs_loss_diff"]))
    out["floor"] = floor_v
    return out


def drift_flag(r, corr: dict[str, float]) -> str:
    """'†' when the combination's correctness run drifts clearly beyond the noise floor."""
    if not corr:
        return ""
    run = CORR_RUN.get((r["precision"], r["opt"]))
    if not run or run not in corr:
        return ""
    floor = corr.get("floor") or 0.0
    return "†" if corr[run] > max(0.02, 3 * floor) else ""


# ----------------------------------------------------------------------------------------------
# ladder: which model each combination trains
# ----------------------------------------------------------------------------------------------
def ladder(df: pd.DataFrame, plt) -> None:
    sets = [("gb1", "no accumulation (global batch 1)"), ("gb24", f"accumulation to {GLOBAL_BATCH} sequences")]
    data = {s: df[(df["set"] == s) & df["status"].isin(["ok", "oom"])] for s, _ in sets}
    if all(d.empty for d in data.values()):
        return
    combos = [c for c in COMBOS if any(c in set(d["combo"]) for d in data.values())]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(combos) + 1.8), sharey=True)
    rows = []
    for ax, (s, title) in zip(axes, sets):
        d = data[s]
        ax.set_xlim(-0.5, len(LADDER) - 0.5)
        ax.set_ylim(len(combos) - 0.5, -0.5)
        ax.set_xticks(range(len(LADDER)), [m.replace("pythia-", "") for m in LADDER])
        ax.set_yticks(range(len(combos)), [COMBOS[c] for c in combos])
        ax.grid(False)
        for y, c in enumerate(combos):
            dc = d[d["combo"] == c]
            for _, r in dc.iterrows():
                x = r["model_rank"]
                if x < 0:
                    continue
                fits = r["status"] == "ok"
                ax.add_patch(plt.Rectangle((x - 0.45, y - 0.4), 0.9, 0.8,
                                           color=OPT_COLOR[r["opt"]] if fits else A.GRID, alpha=0.85 if fits else 1))
                txt = (f"{r['peak_alloc_gb']:.1f} GB" if fits else "OOM") + f"\n(pred {r['pred_peak_gb']:.1f})"
                ax.text(x, y, txt, ha="center", va="center", fontsize=7, color="white" if fits else A.INK)
            okc = dc[dc["status"] == "ok"]
            if not dc.empty:
                best = okc.sort_values("model_rank").iloc[-1] if not okc.empty else None
                oom = dc[dc["status"] == "oom"].sort_values("model_rank")
                rows.append({"set": s, "combo": c, "label": COMBOS[c],
                             "max_fit": best["model"] if best is not None else None,
                             "peak_at_max_gb": best["peak_alloc_gb"] if best is not None else None,
                             "pred_at_max_gb": best["pred_peak_gb"] if best is not None else None,
                             "first_oom": oom.iloc[0]["model"] if not oom.empty else None,
                             "pred_first_oom_gb": oom.iloc[0]["pred_peak_gb"] if not oom.empty else None})
        ax.set_title(title, fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in OPT_COLOR.values()] + [plt.Rectangle((0, 0), 1, 1,
                                                                                               color=A.GRID)]
    fig.legend(handles, ["foreach AdamW (PyTorch default)", "fused AdamW", "8-bit AdamW", "out of memory"],
               ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=8)
    fig.suptitle("Which Pythia model trains on one 24 GB RTX 4090 (seq 2048, micro-batch 1); "
                 "blank = not run (predicted far over)", y=1.07, fontsize=11)
    A.savefig(fig, EXP, "ladder")
    table = pd.DataFrame(rows)
    if table.empty:
        return
    table.to_csv(EXP / "results" / "max_model.csv", index=False)
    A.write_table(table, EXP, "max_model",
                  ["set", "label", "max_fit", "peak_at_max_gb", "pred_at_max_gb", "first_oom", "pred_first_oom_gb"],
                  ["set", "combination", "largest model that ran", "peak GB", "pred GB", "first model that OOMed",
                   "its pred GB"],
                  title="E4: largest trainable model per combination (gb1 = no accumulation, gb24 = accumulation "
                        f"to {GLOBAL_BATCH})")


# ----------------------------------------------------------------------------------------------
# Pareto frontier
# ----------------------------------------------------------------------------------------------
def frontier(points: list[tuple[float, float]]) -> list[int]:
    """Indices of Pareto-optimal points (lower memory, higher throughput)."""
    idx = []
    for i, (m, t) in enumerate(points):
        if not any((m2 <= m and t2 >= t) and (m2 < m or t2 > t) for j, (m2, t2) in enumerate(points) if j != i):
            idx.append(i)
    return sorted(idx, key=lambda i: points[i][0])


def pareto(df: pd.DataFrame, plt, corr: dict[str, float]) -> None:
    sets = [s for s in ("gb1", "gb24") if not df[df["set"] == s].empty]
    models = [m for m in PARETO_MODELS if m in set(df[df["set"].isin(sets)]["model"])]
    if not sets or not models:
        return
    fig, axes = plt.subplots(len(sets), len(models), figsize=(4.6 * len(models), 4.4 * len(sets)), squeeze=False)
    for i, s in enumerate(sets):
        for j, model in enumerate(models):
            ax = axes[i][j]
            d = df[(df["set"] == s) & (df["model"] == model)]
            okd = A.ok(d)
            pts = list(zip(okd["peak_alloc_gb"], okd["tokens_per_s"]))
            for _, r in okd.iterrows():
                hollow = r["checkpointing"] == "full"
                ax.scatter(r["peak_alloc_gb"], r["tokens_per_s"], s=60, marker=PREC_MARKER.get(r["precision"], "o"),
                           edgecolors=OPT_COLOR[r["opt"]], facecolors="none" if hollow else OPT_COLOR[r["opt"]],
                           linewidths=1.8, zorder=3)
                ax.annotate(r["label"] + drift_flag(r, corr), (r["peak_alloc_gb"], r["tokens_per_s"]),
                            textcoords="offset points", xytext=(5, 3), fontsize=7, color=A.INK_2)
            if pts:
                f = frontier(pts)
                ax.plot([pts[k][0] for k in f], [pts[k][1] for k in f], color=A.INK_2, linewidth=1, zorder=2)
                # frontier without the combinations whose loss drifts (pure BF16 in E1): what a
                # practitioner who keeps FP32 master weights can reach
                safe = okd[[drift_flag(r, corr) == "" for _, r in okd.iterrows()]]
                sp = list(zip(safe["peak_alloc_gb"], safe["tokens_per_s"]))
                if corr and 0 < len(sp) < len(pts):
                    fs = frontier(sp)
                    ax.plot([sp[k][0] for k in fs], [sp[k][1] for k in fs], color=A.INK_2, linewidth=1,
                            linestyle="--", zorder=2)
            oom = d[d["status"] == "oom"]["label"].tolist()
            ax.axvline(OOM_AT_GB, color=A.INK_2, linestyle=":", linewidth=1)
            import textwrap
            ax.set_title(f"{model}, {'no accumulation' if s == 'gb1' else f'global batch {GLOBAL_BATCH}'}"
                         + ("\n" + textwrap.fill("OOM: " + ", ".join(oom), 48) if oom else ""), fontsize=8.5)
            ax.set_xlim(0, 26.5)
            ax.set_xlabel("peak GB allocated")
            if j == 0:
                ax.set_ylabel("tokens / s")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="", color=c, label=f"{k} AdamW") for k, c in OPT_COLOR.items()]
    handles += [Line2D([], [], marker=m, linestyle="", color=A.INK_2, label=p) for p, m in PREC_MARKER.items()]
    handles += [Line2D([], [], marker="o", linestyle="", color=A.INK_2, markerfacecolor="none",
                       label="hollow = full checkpointing")]
    fig.subplots_adjust(hspace=0.6, wspace=0.25)
    fig.legend(handles=handles, ncol=8, loc="upper center", bbox_to_anchor=(0.5, 1.03), fontsize=8)
    fig.suptitle("Memory vs throughput per combination (micro-batch 1; line = Pareto frontier, dashed = without "
                 "drifting combinations; † = loss drifts in the correctness check)", y=1.06, fontsize=11)
    A.savefig(fig, EXP, "pareto")


def summaries(df: pd.DataFrame, corr: dict[str, float]) -> None:
    for s, ref, title in (("gb1", "amp", "no accumulation (global batch = micro-batch = 1)"),
                          ("gb24", "gb24_amp", f"global batch {GLOBAL_BATCH} by accumulation at micro-batch 1")):
        d = df[df["set"] == s]
        if d.empty:
            continue
        t = A.add_tradeoff(d, ref, ["model"])
        t["drift"] = t.apply(lambda r: drift_flag(r, corr), axis=1)
        t["pred_tps"] = t.apply(lambda r: PRED_TPS[s].get(r["combo"]) if r["model"] == "pythia-1b" else None, axis=1)
        t = t.sort_values(["model_rank", "combo_rank"])
        A.write_table(
            t, EXP, f"summary_{s}",
            ["model", "label", "drift", "status", "peak_alloc_gb", "pred_peak_gb", "peak_reserved_gb", "optim_gb",
             "opt_peak_gb", "median_s", "cv", "tokens_per_s", "pred_tps", "mfu_datasheet", "hfu_datasheet",
             "mem_saved_gb", "tput_change_pct", "tradeoff", "usd_per_mtok"],
            ["model", "combination", "drift", "status", "peak GB", "pred GB", "reserved GB", "optim state GB",
             "opt-step peak GB", "step s", "CV", "tokens/s", "pred tokens/s", "MFU", "HFU", "GB saved vs AMP",
             "Δ tokens/s % vs AMP", "trade-off", "$ / M tokens"],
            title=f"E4: {title}. Reference = BF16 AMP + foreach AdamW. † = loss drifts (results/correctness.md)")


def fused_vs_accumulation(df: pd.DataFrame) -> None:
    """Same combination and model, with and without accumulation (E3 finding: fused AdamW exposes the accumulated gradient)."""
    g1 = df[df["set"] == "gb1"].set_index(["combo", "model"])
    g24 = df[df["set"] == "gb24"].set_index(["combo", "model"])
    rows = []
    for key in sorted(set(g1.index) & set(g24.index), key=lambda k: (LADDER.index(k[1]) if k[1] in LADDER else 9,
                                                                     list(COMBOS).index(k[0]) if k[0] in COMBOS else 99)):
        a, b = g1.loc[key], g24.loc[key]
        both = a["status"] == "ok" and b["status"] == "ok"
        rows.append({"model": key[1], "label": COMBOS.get(key[0], key[0]), "status_gb1": a["status"],
                     "status_gb24": b["status"], "peak_gb1": a["peak_alloc_gb"], "peak_gb24": b["peak_alloc_gb"],
                     "d_peak": b["peak_alloc_gb"] - a["peak_alloc_gb"] if both else None,
                     "pred_gb1": a["pred_peak_gb"], "pred_gb24": b["pred_peak_gb"],
                     "pred_d_peak": b["pred_peak_gb"] - a["pred_peak_gb"],
                     "tps_gb1": a["tokens_per_s"], "tps_gb24": b["tokens_per_s"],
                     "d_tps_pct": 100 * (b["tokens_per_s"] / a["tokens_per_s"] - 1) if both else None})
    if rows:
        A.write_table(pd.DataFrame(rows), EXP, "fused_vs_accumulation",
                      ["model", "label", "status_gb1", "status_gb24", "peak_gb1", "peak_gb24", "d_peak", "pred_d_peak",
                       "pred_gb1", "pred_gb24", "tps_gb1", "tps_gb24", "d_tps_pct"],
                      ["model", "combination", "status w/o", "status w/", "peak GB w/o accum", "peak GB w/ accum",
                       "Δ peak GB", "pred Δ GB", "pred w/o", "pred w/", "tokens/s w/o", "tokens/s w/", "Δ tokens/s %"],
                      title=f"E4: accumulation to {GLOBAL_BATCH} vs none, same combination. With foreach AdamW the "
                            "optimizer step hides the accumulated gradient; with fused or 8-bit AdamW it shows")


def memory_model(df: pd.DataFrame, plt) -> None:
    d = df[df["set"].isin(["gb1", "gb24", "maxbatch"]) & df["status"].isin(["ok", "oom"])].copy()
    d = d.dropna(subset=["pred_peak_gb"])
    if d.empty:
        return
    okd = d[d["status"] == "ok"].copy()
    okd["err_gb"] = okd["peak_alloc_gb"] - okd["pred_peak_gb"]
    d["pred_status"] = np.where(d["pred_peak_gb"] > OOM_AT_GB, "oom", "ok")
    d["boundary"] = np.where(d["pred_status"] == d["status"], "agrees", "DISAGREES")
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    lim = [0, 27]
    ax.plot(lim, lim, color=A.INK_2, linewidth=1)
    ax.fill_between(lim, [x - 0.3 for x in lim], [x + 0.3 for x in lim], color=A.GRID, alpha=0.7, linewidth=0)
    for (s, opt), g in okd.groupby(["set", "opt"]):
        ax.scatter(g["pred_peak_gb"], g["peak_alloc_gb"], s=40, color=OPT_COLOR[opt],
                   marker={"gb1": "o", "gb24": "s", "maxbatch": "D"}[s], label=f"{s}, {opt} AdamW", zorder=3)
    oom = d[d["status"] == "oom"]
    ax.scatter(oom["pred_peak_gb"].clip(upper=26.8), [OOM_AT_GB + 1.0] * len(oom), marker="x", color=A.INK_2,
               s=40, label="ran out of memory (predicted, capped at 26.8)")
    ax.axhline(OOM_AT_GB, color=A.INK_2, linestyle=":", linewidth=1)
    ax.axvline(OOM_AT_GB, color=A.INK_2, linestyle=":", linewidth=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("predicted peak GB (common/memory_model.py)")
    ax.set_ylabel("measured peak GB allocated")
    ax.set_title("E4 is out of sample for the memory model\n(band = ±0.3 GB; dotted = OOM limit)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")
    A.savefig(fig, EXP, "memory_model")
    okd = okd.sort_values("err_gb", key=abs, ascending=False)
    A.write_table(okd, EXP, "memory_model",
                  ["set", "model", "label", "micro_batch", "peak_alloc_gb", "pred_peak_gb", "err_gb", "fwd_peak_gb",
                   "pred_fwd_gb", "bwd_peak_gb", "pred_bwd_gb", "opt_peak_gb", "pred_opt_step_gb", "optim_gb",
                   "pred_optimizer_gb"],
                  ["set", "model", "combination", "mb", "peak GB", "pred GB", "error GB", "fwd peak", "pred",
                   "bwd peak", "pred", "opt peak", "pred", "optim state GB", "pred"],
                  title=f"E4: measured vs predicted peak, largest error first (max |error| "
                        f"{okd['err_gb'].abs().max():.2f} GB over {len(okd)} runs)")
    bad = d[d["boundary"] == "DISAGREES"]
    A.write_table(d.sort_values(["set", "model_rank", "combo_rank"]), EXP, "oom_boundary",
                  ["set", "model", "label", "micro_batch", "status", "pred_peak_gb", "pred_status", "boundary"],
                  ["set", "model", "combination", "mb", "measured", "pred GB", "predicted", "boundary"],
                  title=f"E4: OOM boundary, predicted (> {OOM_AT_GB} GB) vs measured: {len(bad)} disagreement(s) "
                        f"in {len(d)} runs")


def max_batch(df: pd.DataFrame, plt) -> None:
    searches = A.load_searches(EXP)
    mb = searches[searches["param"] == "micro_batch"] if not searches.empty else searches
    if mb.empty:
        return
    rows = []
    for _, s in mb.iterrows():
        combo = combo_of(s["variant"])
        best = df[df["name"] == f"{s['name']}__max"]
        base = df[(df["set"] == "gb24") & (df["combo"] == combo) & (df["model"] == "pythia-1b")]
        rows.append({"combo": combo, "label": COMBOS.get(combo, combo), "max_fit": s["max_fit"],
                     "probes": ", ".join(f"{k}:{v}" for k, v in s["probes"].items()),
                     "tps_mb1": base["tokens_per_s"].iloc[0] if len(base) else None,
                     "tps_max": best["tokens_per_s"].iloc[0] if len(best) else None,
                     "peak_max": best["peak_alloc_gb"].iloc[0] if len(best) else None,
                     "pred_max": best["pred_peak_gb"].iloc[0] if len(best) else None,
                     "mfu_max": best["mfu_datasheet"].iloc[0] if len(best) else None})
    t = pd.DataFrame(rows)
    t["gain_pct"] = 100 * (t["tps_max"] / t["tps_mb1"] - 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    x = np.arange(len(t))
    ax.bar(x - 0.2, t["tps_mb1"].fillna(0), 0.4, color=A.PREDICTED, label="micro-batch 1 × 24")
    ax.bar(x + 0.2, t["tps_max"].fillna(0), 0.4, color=A.PALETTE[0], label="largest micro-batch that fits")
    for i, r in t.iterrows():
        if pd.notna(r["tps_max"]):
            ax.text(i + 0.2, r["tps_max"] * 1.01, f"mb {r['max_fit']}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, t["label"])
    ax.set_ylabel("tokens / s")
    ax.set_title(f"Pythia-1B, global batch {GLOBAL_BATCH}: what the largest micro-batch adds", fontsize=10)
    ax.legend(fontsize=8)
    A.savefig(fig, EXP, "best_throughput")
    A.write_table(t, EXP, "max_batch",
                  ["label", "max_fit", "probes", "peak_max", "pred_max", "tps_mb1", "tps_max", "gain_pct", "mfu_max"],
                  ["combination", "max micro-batch", "probes", "peak GB", "pred GB", "tokens/s at mb 1",
                   "tokens/s at max", "gain %", "MFU at max"],
                  title=f"E4: best throughput per combination (Pythia-1B, global batch {GLOBAL_BATCH})")


def main() -> None:
    R.all_reports(EXP)  # profiling evidence (optimizer phase per optimizer), memory timelines
    df = A.load_results(EXP)
    if df.empty:
        print("no results yet")
        return
    df = prepare(df)
    mpl = A.style()
    plt = mpl.pyplot
    corr = correctness(df, plt)
    ladder(df, plt)
    pareto(df, plt, corr)
    summaries(df, corr)
    fused_vs_accumulation(df)
    memory_model(df, plt)
    max_batch(df, plt)


if __name__ == "__main__":
    main()
