"""E7 analysis: the largest model each multi-GPU configuration trains, and what sets each limit.

    uv run python E7_max_model/analyze.py             # after the session
    uv run python E7_max_model/analyze.py --predict   # README section 2 predictions (no results needed)

Every configuration ran its largest predicted-fitting rung and its first predicted-OOM rung
(configs/ladder.yaml), each GPU capped at 24.6 GB of allocator memory. Outputs:

  plots/max_model.png       largest Pythia model per configuration and p, with the single-GPU
                            references (E0 FP32 baseline, E4's best combination)
  plots/max_vs_p.png        largest trainable model vs GPU count: FSDP full (AMP, pure BF16) against
                            the model-state bound cap * p / (16 or 8 B/param), and CPU offload
  plots/peak_vs_pred.png    measured vs predicted per-GPU peak, every ladder run (OOMs at the memory
                            PyTorch had allocated when it failed)
  plots/offload.png         CPU offload: host RAM measured vs predicted, and throughput vs FSDP on the GPU
  results/ladder.md         every ladder run: outcome, peak vs prediction, where it ran out of memory
  results/max_model.md/.csv largest fit and first OOM per configuration, prediction agreement, the
                            limiting term (read by report/build_figures.py)
  results/offload.md        GPU peak, host RAM (measured, predicted) and speed of the offload runs
  results/correctness.md    pure BF16 under FSDP / offload vs one GPU; offload vs FSDP at 2.8B
  results/predictions.md    the section-2 predictions (--predict)
  + profiling evidence of the two 6.9B profiles (common/profile_report.py)
"""

from __future__ import annotations

import argparse
import re
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import analysis as A
from common import memory_model as MM
from common import profile_report as R
from common import sweep
from common.config import RunConfig
from common.model import count_params

EXP = Path(__file__).resolve().parent
CAP_GB = 24.6  # memory_cap_gb of every E7 run (an RTX 4090's allocator reach; see E6)
LADDER = ["pythia-160m", "pythia-410m", "pythia-1b", "pythia-1.4b", "pythia-2.8b", "pythia-6.9b", "pythia-12b"]
LABELS = {
    "ddp": "DDP",
    "zero1": "ZeRO-1",
    "fsdp_grad_op": "FSDP grad-op (ZeRO-2)",
    "fsdp_full": "FSDP full (ZeRO-3)",
    "fsdp_full_pure": "FSDP full + pure BF16",
    "fsdp_offload": "FSDP full + CPU offload",
}
ORDER = list(LABELS)
NPROCS = (1, 2, 4)
OOM = ("oom", "host_oom")


# ----------------------------------------------------------------------------------------------
# predictions
# ----------------------------------------------------------------------------------------------
@cache
def _pc(model: str):
    return count_params(model)


def predict(cfg: dict, p: int) -> MM.Prediction:
    rc = RunConfig.from_dict({k: v for k, v in cfg.items()})
    return MM.predict(rc, p, _pc(rc.model))


def first_branch_over(pred: MM.Prediction, cap_gb: float = CAP_GB) -> str | None:
    """Where a run is predicted to run out of memory, in time order (None: it fits).

    AdamW creates its state lazily in the first ``optimizer.step()``, so step 0's forward and backward
    run without the optimizer state the model counts in every steady-state moment; it is allocated
    (with the foreach temporary) in step 0's optimizer step. A configuration whose steady state does
    not fit therefore usually fails there, not in a later forward pass."""
    opt = pred.optimizer + pred.master
    moments = (("forward, step 0", pred.fwd_peak - opt), ("backward, step 0", pred.bwd_phase_peak - opt),
               ("optimizer, step 0", pred.opt_step_peak), ("forward, step 1", pred.fwd_peak),
               ("backward, step 1", pred.bwd_phase_peak))
    for name, v in moments:
        if v / 1e9 > cap_gb:
            return name
    return None


def peak_branch(pred: MM.Prediction) -> str:
    """Which moment sets the predicted peak."""
    vals = {"forward": pred.fwd_peak, "backward": pred.bwd_phase_peak, "optimizer": pred.opt_step_peak}
    return max(vals, key=vals.get)


def ladder_runs(nprocs=NPROCS, exp: Path = EXP) -> list[tuple[dict, int]]:
    spec = yaml.safe_load((exp / "configs" / "ladder.yaml").read_text())
    # expanded against the real experiment folder (only names and configs are used here)
    return [(r, p) for p in nprocs for r in sweep.expand(spec, {}, EXP, p)]


def prediction_rows(nprocs=NPROCS, exp: Path = EXP) -> pd.DataFrame:
    rows = []
    for cfg, p in ladder_runs(nprocs, exp):
        pred = predict(cfg, p)
        d = pred.as_dict()
        world = p if cfg.get("parallel", "none") != "none" else 1
        rows.append({
            "name": cfg["name"], "variant": cfg["tags"]["variant"], "label": LABELS[cfg["tags"]["variant"]],
            "p": world, "model": cfg["model"], "params_b": _pc(cfg["model"]).total / 1e9,
            "persistent_gb": d["persistent"], "fwd_gb": d["fwd_peak"], "bwd_gb": d["bwd_phase_peak"],
            "opt_gb": d["opt_step_peak"], "peak_gb": d["peak"], "fits": d["peak"] <= CAP_GB,
            "oom_at": first_branch_over(pred) or "", "peak_at": peak_branch(pred),
            "host_gb": d["cpu_offloaded"] * world,
        })
    return pd.DataFrame(rows)


def _max_table(df: pd.DataFrame, fit_col: str) -> pd.DataFrame:
    """Largest fitting model and first OOM per (variant, p) from a per-run table with ``fit_col``."""
    rows = []
    for (variant, p), g in df.groupby(["variant", "p"], sort=False):
        g = g.assign(rank=g["model"].map(LADDER.index)).sort_values("rank")
        fits = g[g[fit_col] == True]
        ooms = g[g[fit_col] == False]
        best = fits.iloc[-1] if len(fits) else None
        first = ooms[ooms["rank"] > (best["rank"] if best is not None else -1)]
        first = first.iloc[0] if len(first) else None
        rows.append({"variant": variant, "label": LABELS.get(variant, variant), "p": int(p),
                     "max_fit": best["model"] if best is not None else None,
                     "first_oom": first["model"] if first is not None else None,
                     "_best": best, "_first": first})
    return pd.DataFrame(rows)


def predict_tables(exp: Path = EXP) -> None:
    pr = prediction_rows(exp=exp)
    A.write_table(pr, exp, "predictions",
                  ["label", "p", "model", "persistent_gb", "fwd_gb", "bwd_gb", "opt_gb", "peak_gb", "fits",
                   "oom_at", "host_gb"],
                  ["configuration", "p", "model", "model state GB", "forward peak", "backward peak",
                   "optimizer-step peak", "peak GB/GPU", f"fits {CAP_GB} GB", "first moment over the cap",
                   "host RAM GB (offload, all ranks)"],
                  title=f"E7 predictions (common/memory_model.py), per GPU, cap {CAP_GB} GB")
    mx = _max_table(pr, "fits")
    mx["pred_at_max"] = [r["peak_gb"] if r is not None else None for r in mx["_best"]]
    mx["pred_first_oom"] = [r["peak_gb"] if r is not None else None for r in mx["_first"]]
    mx["oom_at"] = [r["oom_at"] if r is not None else "" for r in mx["_first"]]
    out = A.write_table(mx, exp, "predictions_max",
                        ["label", "p", "max_fit", "pred_at_max", "first_oom", "pred_first_oom", "oom_at"],
                        ["configuration", "p", "largest model (predicted)", "peak GB", "first OOM",
                         "its peak GB", "runs out in"],
                        title="E7 predicted largest model per configuration")
    print(f"  (predictions for {len(pr)} ladder runs; see {A.rel(out)})")


# ----------------------------------------------------------------------------------------------
# measured
# ----------------------------------------------------------------------------------------------
_OOM_LINE = re.compile(r"\[train\] rank (\d+): out of memory in (\w+) at step (-?\d+)")
_ALLOCATED = re.compile(r"([\d.]+) (GiB|MiB) is allocated by PyTorch")
_TRIED = re.compile(r"Tried to allocate ([\d.]+) (GiB|MiB)")


def _gib_to_gb(v: str, unit: str) -> float:
    return float(v) * (2**30 if unit == "GiB" else 2**20) / 1e9


def oom_info(log_text: str) -> dict:
    """Where a run ran out of GPU memory, from its log (common/train.py prints one line per rank) and
    PyTorch's message (memory allocated by PyTorch when it failed, size of the failed request)."""
    out: dict = {}
    m = _OOM_LINE.search(log_text)
    if m:
        out["oom_phase"], out["oom_step"] = m.group(2), int(m.group(3))
    allocs = [_gib_to_gb(*a) for a in _ALLOCATED.findall(log_text)]
    if allocs:
        out["oom_alloc_gb"] = max(allocs)
    tried = [_gib_to_gb(*a) for a in _TRIED.findall(log_text)]
    if tried:
        out["oom_request_gb"] = max(tried)
    return out


def load(exp: Path = EXP, root: Path = ROOT) -> pd.DataFrame:
    import json

    df = A.load_results(exp)
    if df.empty:
        return df
    lad = df[~df["name"].str.startswith("corr_")].copy()
    extra = []
    for name in lad["name"]:
        r = json.loads((exp / "results" / f"{name}.json").read_text())
        info = {"name": name, "oom_phase": r.get("oom_phase"), "oom_step": r.get("oom_step")}
        err = r.get("error") or ""
        log = root / r["log"] if r.get("log") else exp / "results" / "logs" / f"{name}.log"
        text = (log.read_text(errors="replace") if log.exists() else "") + "\n" + err
        for k, v in oom_info(text).items():
            if info.get(k) is None:
                info[k] = v
        if info.get("oom_phase") is not None:
            st = info.get("oom_step")
            info["oom_at"] = f"{info['oom_phase']}, step {int(st)}" if st is not None and st >= 0 else info["oom_phase"]
        extra.append(info)
    lad = lad.merge(pd.DataFrame(extra), on="name", how="left")
    lad["p"] = lad["world"].astype(int)
    lad["label"] = lad["variant"].map(LABELS)
    lad["fits"] = lad["status"].map(lambda s: True if s == "ok" else False if s in OOM else None)
    preds = []
    for _, r in lad.iterrows():
        pred = predict({k: v for k, v in _config_of(exp, r["name"]).items()}, r["p"])
        preds.append({"name": r["name"], "pred_fits": pred.peak / 1e9 <= CAP_GB,
                      "pred_oom_at": first_branch_over(pred) or "", "pred_peak_at": peak_branch(pred),
                      "pred_host_gb": pred.cpu_offloaded * r["p"] / 1e9,
                      "params_b": _pc(r["model"]).total / 1e9})
    lad = lad.drop(columns=["params_b"], errors="ignore").merge(pd.DataFrame(preds), on="name", how="left")
    if "oom_at" not in lad:
        lad["oom_at"] = None
    lad["agree"] = lad["fits"] == lad["pred_fits"]
    lad["delta_gb"] = lad["peak_alloc_gb"] - lad["pred_peak_gb"]
    lad["host_gb"] = lad["host_cgroup_delta_gb"].fillna(lad["host_rss_sum_gb"])
    return lad


def _config_of(exp: Path, name: str) -> dict:
    import json

    return json.loads((exp / "results" / f"{name}.json").read_text())["config"]


def max_model_table(lad: pd.DataFrame, exp: Path) -> pd.DataFrame:
    mx = _max_table(lad[lad["fits"].notna()], "fits")
    def pick(col, which):
        return [r[col] if r is not None and col in r and pd.notna(r[col]) else None for r in mx[which]]
    mx["peak_at_max_gb"] = pick("peak_alloc_gb", "_best")
    mx["pred_at_max_gb"] = pick("pred_peak_gb", "_best")
    mx["tokens_per_s"] = pick("tokens_per_s", "_best")
    mx["mfu"] = pick("mfu_datasheet", "_best")
    mx["host_gb_at_max"] = pick("host_gb", "_best")
    mx["pred_host_gb_at_max"] = pick("pred_host_gb", "_best")
    mx["pred_first_oom_gb"] = pick("pred_peak_gb", "_first")
    mx["oom_at"] = pick("oom_at", "_first")
    mx["pred_oom_at"] = pick("pred_oom_at", "_first")
    mx["oom_alloc_gb"] = pick("oom_alloc_gb", "_first")
    limits = []
    def txt(v):
        return None if v is None or (isinstance(v, float) and np.isnan(v)) or v == "" else v

    for _, r in mx.iterrows():
        if txt(r["first_oom"]) is None and r["max_fit"] == LADDER[-1]:
            h = txt(r["host_gb_at_max"])
            limits.append("top of the Pythia family; host RAM" + (f" {h:.0f} GB" if h else ""))
        elif txt(r["first_oom"]) is None:
            limits.append("no OOM rung measured")
        else:
            limits.append(f"GPU memory ({txt(r['oom_at']) or txt(r['pred_oom_at']) or '?'})")
    mx["limit"] = limits
    g = lad.groupby(["variant", "p"])["agree"].all()
    mx["as_predicted"] = [bool(g.get((v, p), False)) for v, p in zip(mx["variant"], mx["p"])]
    mx["order"] = mx["variant"].map(ORDER.index)
    mx = mx.sort_values(["order", "p"]).drop(columns=["_best", "_first", "order"])
    mx.to_csv(exp / "results" / "max_model.csv", index=False)
    A.write_table(mx, exp, "max_model",
                  ["label", "p", "max_fit", "peak_at_max_gb", "pred_at_max_gb", "first_oom", "pred_first_oom_gb",
                   "oom_at", "pred_oom_at", "oom_alloc_gb", "as_predicted", "tokens_per_s", "mfu", "limit"],
                  ["configuration", "p", "largest model", "peak GB/GPU", "pred GB", "first OOM", "its pred GB",
                   "ran out in", "pred: out in", "allocated at OOM GB", "both sides as predicted", "tokens/s",
                   "MFU", "what limits it"],
                  title=f"E7: largest trainable model, {CAP_GB} GB per GPU, BF16 + full checkpointing, "
                        "micro-batch 1, seq 2048")
    return mx


def ladder_table(lad: pd.DataFrame, exp: Path) -> None:
    t = lad.assign(order=lad["variant"].map(ORDER.index), rank=lad["model"].map(LADDER.index))
    t = t.sort_values(["order", "p", "rank"])
    A.write_table(t, exp, "ladder",
                  ["label", "p", "model", "status", "peak_alloc_gb", "pred_peak_gb", "delta_gb", "pred_peak_at",
                   "oom_at", "pred_oom_at", "agree", "median_s", "tokens_per_s", "mfu_datasheet", "host_gb",
                   "pred_host_gb"],
                  ["configuration", "p", "model", "outcome", "peak GB/GPU", "pred GB", "Δ GB", "pred peak in",
                   "ran out in", "pred: out in", "as predicted", "step s", "tokens/s", "MFU", "host RAM GB (run)",
                   "pred host GB (offloaded state)"],
                  title="E7 ladder: every run (each GPU capped at 24.6 GB)")


def offload_table(lad: pd.DataFrame, exp: Path) -> pd.DataFrame:
    ok = A.ok(lad)
    big = ok[ok["model"].isin(["pythia-6.9b", "pythia-12b"])]
    sel = big[big["variant"].isin(["fsdp_offload", "fsdp_full_pure"])].copy()
    if sel.empty:
        return sel
    sel["rank"] = sel["model"].map(LADDER.index)
    sel = sel.sort_values(["rank", "variant", "p"])
    A.write_table(sel, exp, "offload",
                  ["model", "label", "p", "peak_alloc_gb", "pred_peak_gb", "host_cgroup_delta_gb", "host_rss_sum_gb",
                   "pred_host_gb", "median_s", "tokens_per_s", "tokens_per_s_per_gpu", "mfu_datasheet"],
                  ["model", "configuration", "p", "GPU peak GB/GPU", "pred GB", "host RAM GB (container Δ)",
                   "host RSS GB (Σ ranks)", "pred host GB (offloaded state)", "step s", "tokens/s", "tokens/s/GPU",
                   "MFU"],
                  title="E7: what CPU offload costs at the largest models (vs pure BF16 FSDP on the GPU)")
    return sel


def correctness_table(df: pd.DataFrame, exp: Path) -> None:
    corr = df[df["name"].str.startswith("corr_") & (df["status"] == "ok")]
    if corr.empty:
        return
    parts = []
    names = set(corr["name"])
    for label, ref, prefix in (("pure BF16, Pythia-160M, vs one GPU", r"corr_pure_single$", "corr_pure_"),
                               ("CPU offload vs FSDP full, Pythia-2.8B", r"corr_amp_2p8b_fsdp_full_p\d+$",
                                "corr_amp_2p8b_")):
        refname = next((n for n in sorted(names) if re.match(ref, n)), None)
        if refname is None:
            continue
        cmp = A.loss_comparison(corr[corr["name"].str.startswith(prefix)], refname)
        if not cmp.empty:
            cmp.insert(0, "set", label)
            parts.append(cmp)
    if parts:
        A.write_table(pd.concat(parts), exp, "correctness",
                      ["set", "name", "steps", "max_abs_loss_diff", "max_rel_gradnorm_diff", "final_loss"],
                      ["set", "run", "steps", "max abs Δloss vs reference", "max rel Δ grad-norm", "final loss"],
                      title="E7 correctness: the paths new in E7 (the *_repeat rows are the noise floor)")


# ----------------------------------------------------------------------------------------------
# plots
# ----------------------------------------------------------------------------------------------
def references(root: Path = ROOT) -> list[dict]:
    ref = []
    e0 = A.load_results(root / "E0_baseline")
    if not e0.empty:
        fits = A.ok(e0[e0["name"].str.startswith("pythia")])
        if not fits.empty:
            ref.append({"config": "1 GPU · FP32 + AdamW (E0)", "max_fit": A.model_order(fits["model"])[-1]})
    csv = root / "E4_composition" / "results" / "max_model.csv"
    if csv.exists():
        e4 = pd.read_csv(csv)
        e4 = e4[(e4["set"] == "gb1") & e4["max_fit"].notna()]
        if not e4.empty:
            e4 = e4.assign(rank=e4["max_fit"].map(LADDER.index)).sort_values("rank")
            amp = e4[~e4["combo"].str.startswith("pure")]
            if not amp.empty:
                a = amp.iloc[-1]
                ref.append({"config": f"1 GPU · {a['label']} (E4)", "max_fit": a["max_fit"]})
            top = e4.iloc[-1]
            ref.append({"config": f"1 GPU · {top['label']} (E4)", "max_fit": top["max_fit"]})
    return ref


def plot_max_model(plt, mx: pd.DataFrame, exp: Path, root: Path = ROOT) -> None:
    ref = references(root)
    rows = [dict(r, kind="ref") for r in ref]
    for _, r in mx.iterrows():
        if r["max_fit"]:
            rows.append({"config": f"{r['p']} GPU{'s' if r['p'] > 1 else ''} · {r['label']}",
                         "max_fit": r["max_fit"], "kind": r["variant"]})
    t = pd.DataFrame(rows)
    t["rank"] = t["max_fit"].map(LADDER.index)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.6))
    colors = [A.PREDICTED if k == "ref" else A.color_for(k, ORDER) for k in t["kind"]]
    ax.barh(t["config"], t["rank"] + 1, color=colors, edgecolor=A.SURFACE)
    ax.set_xticks(np.arange(1, len(LADDER) + 1), [m.removeprefix("pythia-") for m in LADDER])
    ax.set_xlabel(f"largest Pythia model that trains ({CAP_GB} GB per GPU, micro-batch 1, seq 2048)")
    ax.set_title("Max trainable model: one GPU → sharded across GPUs → CPU offload")
    ax.invert_yaxis()
    A.savefig(fig, exp, "max_model")


def plot_max_vs_p(plt, lad: pd.DataFrame, exp: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ps = np.array([1, 2, 4])
    for variant, bpp in (("fsdp_full", 16.0), ("fsdp_full_pure", 8.0)):
        c = A.color_for(variant, ORDER)
        ax.plot(ps, CAP_GB * ps / bpp, ":", color=c, linewidth=1,
                label=f"model-state bound {CAP_GB}·p/{bpp:.0f} B ({LABELS[variant]})")
        g = lad[lad["variant"] == variant]
        fit = g[g["fits"] == True]
        oom = g[g["fits"] == False]
        if len(fit):
            best = fit.loc[fit.groupby("p")["params_b"].idxmax()]
            ax.plot(best["p"], best["params_b"], "o-", color=c, label=f"largest that trains: {LABELS[variant]}")
        if len(oom):
            ax.scatter(oom["p"], oom["params_b"], marker="x", color=c, s=50, zorder=3)
    off = lad[(lad["variant"] == "fsdp_offload") & (lad["fits"] == True)]
    if len(off):
        best = off.loc[off.groupby("p")["params_b"].idxmax()]
        ax.scatter(best["p"], best["params_b"], marker="^", s=70, color=A.color_for("fsdp_offload", ORDER),
                   label="CPU offload (top of the Pythia family)", zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ps, [str(p) for p in ps])
    sizes = [_pc(m).total / 1e9 for m in LADDER[2:]]
    ax.set_yticks(sizes, [m.removeprefix("pythia-") for m in LADDER[2:]])
    ax.minorticks_off()
    ax.set_xlabel("GPUs (p)")
    ax.set_ylabel("parameters (Pythia size)")
    ax.set_title("Largest trainable model vs GPU count (× = first OOM)")
    ax.legend(fontsize=7, loc="upper left")
    A.savefig(fig, exp, "max_vs_p")


def plot_peak_vs_pred(plt, lad: pd.DataFrame, exp: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for variant in ORDER:
        g = lad[lad["variant"] == variant]
        if g.empty:
            continue
        c = A.color_for(variant, ORDER)
        ok = g[g["status"] == "ok"]
        ax.scatter(ok["pred_peak_gb"], ok["peak_alloc_gb"], color=c, s=40, label=LABELS[variant], zorder=3)
        oom = g[g["status"].isin(OOM) & g["oom_alloc_gb"].notna()] if "oom_alloc_gb" in g else g.iloc[:0]
        ax.scatter(oom["pred_peak_gb"], oom["oom_alloc_gb"], color=c, marker="x", s=50, zorder=3)
    hi = max(40.0, float(np.nanmax(lad["pred_peak_gb"])) * 1.05) if len(lad) else 40.0
    ax.plot([0, hi], [0, hi], color=A.INK_2, linewidth=0.8)
    ax.axhline(CAP_GB, color=A.INK_2, linestyle=":", linewidth=1)
    ax.axvline(CAP_GB, color=A.INK_2, linestyle=":", linewidth=1)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, max(30.0, hi * 0.8))
    ax.set_xlabel("predicted peak GB per GPU (common/memory_model.py)")
    ax.set_ylabel("measured peak GB per GPU (× = allocated at OOM)")
    ax.set_title(f"Every E7 run vs the memory model (cap {CAP_GB} GB)")
    ax.legend(fontsize=7)
    A.savefig(fig, exp, "peak_vs_pred")


def plot_offload(plt, sel: pd.DataFrame, exp: Path) -> None:
    if sel.empty:
        return
    labels = [f"{r['model'].removeprefix('pythia-')} · {LABELS[r['variant']].replace('FSDP full + ', '')} · p={r['p']}"
              for _, r in sel.iterrows()]
    y = np.arange(len(sel))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.5 * len(sel) + 2), sharey=True)
    a1.barh(y - 0.2, sel["peak_alloc_gb"].fillna(0) * sel["p"], height=0.4, color=A.PALETTE[0],
            label="GPU memory (peak × p)")
    a1.barh(y + 0.2, sel["host_gb"].fillna(0), height=0.4, color=A.PALETTE[1], label="host RAM (measured)")
    a1.scatter(sel["pred_host_gb"], y + 0.2, marker="|", s=200, color=A.INK, label="host: predicted offloaded state")
    a1.set_yticks(y, labels)
    a1.set_xlabel("GB, all GPUs of the run")
    a1.legend(fontsize=7)
    a2.barh(y, sel["tokens_per_s"].fillna(0), color=[A.color_for(v, ORDER) for v in sel["variant"]])
    a2.set_xlabel("tokens / s (whole run)")
    a1.invert_yaxis()
    fig.suptitle("CPU offload at 6.9B and 12B: memory moves to the host, time goes to the CPU")
    A.savefig(fig, exp, "offload")


# ----------------------------------------------------------------------------------------------
def main(exp: Path = EXP, root: Path = ROOT) -> None:
    R.all_reports(exp)  # the two 6.9B profiles (results/profiling)
    df = A.load_results(exp)
    if df.empty:
        print("no results yet")
        return
    mpl = A.style()
    plt = mpl.pyplot
    correctness_table(df, exp)
    lad = load(exp, root)
    if lad.empty:
        return
    ladder_table(lad, exp)
    mx = max_model_table(lad, exp)
    sel = offload_table(lad, exp)
    plot_max_model(plt, mx, exp, root)
    plot_max_vs_p(plt, lad, exp)
    plot_peak_vs_pred(plt, lad, exp)
    plot_offload(plt, sel, exp)
    bad = lad[lad["fits"].notna() & ~lad["agree"]]
    if len(bad):
        print("  ! outcome differs from the prediction: " + ", ".join(bad["name"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predict", action="store_true", help="write results/predictions*.md only")
    args = ap.parse_args()
    if args.predict:
        predict_tables()
    else:
        main()
