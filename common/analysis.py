"""Helpers shared by every ``E*/analyze.py`` and ``report/build_figures.py``.

Plot conventions (consistent across all figures in the report):
* one y-axis per chart (never dual axes; different measures -> separate panels);
* categorical colours in a fixed order, and a colour always follows the same entity
  (e.g. "bf16_amp" is the same colour in every figure) via ``color_for``;
* thin marks (2 px lines, >= 8 px markers), recessive grid, text in neutral ink;
* a legend whenever there are >= 2 series, and every figure has a matching table
  (``write_table``) so no value is read from colour alone.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

# Categorical palette (validated default, light surface), fixed order.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
PREDICTED = "#9a9993"  # neutral grey for "predicted" reference marks

# Stable colour per entity across all figures.
ENTITY_ORDER = [
    # precision modes
    "fp32", "fp16_amp", "bf16_amp", "bf16_master", "bf16_pure",
    # checkpointing
    "none", "attn", "every_k", "full",
    # parallel modes
    "ddp", "zero1", "fsdp_grad_op", "fsdp_full", "fsdp_offload", "ddp_fused", "fsdp_full_reduce",
]


# Runpod Secure Cloud on-demand price per GPU-hour (read from Runpod's API at
# the start of the project). Used for $ per million tokens; override with HPC_GPU_PRICE_HR=<usd> if prices
# change or a different cloud is used. An A100 capped at 24 GB is still billed at full price.
GPU_PRICE_USD_PER_HR = {"RTX 4090": 0.89, "A100": 2.19, "H100": 4.39}


def price_per_gpu_hr(gpu: str | None) -> float | None:
    env = os.environ.get("HPC_GPU_PRICE_HR")
    if env:
        return float(env)
    for family, price in GPU_PRICE_USD_PER_HR.items():
        if gpu and family in gpu:
            return price
    return None


def color_for(key: str, order: list[str] | None = None) -> str:
    order = order or ENTITY_ORDER
    if key in order:
        return PALETTE[order.index(key) % len(PALETTE)]
    return PALETTE[abs(hash(key)) % len(PALETTE)]


def style():
    """Apply the shared plot style; returns the matplotlib module (use ``mpl.pyplot``)."""
    import matplotlib as mpl

    mpl.use("Agg")  # headless: figures are written to files
    import matplotlib.pyplot

    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "lines.markersize": 7, "legend.frameon": False,
        "legend.fontsize": 9, "font.size": 10, "figure.dpi": 110, "savefig.dpi": 160,
        "savefig.bbox": "tight",
    })
    return mpl


def _get(d: dict, path: str, default=None):
    for part in path.split("."):
        if not isinstance(d, dict) or part not in d:
            return default
        d = d[part]
    return d


def _gb(d: dict | None, device: str = "cuda") -> float | None:
    if not d:
        return None
    return d.get(device, 0) / 1e9


def world_of(r: dict[str, Any]) -> int:
    """GPU count of a run. OOM / failed stubs (common/sweep.py) carry no ``world_size``; their config's
    ``tags.nproc`` (set by sweep.expand) still says how many processes the run had."""
    return int(r.get("world_size") or _get(r.get("config") or {}, "tags.nproc") or 1)


def _host_rss_sum(r: dict[str, Any]) -> float | None:
    """Peak RSS summed over the ranks of a run (per_rank, gathered by common/train.py), or rank 0's."""
    ranks = [x.get("host_rss_peak_gb") for x in (r.get("per_rank") or []) if isinstance(x, dict)]
    if ranks and all(v is not None for v in ranks):
        return float(sum(ranks))
    return _get(r, "host_memory.rss_peak_gb")


def current_prediction(r: dict[str, Any]) -> dict[str, Any] | None:
    """The memory model's prediction for this run's config, computed with the *current* model
    (common/memory_model.py), so every experiment is compared with the same model version. The
    prediction stored in the result at run time stays available as ``pred_peak_asrun_gb``."""
    try:
        from .config import RunConfig
        from .memory_model import predict

        cfg = RunConfig.from_dict({k: v for k, v in (r.get("config") or {}).items()})
        return predict(cfg, world_of(r)).as_dict()
    except Exception:  # noqa: BLE001 - unknown/renamed config keys in an old result: keep the stored one
        return None


def current_hardware_flops(r: dict[str, Any]) -> float | None:
    """Hardware FLOPs per token for this run with the *current* count (common/metrics.py)."""
    try:
        from .metrics import hardware_flops_per_token
        from .model import ParamCounts

        p = dict(r.get("params") or {})
        p.pop("non_embedding", None)
        ck = r.get("checkpointing") or {}
        return hardware_flops_per_token(ParamCounts(**p), (r.get("config") or {})["seq_len"],
                                        ck.get("checkpointed_layers", 0), ck.get("checkpointed_attention", 0))
    except Exception:  # noqa: BLE001 - old or stub result: keep the stored HFU
        return None


def flatten(r: dict[str, Any]) -> dict[str, Any]:
    c = r.get("config", {})
    state = r.get("model_state_bytes", {}) or {}
    asrun = r.get("prediction", {}) or {}
    pred = current_prediction(r) or asrun
    row = {
        "name": c.get("name"), "variant": _get(c, "tags.variant"), "status": r.get("status"),
        "model": c.get("model"), "params_b": (_get(r, "params.total") or 0) / 1e9 or None,
        "precision": c.get("precision"), "checkpointing": c.get("checkpointing"),
        "ckpt_every": c.get("ckpt_every"), "parallel": c.get("parallel"), "optimizer": c.get("optimizer"),
        "fused_adam": bool(c.get("fused_adam")),
        "attention": c.get("attention"), "seq_len": c.get("seq_len"), "micro_batch": c.get("micro_batch"),
        "grad_accum": r.get("grad_accum", c.get("grad_accum")), "world": world_of(r),
        "global_batch_seqs": (c.get("micro_batch") or 0) * (r.get("grad_accum") or c.get("grad_accum") or 0)
        * world_of(r),
        "median_s": _get(r, "timing.median_s"), "iqr_s": _get(r, "timing.iqr_s"), "cv": _get(r, "timing.cv"),
        "tokens_per_s": _get(r, "throughput.tokens_per_s"),
        "tokens_per_s_per_gpu": _get(r, "throughput.tokens_per_s_per_gpu"),
        "mfu_datasheet": _get(r, "flops.mfu_datasheet"), "mfu_calibrated": _get(r, "flops.mfu_calibrated"),
        "hfu_datasheet": _get(r, "flops.hfu_datasheet"), "hfu_calibrated": _get(r, "flops.hfu_calibrated"),
        "peak_alloc_gb": _get(r, "memory.peak_allocated_gb"),
        "peak_reserved_gb": _get(r, "memory.peak_reserved_gb"),
        "device_used_gb": _get(r, "memory.device_used_gb"),
        "fwd_peak_gb": _get(r, "memory.phases_gb.forward.peak"),
        "bwd_peak_gb": _get(r, "memory.phases_gb.backward.peak"),
        "opt_peak_gb": _get(r, "memory.phases_gb.optimizer.peak"),
        "fwd_start_gb": _get(r, "memory.phases_gb.forward.start"),
        # second micro-batch under gradient accumulation (on top of the first one's gradients)
        "fwd_accum_peak_gb": _get(r, "memory.phases_gb.forward_accum.peak"),
        "bwd_accum_peak_gb": _get(r, "memory.phases_gb.backward_accum.peak"),
        "fwd_accum_start_gb": _get(r, "memory.phases_gb.forward_accum.start"),
        "alloc_conf": c.get("alloc_conf") or _get(c, "tags.alloc_conf"),
        "expandable_segments": _get(r, "allocator.expandable_segments"),  # verified in force (None: not recorded)
        "params_gb": _gb(state.get("params")), "grads_gb": _gb(state.get("grads")),
        "optim_gb": _gb(state.get("optimizer")),
        "params_cpu_gb": _gb(state.get("params"), "cpu"), "optim_cpu_gb": _gb(state.get("optimizer"), "cpu"),
        "pred_peak_gb": pred.get("peak"), "pred_persistent_gb": pred.get("persistent"),
        "pred_activations_gb": pred.get("activations"), "pred_logits_gb": pred.get("logits"),
        "pred_transient_gb": pred.get("transient_fwd_bwd"), "pred_weights_gb": pred.get("weights"),
        "pred_grads_gb": pred.get("grads"), "pred_optimizer_gb": pred.get("optimizer"),
        "pred_master_gb": pred.get("master"), "pred_cpu_gb": pred.get("cpu_offloaded"),
        "pred_opt_temp_gb": pred.get("transient_opt"),
        "pred_opt_step_gb": (pred.get("persistent") or 0) + (pred.get("transient_opt") or 0) if pred else None,
        "pred_fwd_bwd_gb": pred.get("fwd_bwd_peak"), "pred_grads_live_gb": pred.get("grads_live_fwd_bwd"),
        "pred_fwd_gb": pred.get("fwd_peak"), "pred_bwd_gb": pred.get("bwd_phase_peak", pred.get("bwd_peak")),
        "pred_peak_asrun_gb": asrun.get("peak"),
        # host RAM (common/hostmem.py, since E7): rank 0's peak RSS, the sum over ranks, and the
        # container's footprint during the run (cgroup peak - baseline, sampled on local rank 0)
        "host_rss_peak_gb": _get(r, "host_memory.rss_peak_gb"),
        "host_rss_sum_gb": _host_rss_sum(r),
        "host_cgroup_delta_gb": _get(r, "host_memory.cgroup.delta_gb"),
        "host_cgroup_peak_gb": _get(r, "host_memory.cgroup.peak_gb"),
        "host_limit_gb": _get(r, "host_memory.cgroup.limit_gb"),
        "final_loss": (r.get("losses") or [None])[-1],
        "pod_id": _get(r, "env.pod_id"), "pod_type": _get(r, "env.pod_type"),
        "gpu": _get(r, "env.gpu_name"), "git_commit": _get(r, "env.git_commit"),
        "losses": r.get("losses"), "grad_norms": r.get("grad_norms"),
    }
    # HFU recomputed with the current hardware-FLOP count (common/metrics.py), like the memory
    # prediction above; the value computed at run time stays in hfu_*_asrun.
    hf = current_hardware_flops(r)
    for which in ("datasheet", "calibrated"):
        row[f"hfu_{which}_asrun"] = row[f"hfu_{which}"]
        peak = _get(r, f"flops.peak_tflops.{which}")
        if hf and peak and row["tokens_per_s"]:
            row[f"hfu_{which}"] = hf * row["tokens_per_s"] / (peak * 1e12 * (row["world"] or 1))
    # cost (derived metric): $ per million tokens at this pod's hourly price
    price = price_per_gpu_hr(row["gpu"])
    tps = row["tokens_per_s"]
    row["usd_per_mtok"] = (price * (row["world"] or 1) / (tps * 3600) * 1e6) if price and tps else None
    # GPU clocks / temperature during the measured steps (common/telemetry.py; checks that short runs are not flattered by a cool GPU)
    tel = _get(r, "gpu_telemetry.measure") or {}
    row["sm_clock_median_mhz"] = _get(tel, "sm_clock_mhz.median")
    row["sm_clock_min_mhz"] = _get(tel, "sm_clock_mhz.min")
    row["temp_max_c"] = _get(tel, "temperature_c.max")
    row["power_mean_w"] = _get(tel, "power_w.mean")
    row["throttle"] = ",".join(tel.get("throttle_reasons") or []) or None
    for k, v in (c.get("tags") or {}).items():
        row.setdefault(f"tag_{k}", v)
    return row


def load_results(exp_dir: str | Path, probes: bool = False) -> pd.DataFrame:
    exp_dir = Path(exp_dir)
    folder = exp_dir / "results" / ("probes" if probes else "")
    rows = []
    for p in sorted(folder.glob("*.json")):
        if p.name.endswith("__search.json") or p.name.endswith(".config.json"):
            continue
        try:
            rows.append(flatten(json.loads(p.read_text())))
        except json.JSONDecodeError:
            print(f"warning: unreadable {p}")
    df = pd.DataFrame(rows)
    non_numeric = {"name", "variant", "status", "model", "precision", "checkpointing", "parallel", "optimizer", "fused_adam",
                   "attention", "alloc_conf", "pod_id", "pod_type", "gpu", "git_commit", "losses", "grad_norms", "throttle"}
    for col in df.columns:
        if col not in non_numeric and not col.startswith("tag_"):
            df[col] = pd.to_numeric(df[col], errors="coerce")  # None -> NaN so plots never see None
    return df


def load_searches(exp_dir: str | Path) -> pd.DataFrame:
    rows = []
    for p in sorted((Path(exp_dir) / "results").glob("*__search.json")):
        s = json.loads(p.read_text())
        c = s["config"]
        rows.append({"name": s["name"], "variant": _get(c, "tags.variant"), "param": s["param"],
                     "max_fit": s["max_fit"], "model": c.get("model"), "precision": c.get("precision"),
                     "checkpointing": c.get("checkpointing"), "parallel": c.get("parallel"),
                     "optimizer": c.get("optimizer"), "micro_batch": c.get("micro_batch"),
                     "probes": s["probes"]})
    return pd.DataFrame(rows)


def ok(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["status"] == "ok"] if len(df) else df


def rel(path: Path) -> str:
    """Path relative to the repo when inside it (for log lines), else as given."""
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def savefig(fig, exp_dir: str | Path, name: str) -> Path:
    out = Path(exp_dir) / "plots" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"  plot  {rel(out)}")
    return out


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1e4 else f"{v:,.0f}"
    return str(v)


def markdown_table(df: pd.DataFrame, cols: Iterable[str], headers: Iterable[str] | None = None) -> str:
    cols = list(cols)
    headers = list(headers or cols)
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_fmt(row.get(c)) for c in cols) + " |")
    return "\n".join(lines)


def write_table(df: pd.DataFrame, exp_dir: str | Path, name: str, cols, headers=None, title: str = "") -> Path:
    out = Path(exp_dir) / "results" / f"{name}.md"
    text = (f"### {title}\n\n" if title else "") + markdown_table(df, cols, headers) + "\n"
    out.write_text(text)
    print(f"  table {rel(out)}")
    return out


def model_order(models: Iterable[str]) -> list[str]:
    """Sort Pythia names by size (pythia-160m < pythia-1b < pythia-1.4b ...)."""
    def size(m: str) -> float:
        s = m.split("-")[-1].lower()
        mult = 1e9 if s.endswith("b") else 1e6 if s.endswith("m") else 1
        try:
            return float(s[:-1]) * mult
        except ValueError:
            return 0.0
    return sorted(set(models), key=size)


def loss_comparison(df: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Max |loss - reference loss| and max relative grad-norm difference per run (correctness)."""
    ref = df[df["name"] == reference]
    if ref.empty:
        return pd.DataFrame()
    ref_l, ref_g = ref.iloc[0]["losses"], ref.iloc[0]["grad_norms"]
    rows = []
    for _, r in df.iterrows():
        n = min(len(r["losses"] or []), len(ref_l or []))
        dl = max((abs(a - b) for a, b in zip(r["losses"][:n], ref_l[:n])), default=None)
        dg = None
        if r["grad_norms"] and ref_g:
            m = min(len(r["grad_norms"]), len(ref_g))
            dg = max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(r["grad_norms"][:m], ref_g[:m]))
        rows.append({"name": r["name"], "steps": n, "max_abs_loss_diff": dl, "max_rel_gradnorm_diff": dg,
                     "final_loss": r["final_loss"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# repeats and trade-offs
# ----------------------------------------------------------------------------------------------
REPEAT_SUFFIX = re.compile(r"_r\d+$")
REPEAT_MEDIAN_COLS = ["median_s", "iqr_s", "cv", "tokens_per_s", "tokens_per_s_per_gpu", "mfu_datasheet",
                      "mfu_calibrated", "hfu_datasheet", "hfu_calibrated", "peak_alloc_gb", "peak_reserved_gb",
                      "usd_per_mtok", "sm_clock_median_mhz", "temp_max_c"]


def collapse_repeats(df: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration: runs named ``<name>_r1``, ``_r2``... (``repeats:`` in a sweep
    YAML) are merged into ``<name>`` with the median of each timing / memory column, plus
    ``n_repeats`` and ``repeat_spread`` = (max - min) / median of the step time."""
    if df.empty:
        return df
    base = df["name"].str.replace(REPEAT_SUFFIX, "", regex=True)
    rows = []
    for name, g in df.groupby(base, sort=False):
        good = g[g["status"] == "ok"]
        row = (good if len(good) else g).iloc[0].copy()
        row["name"] = name
        row["n_repeats"] = len(good)
        row["repeat_spread"] = None
        if len(good):
            for col in REPEAT_MEDIAN_COLS:
                if col in good:
                    row[col] = good[col].median()
            if len(good) > 1 and good["median_s"].median():
                row["repeat_spread"] = (good["median_s"].max() - good["median_s"].min()) / good["median_s"].median()
        rows.append(row)
    out = pd.DataFrame(rows).reset_index(drop=True)
    out["repeat_spread"] = pd.to_numeric(out["repeat_spread"], errors="coerce")
    return out


def add_tradeoff(df: pd.DataFrame, ref_variant: str, by: list[str]) -> pd.DataFrame:
    """Memory saved per % of throughput lost, relative to ``ref_variant`` within each ``by`` group
    ("memory saved per % throughput lost"). Adds:
      mem_saved_gb        reference peak - this peak (GB, positive = saves memory)
      tput_change_pct     100 · (tokens/s / reference tokens/s - 1)   (negative = slower)
      gb_per_pct_lost     mem_saved_gb / -tput_change_pct, only when the run is slower by > 0.5%
      tradeoff            text label: "free" (saves memory, no slowdown), "costs memory", or the ratio
    """
    out = df.copy()
    for col in ("mem_saved_gb", "tput_change_pct", "gb_per_pct_lost"):
        out[col] = float("nan")
    out["tradeoff"] = None
    good = out["status"] == "ok"
    for _, g in out[good].groupby(by, dropna=False):
        ref = g[g["variant"] == ref_variant]
        if ref.empty:
            continue
        rp, rt = ref.iloc[0]["peak_alloc_gb"], ref.iloc[0]["tokens_per_s"]
        for i, r in g.iterrows():
            saved = rp - r["peak_alloc_gb"]
            change = 100 * (r["tokens_per_s"] / rt - 1) if rt else float("nan")
            out.at[i, "mem_saved_gb"] = saved
            out.at[i, "tput_change_pct"] = change
            if r["variant"] == ref_variant:
                out.at[i, "tradeoff"] = "reference"
            elif saved <= 0:
                out.at[i, "tradeoff"] = "costs memory" if saved < -0.05 else "no saving"
            elif change > -0.5:
                out.at[i, "tradeoff"] = "free"
            else:
                out.at[i, "gb_per_pct_lost"] = saved / -change
                out.at[i, "tradeoff"] = f"{saved / -change:.2f} GB per %"
    return out
