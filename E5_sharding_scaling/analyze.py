"""E5 analysis: per-GPU memory under sharding, scaling efficiency, exposed communication.

    uv run python E5_sharding_scaling/analyze.py

Outputs:
  plots/memory_by_mode.png    per-GPU peak memory per mode and GPU count (bars) vs prediction (ticks)
  plots/model_state.png       measured per-GPU weights + grads + optimizer vs the ZeRO formulas
  plots/strong_scaling.png    strong-scaling efficiency T(1)/(p·T(p)) per mode
  plots/weak_scaling.png      weak-scaling efficiency T(1)/T(p) per mode
  plots/time_breakdown.png    compute / exposed comm / idle per step (traces)
  results/memory.md           peak and model state per mode vs prediction (incl. GB saved vs DDP)
  results/phases.md           forward / backward / optimizer-step peaks vs the model's three branches
  results/scaling.md          step time, speedup, efficiency, Karp-Flatt serial fraction, repeats
  results/scaling_memory.md   peak memory of the scaling runs (accumulation: FSDP's unsharded gradients)
  results/comm_fit.md         alpha-beta fit of every collective on this pod (common/comm_model.py)
  results/comm_model.md       predicted communication per step vs the traces and vs scaling overhead
  results/exposed_comm.md, results/correctness.md
  + profiling evidence, nsys tables and long-run validation (common/profile_report.py)
Runs repeated 3x (``repeats: 3``) are reported as the median of the repeats, with their spread.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import analysis as A
from common import comm_model as CM
from common import profile_report as R
from common import trace_analysis
from common.model import count_params

EXP = Path(__file__).resolve().parent
LABEL = "E5"  # table-title prefix; E6_interconnect/analyze.py reuses this module for its A100 runs
MODES = ["ddp", "ddp_fused", "zero1", "fsdp_grad_op", "fsdp_full", "fsdp_offload"]


def _mode_of(variant: str) -> str:
    for prefix in ("strong_", "weak_", "prof_gb8_", "prof_"):
        variant = variant.removeprefix(prefix)
    return variant


def memory_plots(plt, df: pd.DataFrame, exp: Path) -> None:
    mem = df[df["variant"].isin(MODES)].copy()
    if mem.empty:
        return
    mem = A.add_tradeoff(mem, "ddp", ["model", "world"])
    mem["state_gb"] = mem[["params_gb", "grads_gb", "optim_gb"]].sum(axis=1, min_count=1)
    for value, pred, ylabel, title, fname in (
        ("peak_alloc_gb", "pred_peak_gb", "GB per GPU (peak allocated)", "Per-GPU peak memory by sharding mode",
         "memory_by_mode"),
        ("state_gb", "pred_persistent_gb", "GB per GPU (weights + grads + optimizer)",
         "Per-GPU model state vs ZeRO formulas", "model_state"),
    ):
        models = A.model_order(mem["model"])
        fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4), squeeze=False, sharey=True)
        for ax, model in zip(axes[0], models):
            s = mem[mem["model"] == model]
            worlds = sorted(s["world"].unique())
            w = 0.8 / max(1, len(worlds))
            for j, p in enumerate(worlds):
                sp = s[s["world"] == p].set_index("variant").reindex(MODES)
                xs = np.arange(len(MODES)) + (j - (len(worlds) - 1) / 2) * w
                ax.bar(xs, sp[value], w, color=A.PALETTE[j], label=f"p={p}", edgecolor=A.SURFACE)
                ax.scatter(xs, sp[pred], marker="_", s=150, color=A.INK, zorder=3,
                           label="predicted" if j == 0 else None)
                for x, st in zip(xs, sp["status"]):
                    if st == "oom":
                        ax.text(x, 0.3, "OOM", rotation=90, ha="center", fontsize=8)
            ax.set_xticks(np.arange(len(MODES)), MODES, rotation=20)
            ax.set_title(model)
            ax.axhline(24, color=A.INK_2, linestyle=":", linewidth=1)
        axes[0][0].set_ylabel(ylabel)
        axes[0][0].legend()
        fig.suptitle(title)
        A.savefig(fig, exp, fname)
    mem["peak_err_gb"] = mem["peak_alloc_gb"] - mem["pred_peak_gb"]
    A.write_table(
        mem.sort_values(["model", "world", "variant"]), exp, "memory",
        ["model", "variant", "world", "status", "peak_alloc_gb", "pred_peak_gb", "peak_err_gb", "params_gb",
         "grads_gb", "optim_gb", "optim_cpu_gb", "pred_persistent_gb", "pred_cpu_gb", "median_s",
         "tokens_per_s_per_gpu", "mem_saved_gb", "tput_change_pct", "tradeoff", "usd_per_mtok"],
        ["model", "mode", "p", "status", "peak GB", "pred GB", "meas − pred", "weights GB", "grads GB", "optim GB",
         "optim on CPU GB", "pred state GB", "pred on CPU GB", "step s", "tokens/s/GPU", "GB saved vs DDP",
         "throughput Δ % vs DDP", "trade-off", "$ / M tokens"],
        title=f"{LABEL}: per-GPU memory under sharding (BF16 AMP, full checkpointing, micro-batch 1, no accumulation)",
    )
    # Which moment sets the peak: forward (inside the loss), start of backward, or the optimizer step
    ok = A.ok(mem)
    if not ok.empty:
        A.write_table(
            ok.sort_values(["model", "world", "variant"]), exp, "phases",
            ["model", "variant", "world", "fwd_start_gb", "fwd_peak_gb", "pred_fwd_gb", "bwd_peak_gb", "pred_bwd_gb",
             "opt_peak_gb", "pred_opt_step_gb", "peak_alloc_gb", "pred_peak_gb"],
            ["model", "mode", "p", "fwd start GB", "fwd peak", "pred fwd", "bwd peak", "pred bwd", "opt-step peak",
             "pred opt step", "peak", "pred peak"],
            title=f"{LABEL}: phase peaks vs the memory model's three branches (rank 0)",
        )


def karp_flatt(speedup: float, p: int) -> float | None:
    """Experimentally determined serial fraction e = (1/S - 1/p) / (1 - 1/p) (Karp & Flatt, 1990)."""
    if p <= 1 or not speedup:
        return None
    return (1 / speedup - 1 / p) / (1 - 1 / p)


def scaling_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (strong / weak, mode, p): median of the repeats, efficiency, speedup, Karp-Flatt."""
    rows = []
    for kind, prefix in (("strong", "strong_"), ("weak", "weak_")):
        s = A.collapse_repeats(A.ok(df[df["variant"].fillna("").str.startswith(prefix)]))
        if s.empty:
            continue
        for v in sorted(s["variant"].unique()):
            mode = v.removeprefix(prefix)
            sv = s[s["variant"] == v].sort_values("world")
            if 1 not in set(sv["world"]):
                continue
            t1 = sv[sv["world"] == 1]["median_s"].iloc[0]
            for _, r in sv.iterrows():
                t, p = r["median_s"], int(r["world"])
                e = t1 / (p * t) if kind == "strong" else t1 / t
                speedup = t1 / t if kind == "strong" else p * t1 / t  # weak: scaled speedup
                rows.append({"kind": kind, "mode": mode, "variant": v, "p": p, "grad_accum": r.get("grad_accum"),
                             "median_s": t, "t1_s": t1, "efficiency": e, "speedup": speedup,
                             "karp_flatt": karp_flatt(speedup, p) if kind == "strong" else None,
                             "tokens_per_s": r.get("tokens_per_s"), "n_repeats": r.get("n_repeats"),
                             "repeat_spread_pct": 100 * r["repeat_spread"] if pd.notna(r.get("repeat_spread")) else None,
                             "usd_per_mtok": r.get("usd_per_mtok")})
    return pd.DataFrame(rows)


def scaling_plots(plt, df: pd.DataFrame, exp: Path) -> pd.DataFrame:
    out = scaling_table(df)
    rows = out.to_dict("records")
    for kind in (("strong", "weak") if not out.empty else ()):
        sk = out[out["kind"] == kind]
        if sk.empty:
            continue
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for mode in sorted(sk["mode"].unique()):
            sv = sk[sk["mode"] == mode].sort_values("p")
            ax.plot(sv["p"], sv["efficiency"], "-o", color=A.color_for(mode), label=mode)
        ax.axhline(1.0, color=A.INK_2, linewidth=1)
        ax.set_xticks(sorted(sk["p"].unique()))
        ax.set_ylim(0, 1.15)
        ax.set_xlabel("GPUs (p)")
        ax.set_ylabel("efficiency")
        ax.set_title(f"{kind.capitalize()} scaling efficiency (Pythia-1B, BF16 AMP, full ckpt)")
        ax.legend()
        A.savefig(fig, exp, f"{kind}_scaling")
    out = pd.DataFrame(rows)
    if rows:
        A.write_table(out, exp, "scaling",
                      ["kind", "mode", "p", "grad_accum", "median_s", "tokens_per_s", "speedup", "efficiency",
                       "karp_flatt", "n_repeats", "repeat_spread_pct", "usd_per_mtok"],
                      ["scaling", "mode", "p", "accum k", "step s (median of repeats)", "tokens/s", "speedup",
                       "efficiency", "Karp–Flatt e", "repeats", "repeat spread %", "$ / M tokens"],
                      title=f"{LABEL}: scaling study (weak: scaled speedup p·T(1)/T(p))")
    # Memory of the scaling runs: under accumulation FSDP keeps unsharded FP32 gradients (common/memory_model.py)
    sm = A.collapse_repeats(df[df["variant"].fillna("").str.match(r"^(strong|weak)_")])
    if not sm.empty:
        sm = sm.copy()
        sm["pred_fwd_accum_start_gb"] = sm[["pred_weights_gb", "pred_optimizer_gb", "pred_master_gb",
                                            "pred_grads_live_gb"]].sum(axis=1, min_count=1)
        A.write_table(sm.sort_values(["variant", "world"]), exp, "scaling_memory",
                      ["variant", "world", "grad_accum", "status", "peak_alloc_gb", "pred_peak_gb",
                       "fwd_accum_start_gb", "pred_fwd_accum_start_gb", "pred_grads_live_gb"],
                      ["run", "p", "accum k", "status", "peak GB", "pred GB", "2nd micro-batch fwd start GB",
                       "pred", "pred live grads GB"],
                      title=f"{LABEL}: peak memory of the scaling runs (accumulation)")
    return out


def _profile_rows(exp: Path) -> pd.DataFrame:
    """Exposed communication per profiled run, from the pod-side summaries (profiles/*.profile.json,
    key "comm"); falls back to raw traces if only those are present."""
    rows = []
    for f in sorted((exp / "profiles").glob("prof_*rank0.profile.json")):
        comm = json.loads(f.read_text()).get("comm")
        if comm:
            rows.append({**comm, "run": f.name.split("_rank")[0].removeprefix("prof_")})
    if not rows:
        for t in sorted((exp / "profiles" / "raw").glob("prof_*rank0.trace.json")):
            r = trace_analysis.analyze(t)
            r["run"] = t.name.split("_rank")[0].removeprefix("prof_")
            rows.append(r)
    return pd.DataFrame(rows)


def trace_plots(plt, exp: Path, tb: pd.DataFrame) -> None:
    if tb.empty:
        return
    tb = tb.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(tb)), 4))
    parts = [("compute_ms_per_step", "compute", A.PALETTE[0]),
             ("exposed_comm_ms_per_step", "exposed comm", A.PALETTE[7]),
             ("gpu_idle_ms_per_step", "GPU idle", A.PREDICTED)]
    bottom = np.zeros(len(tb))
    for col, label, color in parts:
        vals = tb[col].fillna(0).to_numpy()
        ax.bar(tb["run"], vals, bottom=bottom, color=color, label=label, edgecolor=A.SURFACE, linewidth=1.5)
        bottom += vals
    for i, r in tb.iterrows():
        if r["exposed_comm_frac_of_step"] is not None:
            ax.text(i, bottom[i] * 1.01, f"{100 * r['exposed_comm_frac_of_step']:.0f}% exposed", ha="center",
                    va="bottom", fontsize=8)
    ax.tick_params(axis="x", rotation=20)
    ax.set_ylabel("ms per step (rank 0)")
    ax.set_title("Where the step time goes (profiled steps; target exposed comm ≤ 5–10%)")
    ax.legend()
    A.savefig(fig, exp, "time_breakdown")
    A.write_table(tb, exp, "exposed_comm",
                  ["run", "step_ms", "compute_ms_per_step", "comm_ms_per_step", "overlapped_comm_ms_per_step",
                   "exposed_comm_ms_per_step", "exposed_comm_frac_of_step", "comm_overlap_frac", "gpu_idle_ms_per_step"],
                  ["run", "step ms", "compute ms", "comm ms", "overlapped ms", "exposed ms", "exposed frac",
                   "overlap frac", "idle ms"], title=f"{LABEL}: exposed communication (torch.profiler traces)")


# ----------------------------------------------------------------------------------------------
# alpha-beta model (common/comm_model.py)
# ----------------------------------------------------------------------------------------------
def comm_fits(df: pd.DataFrame, root: Path | None = None) -> dict[int, dict[str, CM.AlphaBeta]]:
    """alpha-beta fits per GPU count, from the comm_bench JSON of the pod that ran E5."""
    root = root or A.REPO_ROOT
    pods = [p for p in df["pod_id"].dropna().unique()] if "pod_id" in df else []
    out: dict[int, dict[str, CM.AlphaBeta]] = {}
    for pod in pods:
        for f in sorted(root.glob(f"hardware/*/{pod}/comm_p*.json")):
            fits = CM.load_fits(f)
            if fits:
                out[next(iter(fits.values())).world] = fits
    return out


def comm_model_rows(fits: dict[int, dict[str, CM.AlphaBeta]], scaling: pd.DataFrame,
                    prof: pd.DataFrame) -> list[dict]:
    """alpha-beta prediction (no overlap) vs (1) the NCCL time in the profiled runs and (2) the
    strong-scaling overhead T(p) - T(1)/p."""
    pc = count_params("pythia-1b")
    rows = []
    # (1) profiled runs: predicted NCCL time vs NCCL kernel time in the trace (which also includes
    #     time spent waiting for the other rank, so it is an upper bound on transfer time)
    for _, r in prof.iterrows():
        run = str(r["run"])
        p = int(run.rsplit("_p", 1)[1]) if "_p" in run else None
        name = run.rsplit("_p", 1)[0]
        k = 8 // p if name.startswith("gb8_") and p else 1
        mode = _mode_of("prof_" + name)
        reduce_every = mode.endswith("_reduce")
        par = mode.removesuffix("_reduce")
        if p not in fits:
            continue
        colls = CM.collectives(par, pc, k, reduce_every_micro=reduce_every)
        pred = CM.predict_s(fits[p], colls)
        rows.append({"source": "profile", "run": run, "p": p, "grad_accum": k,
                     "bus_gb_per_step": CM.bus_bytes(colls, p) / 1e9,
                     "pred_comm_ms": pred * 1e3 if pred is not None else None,
                     "meas_comm_ms": r.get("comm_ms_per_step"), "meas_exposed_ms": r.get("exposed_comm_ms_per_step"),
                     "meas_step_ms": r.get("step_ms")})
    # (2) strong scaling: overhead over ideal, T(p) - T(1)/p, vs predicted communication.
    #     No overlap -> overhead ~ predicted comm; perfect overlap -> overhead ~ 0.
    if not scaling.empty:
        for _, r in scaling[(scaling["kind"] == "strong") & (scaling["p"] > 1)].iterrows():
            p = int(r["p"])
            k = int(r["grad_accum"]) if pd.notna(r["grad_accum"]) else 8 // p
            if p not in fits:
                continue
            mode = r["mode"]
            colls = CM.collectives(mode.removesuffix("_reduce"), pc, k, reduce_every_micro=mode.endswith("_reduce"))
            pred = CM.predict_s(fits[p], colls)
            overhead = r["median_s"] - r["t1_s"] / p
            rows.append({"source": "strong scaling", "run": f"{r['variant']}_p{p}", "p": p, "grad_accum": k,
                         "bus_gb_per_step": CM.bus_bytes(colls, p) / 1e9,
                         "pred_comm_ms": pred * 1e3 if pred is not None else None,
                         "meas_step_ms": r["median_s"] * 1e3, "ideal_step_ms": r["t1_s"] / p * 1e3,
                         "overhead_ms": overhead * 1e3,
                         "overhead_over_pred": overhead / pred if pred else None})
    return rows


def comm_model_tables(df: pd.DataFrame, exp: Path, scaling: pd.DataFrame, prof: pd.DataFrame,
                      root: Path | None = None) -> None:
    fits = comm_fits(df, root)
    if not fits:
        print("no comm_bench results for this pod (hardware/<type>/<pod>/comm_p*.json): alpha-beta tables skipped")
        return
    A.write_table(pd.DataFrame([{"p": p, "op": f.op, "alpha_us": f.alpha_s * 1e6, "algbw_gbps": f.algbw_gbps,
                                 "busbw_gbps": f.busbw_gbps} for p, fs in sorted(fits.items()) for f in fs.values()]),
                  exp, "comm_fit", ["p", "op", "alpha_us", "algbw_gbps", "busbw_gbps"],
                  ["p", "collective", "α (µs)", "1/β = algbw (GB/s)", "bus bw (GB/s)"],
                  title=f"{LABEL}: alpha-beta fit of each collective (comm_bench on this pod)")
    rows = comm_model_rows(fits, scaling, prof)
    if rows:
        A.write_table(pd.DataFrame(rows), exp, "comm_model",
                      ["source", "run", "p", "grad_accum", "bus_gb_per_step", "pred_comm_ms", "meas_comm_ms",
                       "meas_exposed_ms", "meas_step_ms", "ideal_step_ms", "overhead_ms", "overhead_over_pred"],
                      ["source", "run", "p", "accum k", "GB on the bus / step / GPU", "pred comm ms (α-β, no overlap)",
                       "NCCL kernel ms (trace)", "exposed ms (trace)", "step ms", "ideal T(1)/p ms",
                       "overhead ms", "overhead / pred comm"],
                      title=f"{LABEL}: alpha-beta communication model vs measurements (Pythia-1B, BF16 AMP)")


def correctness_table(df: pd.DataFrame, exp: Path) -> None:
    corr = df[df["name"].str.startswith("corr_") & (df["status"] == "ok")]
    if corr.empty:
        return
    parts = []
    for label, ref, mask in (
        ("FP32, no ckpt", "corr_single", ~corr["name"].str.startswith("corr_bf16_")),
        ("BF16 AMP, full ckpt", "corr_bf16_single", corr["name"].str.startswith("corr_bf16_")),
    ):
        cmp = A.loss_comparison(corr[mask], ref)
        if not cmp.empty:
            cmp.insert(0, "set", label)
            parts.append(cmp)
    if parts:
        A.write_table(pd.concat(parts), exp, "correctness",
                      ["set", "name", "steps", "max_abs_loss_diff", "max_rel_gradnorm_diff", "final_loss"],
                      ["set", "run", "steps", "max abs Δloss vs single GPU", "max rel Δ grad-norm", "final loss"],
                      title="Correctness: every sharding mode vs one GPU on the same global batch "
                            "(the *_repeat rows are the noise floor)")


def main(exp: Path = EXP, root: Path | None = None) -> None:
    R.all_reports(exp)  # profiling evidence, memory timelines, nsys, long-run validation
    df = A.load_results(exp)
    if df.empty:
        print("no results yet")
        return
    mpl = A.style()
    plt = mpl.pyplot
    memory_plots(plt, df, exp)
    scaling = scaling_plots(plt, df, exp)
    prof = _profile_rows(exp)
    trace_plots(plt, exp, prof)
    comm_model_tables(df, exp, scaling, prof, root)
    correctness_table(df, exp)


if __name__ == "__main__":
    main()
