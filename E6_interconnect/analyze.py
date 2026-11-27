"""E6 analysis: the same sharded job over PCIe through the host (RTX 4090, E5) and NVLink (A100 SXM, E6).

    uv run python E6_interconnect/analyze.py             # after the session
    uv run python E6_interconnect/analyze.py --predict   # README section 2 predictions (no results needed)

E6's configs are E5's, unchanged apart from the 24.6 GB allocator cap, so the PCIe side
is E5's results and every comparison below pairs runs by name. First E5's full analysis runs on the
A100 results (tables titled "E6 (A100 NVLink)": memory, phases, scaling, comm_fit, comm_model,
exposed_comm, correctness, profiling, nsys, validation). Then the comparisons:

  plots/comm_busbw.png            collective bus bandwidth vs message size, per interconnect and p
  plots/strong_scaling_vs.png     strong-scaling efficiency, PCIe vs NVLink, per mode
  plots/weak_scaling_vs.png       weak-scaling efficiency, PCIe vs NVLink
  plots/network_roofline.png      achieved model TFLOP/s per GPU vs communication intensity
                                  (model FLOPs per byte each GPU puts on the bus), with each
                                  interconnect's roof min(compute, bus bandwidth x intensity)
  results/interconnect_comm.md    alpha-beta fit per collective and p, both interconnects, and the ratio
  results/scaling_vs.md           step time and efficiency per mode and p, both interconnects
  results/exposed_comm_vs.md      exposed / overlapped communication per profiled run, both interconnects
  results/comm_model_vs.md        strong-scaling overhead T(p) - T(1)/p vs the alpha-beta prediction
  results/memory_vs.md            per-GPU peak memory, A100 (capped) vs 4090: should agree
  results/network_roofline.md     the points of the network roofline
  results/predictions.md          the section-2 predictions (--predict)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import analysis as A
from common import comm_model as CM
from common.metrics import model_flops_per_token
from common.model import count_params

EXP = Path(__file__).resolve().parent
E5 = ROOT / "E5_sharding_scaling"
_spec = importlib.util.spec_from_file_location("e5_analyze", E5 / "analyze.py")
e5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e5)

PCIE = "PCIe via host (4× RTX 4090, E5)"
NVLINK = "NVLink (4× A100 SXM, E6)"
SIDES = ((PCIE, E5), (NVLINK, EXP))
HW_ROOT = ROOT  # where hardware/<type>/<pod>/comm_p*.json live (tests point it elsewhere)

# ----------------------------------------------------------------------------------------------
# Prediction inputs (README section 2, written before the session)
# ----------------------------------------------------------------------------------------------
# Step-time terms per micro-batch on Pythia-1B, BF16 AMP, full checkpointing, micro-batch 1:
# t_fb forward+backward, t_add in-place gradient add (accumulation), t_opt foreach AdamW step.
# RTX 4090: measured in E3 (E5's T(1) = 1.30 s matches 8 t_fb + 7 t_add + t_opt = 1.29 s).
# A100 SXM: estimated from the 4090 terms. GEMMs scale with the BF16 ceiling (4090 calibrated
# ~167 TFLOP/s, A100 expected ~270-290 of 312 datasheet) and memory-bound work with HBM bandwidth
# (0.94 -> ~1.7 TB/s achieved), so t_fb 0.14 -> ~0.085 s (range 0.075-0.095), t_add 13 -> ~6 ms,
# t_opt 81 -> ~40 ms (foreach AdamW ran at 38% of the 4090's bandwidth, E4).
COMPUTE = {PCIE: {"t_fb": 0.140, "t_add": 0.013, "t_opt": 0.081},
           NVLINK: {"t_fb": 0.085, "t_add": 0.006, "t_opt": 0.040}}
# Placeholder NVLink collective model until comm_bench runs on the pod: A100 SXM has 12 NVLink-3
# links per GPU (300 GB/s per direction); NCCL's ring typically reaches ~200-240 GB/s bus bandwidth
# for large messages. 200 GB/s and alpha = 25 us for every collective.
NVLINK_PLACEHOLDER = {"busbw_gbps": 200.0, "alpha_us": 25.0}
STRONG_MODES = ("ddp", "fsdp_full", "fsdp_full_reduce", "fsdp_grad_op")
WEAK_MODES = ("ddp", "fsdp_full")


def placeholder_fits(p: int, busbw_gbps: float, alpha_us: float) -> dict[str, CM.AlphaBeta]:
    out = {}
    for op in CM.OPS:
        algbw = busbw_gbps / CM.BUS_FACTOR[op](p)
        out[op] = CM.AlphaBeta(op, p, alpha_us * 1e-6, 1.0 / (algbw * 1e9))
    return out


def compute_s(terms: dict, mode: str, p: int, k: int) -> float:
    """k t_fb + (k-1) t_add + t_opt / s; the optimizer step is sharded (s = p) except under DDP."""
    s = 1 if mode == "ddp" else p
    return k * terms["t_fb"] + (k - 1) * terms["t_add"] + terms["t_opt"] / s


def predict_rows(fits_by_p: dict[int, dict[str, CM.AlphaBeta]], terms: dict, label: str) -> list[dict]:
    pc = count_params("pythia-1b")
    rows = []
    for kind, modes, k_of, t1_k in (("strong", STRONG_MODES, lambda p: 8 // p, 8),
                                    ("weak", WEAK_MODES, lambda p: 4, 4)):
        for mode in modes:
            t1 = compute_s(terms, mode, 1, t1_k)
            for p in (2, 4):
                if p not in fits_by_p:
                    continue
                k = k_of(p)
                colls = CM.collectives(mode.removesuffix("_reduce"), pc, k,
                                       reduce_every_micro=mode.endswith("_reduce"))
                comm = CM.predict_s(fits_by_p[p], colls) or 0.0
                comp = compute_s(terms, mode, p, k)
                t_lo, t_hi = max(comp, comm), comp + comm  # perfect overlap .. no overlap
                eff = (lambda t: t1 / (p * t)) if kind == "strong" else (lambda t: t1 / t)
                rows.append({"interconnect": label, "kind": kind, "mode": mode, "p": p, "k": k, "t1_s": t1,
                             "compute_s": comp, "comm_s": comm, "comm_over_compute": comm / comp,
                             "bus_gb": CM.bus_bytes(colls, p) / 1e9, "t_lo_s": t_lo, "t_hi_s": t_hi,
                             "eff_hi": eff(t_lo), "eff_lo": eff(t_hi)})
    return rows


def predict() -> pd.DataFrame:
    """Section-2 predictions: E5's measured fits for PCIe (the same model that predicted E5 within
    4-25%), the placeholder for NVLink."""
    e5df = A.load_results(E5)
    pcie_fits = e5.comm_fits(e5df, HW_ROOT) if not e5df.empty else {}
    nv_fits = {p: placeholder_fits(p, **NVLINK_PLACEHOLDER) for p in (2, 4)}
    rows = predict_rows(pcie_fits, COMPUTE[PCIE], PCIE) + predict_rows(nv_fits, COMPUTE[NVLINK], NVLINK)
    df = pd.DataFrame(rows)
    A.write_table(df, EXP, "predictions",
                  ["interconnect", "kind", "mode", "p", "k", "bus_gb", "t1_s", "compute_s", "comm_s",
                   "comm_over_compute", "t_lo_s", "t_hi_s", "eff_lo", "eff_hi"],
                  ["interconnect", "scaling", "mode", "p", "accum k", "GB on the bus / step / GPU", "T(1) s",
                   "compute s", "comm s (α-β, no overlap)", "comm / compute", "T(p) s, full overlap",
                   "T(p) s, no overlap", "efficiency (no overlap)", "efficiency (full overlap)"],
                  title="E6 predictions (written before the session): Pythia-1B, BF16 AMP, full checkpointing. "
                        "PCIe: E5's measured alpha-beta fits; NVLink: placeholder 200 GB/s bus bandwidth, 25 us")
    return df


# ----------------------------------------------------------------------------------------------
# Comparisons (after the session)
# ----------------------------------------------------------------------------------------------
def _results(exp: Path) -> pd.DataFrame:
    return A.load_results(exp)


def comm_frames(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Raw comm_bench rows of the pods that produced each side's results."""
    rows = []
    for label, df in dfs.items():
        pods = df["pod_id"].dropna().unique() if not df.empty and "pod_id" in df else []
        for pod in pods:
            for f in sorted(HW_ROOT.glob(f"hardware/*/{pod}/comm_p*.json")):
                d = json.loads(f.read_text())
                for r in d["rows"]:
                    rows.append({**r, "interconnect": label, "world": int(d["world"]), "pod_id": pod})
    return pd.DataFrame(rows)


def comm_tables(plt, dfs: dict[str, pd.DataFrame]) -> dict[str, dict[int, dict[str, CM.AlphaBeta]]]:
    fits = {label: e5.comm_fits(df, HW_ROOT) if not df.empty else {} for label, df in dfs.items()}
    raw = comm_frames(dfs)
    if not raw.empty:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
        for ax, op in zip(axes, CM.OPS):
            for i, ((label, world), sub) in enumerate(raw[raw["op"] == op].groupby(["interconnect", "world"])):
                sub = sub.groupby("bytes", as_index=False).median(numeric_only=True)
                ax.plot(sub["bytes"], sub["busbw_gbps"], "-o" if label == NVLINK else "--s", markersize=3,
                        color=A.PALETTE[i % 8], label=f"{'NVLink' if label == NVLINK else 'PCIe'} p={world}")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title(op)
            ax.set_xlabel("message bytes")
        axes[0].set_ylabel("bus bandwidth GB/s (log)")
        axes[0].legend(fontsize=8)
        fig.suptitle("Collective bus bandwidth: PCIe through the host (RTX 4090) vs NVLink (A100 SXM)")
        A.savefig(fig, EXP, "comm_busbw")
    rows = []
    for p in (2, 4):
        for op in CM.OPS:
            a, b = (fits.get(PCIE, {}).get(p, {}).get(op), fits.get(NVLINK, {}).get(p, {}).get(op))
            if a is None and b is None:
                continue
            rows.append({"p": p, "op": op,
                         "pcie_alpha_us": a.alpha_s * 1e6 if a else None, "pcie_busbw": a.busbw_gbps if a else None,
                         "nv_alpha_us": b.alpha_s * 1e6 if b else None, "nv_busbw": b.busbw_gbps if b else None,
                         "busbw_ratio": b.busbw_gbps / a.busbw_gbps if a and b else None})
    if rows:
        A.write_table(pd.DataFrame(rows), EXP, "interconnect_comm",
                      ["p", "op", "pcie_alpha_us", "pcie_busbw", "nv_alpha_us", "nv_busbw", "busbw_ratio"],
                      ["p", "collective", "PCIe α µs", "PCIe bus bw GB/s", "NVLink α µs", "NVLink bus bw GB/s",
                       "NVLink / PCIe bandwidth"],
                      title="Alpha-beta fit per collective (comm_bench, BF16, 8 KB-1 GB): PCIe vs NVLink")
    return fits


def scaling_tables(plt, dfs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    sc = {label: e5.scaling_table(df) if not df.empty else pd.DataFrame() for label, df in dfs.items()}
    both = [s.assign(interconnect=label) for label, s in sc.items() if not s.empty]
    if not both:
        return sc
    allsc = pd.concat(both, ignore_index=True)
    for kind in ("strong", "weak"):
        sk = allsc[allsc["kind"] == kind]
        if sk.empty:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        for (label, mode), sub in sk.groupby(["interconnect", "mode"]):
            sub = sub.sort_values("p")
            ax.plot(sub["p"], sub["efficiency"], "-o" if label == NVLINK else "--s", color=A.color_for(mode),
                    label=f"{mode}, {'NVLink' if label == NVLINK else 'PCIe'}")
        ax.axhline(1.0, color=A.INK_2, linewidth=1)
        ax.set_xticks(sorted(sk["p"].unique()))
        ax.set_ylim(0, 1.15)
        ax.set_xlabel("GPUs (p)")
        ax.set_ylabel(f"{kind}-scaling efficiency")
        ax.set_title(f"Same job, two interconnects: {kind} scaling (Pythia-1B, BF16 AMP, full ckpt)")
        ax.legend(fontsize=7, ncol=2)
        A.savefig(fig, EXP, f"{kind}_scaling_vs")
    piv = allsc.pivot_table(index=["kind", "mode", "p"], columns="interconnect",
                            values=["median_s", "t1_s", "efficiency"], aggfunc="first")
    piv.columns = [f"{v}_{'nv' if ic == NVLINK else 'pcie'}" for v, ic in piv.columns]
    piv = piv.reset_index()
    if {"efficiency_nv", "efficiency_pcie"} <= set(piv.columns):
        piv["eff_ratio"] = piv["efficiency_nv"] / piv["efficiency_pcie"]
    cols = ["kind", "mode", "p", "t1_s_pcie", "median_s_pcie", "efficiency_pcie", "t1_s_nv", "median_s_nv",
            "efficiency_nv", "eff_ratio"]
    A.write_table(piv.reindex(columns=cols), EXP, "scaling_vs", cols,
                  ["scaling", "mode", "p", "PCIe T(1) s", "PCIe T(p) s", "PCIe efficiency", "NVLink T(1) s",
                   "NVLink T(p) s", "NVLink efficiency", "efficiency NVLink / PCIe"],
                  title="Scaling: PCIe (E5) vs NVLink (E6), median of 3 repeats; compare efficiencies, "
                        "not step times (the A100 also computes faster)")
    return sc


def exposed_tables() -> None:
    parts = []
    for label, exp in SIDES:
        prof = e5._profile_rows(exp)
        if not prof.empty:
            parts.append(prof.assign(interconnect="NVLink" if label == NVLINK else "PCIe"))
    if not parts:
        return
    tb = pd.concat(parts, ignore_index=True).sort_values(["run", "interconnect"])
    A.write_table(tb, EXP, "exposed_comm_vs",
                  ["run", "interconnect", "step_ms", "compute_ms_per_step", "comm_ms_per_step",
                   "exposed_comm_ms_per_step", "exposed_comm_frac_of_step", "comm_overlap_frac",
                   "gpu_idle_ms_per_step"],
                  ["run", "interconnect", "step ms", "compute ms", "NCCL ms", "exposed ms", "exposed frac of step",
                   "overlapped frac of NCCL", "idle ms"],
                  title="Exposed communication, PCIe vs NVLink (torch.profiler, rank 0; target ≤ 5–10%)")


def comm_model_vs(fits: dict, sc: dict[str, pd.DataFrame]) -> None:
    parts = []
    for label, _exp in SIDES:
        f, s = fits.get(label) or {}, sc.get(label)
        if not f or s is None or s.empty:
            continue
        rows = e5.comm_model_rows(f, s, pd.DataFrame())
        parts.append(pd.DataFrame(rows).assign(interconnect="NVLink" if label == NVLINK else "PCIe"))
    if not parts:
        return
    tb = pd.concat(parts, ignore_index=True).sort_values(["run", "interconnect"])
    A.write_table(tb, EXP, "comm_model_vs",
                  ["run", "interconnect", "grad_accum", "bus_gb_per_step", "pred_comm_ms", "meas_step_ms",
                   "ideal_step_ms", "overhead_ms", "overhead_over_pred"],
                  ["run", "interconnect", "accum k", "GB on the bus / step / GPU", "pred comm ms (no overlap)",
                   "step ms", "ideal T(1)/p ms", "overhead ms", "overhead / pred"],
                  title="Strong-scaling overhead vs the alpha-beta model fitted on each pod's comm_bench "
                        "(overhead / pred ≈ 1: no overlap; ≈ 0: fully hidden)")


def memory_vs(dfs: dict[str, pd.DataFrame]) -> None:
    parts = {}
    for label, df in dfs.items():
        if df.empty:
            continue
        m = A.collapse_repeats(df[df["name"].str.match(r"^(ddp|zero1|fsdp|strong_|weak_)")])
        parts[label] = m.set_index("name")[["status", "peak_alloc_gb", "pred_peak_gb", "device_used_gb"]]
    if len(parts) < 2:
        return
    j = parts[PCIE].merge(parts[NVLINK], left_index=True, right_index=True, suffixes=("_pcie", "_nv")).reset_index()
    j["diff_gb"] = j["peak_alloc_gb_nv"] - j["peak_alloc_gb_pcie"]
    A.write_table(j.sort_values("name"), EXP, "memory_vs",
                  ["name", "status_pcie", "peak_alloc_gb_pcie", "status_nv", "peak_alloc_gb_nv", "diff_gb",
                   "pred_peak_gb_nv", "device_used_gb_pcie", "device_used_gb_nv"],
                  ["run", "4090 status", "4090 peak GB", "A100 status", "A100 peak GB", "A100 − 4090",
                   "pred GB", "4090 device used GB", "A100 device used GB"],
                  title="Per-GPU peak memory, same configuration: RTX 4090 (E5) vs A100 capped at 24.6 GB (E6)")


def network_roofline(plt, dfs: dict[str, pd.DataFrame], fits: dict) -> None:
    """Achieved model TFLOP/s per GPU against communication intensity I = model FLOPs per step per
    GPU / bytes each GPU puts on the bus per step. Roof per interconnect and p:
    min(compute, busbw x I) (perfect overlap); dashed: 1 / (1/compute + 1/(busbw x I)) (no overlap).
    compute = the side's own one-GPU rate (strong-scaling T(1) runs). Offload runs are left out (CPU-bound)."""
    pc = count_params("pythia-1b")
    fpt = model_flops_per_token(pc, 2048)
    pts, roofs = [], []
    for label, df in dfs.items():
        if df.empty:
            continue
        ok = A.collapse_repeats(A.ok(df[(df["model"] == "pythia-1b") & df["name"].str.match(
            r"^(ddp|zero1|fsdp_full|fsdp_grad_op|strong_|weak_)") & ~df["name"].str.contains("offload")]))
        if ok.empty:
            continue
        one = ok[(ok["world"] == 1) & ok["name"].str.startswith("strong_")]
        comp_tflops = float((one["tokens_per_s_per_gpu"] * fpt / 1e12).median()) if not one.empty else None
        for _, r in ok[ok["world"] > 1].iterrows():
            p, k = int(r["world"]), int(r["grad_accum"] or 1)
            reduce = str(r["variant"]).endswith("_reduce")
            colls = CM.collectives(r["parallel"], pc, k, reduce_every_micro=reduce)
            bus = CM.bus_bytes(colls, p)
            tokens_per_gpu_step = r["tokens_per_s_per_gpu"] * r["median_s"]
            pts.append({"interconnect": "NVLink" if label == NVLINK else "PCIe", "run": r["name"], "p": p, "k": k,
                        "intensity_flop_per_byte": fpt * tokens_per_gpu_step / bus,
                        "achieved_tflops_per_gpu": r["tokens_per_s_per_gpu"] * fpt / 1e12,
                        "compute_roof_tflops": comp_tflops})
        for p, fp in (fits.get(label) or {}).items():
            bw = float(np.median([f.busbw_gbps for f in fp.values()]))
            roofs.append({"interconnect": "NVLink" if label == NVLINK else "PCIe", "p": p, "busbw_gbps": bw,
                          "compute_tflops": comp_tflops})
    if not pts:
        return
    pt = pd.DataFrame(pts)
    A.write_table(pt.sort_values(["interconnect", "run"]), EXP, "network_roofline",
                  ["interconnect", "run", "p", "k", "intensity_flop_per_byte", "achieved_tflops_per_gpu",
                   "compute_roof_tflops"],
                  ["interconnect", "run", "p", "accum k", "model FLOPs per bus byte", "achieved model TFLOP/s per GPU",
                   "one-GPU rate TFLOP/s"],
                  title="Network roofline points (Pythia-1B; model FLOPs, recompute not counted)")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    colors = {("PCIe", 2): A.PALETTE[0], ("PCIe", 4): A.PALETTE[1], ("NVLink", 2): A.PALETTE[2],
              ("NVLink", 4): A.PALETTE[3]}
    knees = [r["compute_tflops"] / (r["busbw_gbps"] * 1e-3) for r in roofs if r["compute_tflops"]]
    lo = pt["intensity_flop_per_byte"].min() / 3
    hi = max([pt["intensity_flop_per_byte"].max()] + knees) * 3
    x = np.logspace(np.log10(lo), np.log10(hi), 200)
    for r in roofs:
        if not r["compute_tflops"]:
            continue
        c, bw = r["compute_tflops"], r["busbw_gbps"] * 1e9 / 1e12  # TB/s -> TFLOP/s per FLOP/B
        color = colors.get((r["interconnect"], r["p"]), A.INK_2)
        ax.plot(x, np.minimum(c, bw * x), "-", color=color, linewidth=1.2,
                label=f"{r['interconnect']} p={r['p']}: {r['busbw_gbps']:.1f} GB/s, {c:.0f} TFLOP/s")
        ax.plot(x, 1 / (1 / c + 1 / (bw * x)), ":", color=color, linewidth=1)
    for (ic, p), sub in pt.groupby(["interconnect", "p"]):
        ax.scatter(sub["intensity_flop_per_byte"], sub["achieved_tflops_per_gpu"], s=22, zorder=3,
                   marker="o" if ic == "NVLink" else "s", edgecolor=A.INK, linewidth=0.5,
                   color=colors.get((ic, p), A.INK_2),
                   label=f"measured {ic} p={p}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("communication intensity: model FLOPs per byte on the bus (per GPU)")
    ax.set_ylabel("achieved model TFLOP/s per GPU")
    ax.set_title("Network roofline (solid: perfect overlap; dotted: no overlap)")
    ax.legend(fontsize=7)
    A.savefig(fig, EXP, "network_roofline")


def main(exp: Path | None = None, e5_exp: Path | None = None, root: Path | None = None) -> None:
    """Defaults: this folder, E5_sharding_scaling and the repo's hardware/ (tests pass others)."""
    global EXP, E5, SIDES, HW_ROOT
    EXP, E5, HW_ROOT = exp or EXP, e5_exp or E5, root or HW_ROOT
    SIDES = ((PCIE, E5), (NVLINK, EXP))
    mpl = A.style()
    plt = mpl.pyplot
    e5.LABEL = "E6 (A100 NVLink)"
    e5.main(EXP, root=HW_ROOT)  # E5's analysis of the A100 runs (prints "no results yet" before the session)
    dfs = {PCIE: _results(E5), NVLINK: _results(EXP)}
    fits = comm_tables(plt, dfs)
    sc = scaling_tables(plt, dfs)
    exposed_tables()
    comm_model_vs(fits, sc)
    memory_vs(dfs)
    network_roofline(plt, dfs, fits)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predict", action="store_true", help="write results/predictions.md and print it")
    args = ap.parse_args()
    if args.predict:
        A.style()
        print(predict().to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    else:
        main()
