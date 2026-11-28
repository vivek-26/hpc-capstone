"""Cross-experiment figures and tables for the report and slides.

    uv run python report/build_figures.py

Built only from the experiments' results/ folders (never from hand-copied numbers):
  figures/max_model_ladder.png   largest trainable model: FP32 baseline (E0) -> single-GPU
                                 combinations (E4) -> sharded across GPUs (E7)
  figures/pareto_1b.png          memory vs throughput frontier for Pythia-1B, global batch 24 (E4)
  figures/headline.md            headline numbers table for the title / conclusion slides
Each experiment's own figures stay in E*/plots/ (run each E*/analyze.py first).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import analysis as A

OUT = Path(__file__).resolve().parent / "figures"
LADDER = ["pythia-160m", "pythia-410m", "pythia-1b", "pythia-1.4b", "pythia-2.8b", "pythia-6.9b", "pythia-12b"]


def ladder_rows() -> pd.DataFrame:
    rows = []
    e0 = A.load_results(ROOT / "E0_baseline")
    if not e0.empty:
        fit = A.ok(e0[e0["name"].str.startswith("pythia")])
        if not fit.empty:
            rows.append({"stage": "E0", "config": "1 GPU · FP32 + AdamW", "max_fit": A.model_order(fit["model"])[-1]})
    # E4: largest model per combination, from full runs over the model ladder (E4 analyze.py)
    e4_csv = ROOT / "E4_composition" / "results" / "max_model.csv"
    if e4_csv.exists():
        for _, r in pd.read_csv(e4_csv).iterrows():
            if isinstance(r["max_fit"], str):
                accum = "" if r["set"] == "gb1" else " (accumulation to 24)"
                rows.append({"stage": "E4", "config": "1 GPU · " + r["label"] + accum, "max_fit": r["max_fit"]})
    # E7: largest model per multi-GPU configuration and GPU count, from full runs (E7 analyze.py)
    e7_csv = ROOT / "E7_max_model" / "results" / "max_model.csv"
    if e7_csv.exists():
        for _, r in pd.read_csv(e7_csv).iterrows():
            if isinstance(r["max_fit"], str):
                gpus = f"{int(r['p'])} GPU{'s' if int(r['p']) > 1 else ''}"
                rows.append({"stage": "E7", "config": f"{gpus} · {r['label']}", "max_fit": r["max_fit"]})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["rank"] = df["max_fit"].map(lambda m: LADDER.index(m) if m in LADDER else -1)
    return df


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mpl = A.style()
    plt = mpl.pyplot

    lad = ladder_rows()
    if not lad.empty:
        fig, ax = plt.subplots(figsize=(9, 0.45 * len(lad) + 1.5))
        stage_color = {"E0": A.PREDICTED, "E4": A.PALETTE[0], "E7": A.PALETTE[1]}
        ax.barh(lad["config"], lad["rank"] + 1, color=[stage_color[s] for s in lad["stage"]], edgecolor=A.SURFACE)
        ax.set_xticks(np.arange(1, len(LADDER) + 1), LADDER)
        ax.set_xlabel("largest Pythia model that trains (24 GB per GPU, seq 2048, micro-batch 1)")
        ax.set_title("Max trainable model: baseline → memory techniques → sharding")
        ax.invert_yaxis()
        fig.savefig(OUT / "max_model_ladder.png")
        print(f"  plot  {OUT / 'max_model_ladder.png'}")
        (OUT / "max_model_ladder.md").write_text(A.markdown_table(lad, ["stage", "config", "max_fit"],
                                                                  ["experiment", "configuration", "largest model"]))

    e4 = A.load_results(ROOT / "E4_composition")
    if not e4.empty:
        # the realistic frontier: global batch 24 by accumulation (E4 throughput.yaml)
        sel = e4["tag_set"] == "gb24" if "tag_set" in e4 else e4["name"].str.startswith("gb24_")
        p = A.ok(e4[sel & (e4["model"] == "pythia-1b")]).copy()
        p["variant"] = p["variant"].str.removeprefix("gb24_")
        if not p.empty:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            combos = sorted(p["variant"].unique())
            for _, r in p.iterrows():
                ax.scatter(r["peak_alloc_gb"], r["tokens_per_s"], s=60, color=A.color_for(r["variant"], combos),
                           edgecolor=A.SURFACE, linewidth=2, label=r["variant"], zorder=3)
                ax.annotate(r["variant"], (r["peak_alloc_gb"], r["tokens_per_s"]), textcoords="offset points",
                            xytext=(6, 4), fontsize=8, color=A.INK_2)
            ax.axvline(24.7, color=A.INK_2, linestyle=":", linewidth=1)  # OOM limit seen in E0-E3
            ax.set_xlabel("peak GB (one GPU)")
            ax.set_ylabel("tokens / s")
            ax.set_title("Pythia-1B, global batch 24: memory vs throughput per combination")
            fig.savefig(OUT / "pareto_1b.png")
            print(f"  plot  {OUT / 'pareto_1b.png'}")

    # Headline numbers (filled in as results arrive)
    lines = ["| metric | value | source |", "|---|---|---|"]
    if not lad.empty:
        base = lad[lad["stage"] == "E0"]["max_fit"]
        best1 = lad[lad["stage"] == "E4"].sort_values("rank")["max_fit"]
        bestn = lad[lad["stage"] == "E7"].sort_values("rank")["max_fit"]
        if len(base):
            lines.append(f"| largest model, FP32 baseline, 1 GPU | {base.iloc[0]} | E0 |")
        if len(best1):
            lines.append(f"| largest model, best combination, 1 GPU | {best1.iloc[-1]} | E4 |")
        if len(bestn):
            lines.append(f"| largest model, sharded | {bestn.iloc[-1]} | E7 |")
    (OUT / "headline.md").write_text("\n".join(lines) + "\n")
    print(f"  table {OUT / 'headline.md'}")


if __name__ == "__main__":
    main()
