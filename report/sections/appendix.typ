#import "../template.typ": *

= Reproducing the Results <app:reproduce>

*Local environment* (macOS or Linux, no GPU needed): Python 3.12 with `uv`. The same commands run the CPU
tests and regenerate every table and figure from the committed results.

```bash
uv sync --all-extras                 # Python 3.12, PyTorch 2.9.1, transformers, analysis tools
uv run pytest                        # CPU tests of the harness (precision, checkpointing, accumulation, sharding)
uv run python -m common.prepare_data --out data/wikitext103_pythia.bin   # 50 M tokens, once
uv run python E2_checkpointing/analyze.py                                # any experiment: results/ -> plots/ + tables
uv run python report/build_figures.py                                    # cross-experiment figures
bash report/build.sh                                                     # this report
```

*On a GPU pod* (Runpod Secure Cloud, image `runpod/pytorch:2.1.0-cu1281-torch291-ubuntu2404`): copy the
repository and the tokenised data to the pod, then

```bash
bash setup.sh                                        # packages, data, Nsight Systems, calibration + acceptance
bash setup.sh --require multigpu,nvlink,offload --min-ram-gb 250   # E7's requirements (E5: multigpu,offload)
bash smoke/run.sh                                    # first session on a new pod type: every GPU path checked
bash E2_checkpointing/run.sh                         # one experiment; resumable, one process per run
```

Each experiment's README (§5) gives its exact command, and every result file records the pod, the
configuration and the prediction made for it.

= Code Repository and Data <app:code>

*Repository.* #link("https://github.com/vivek-26/hpc-capstone")[github.com/vivek-26/hpc-capstone], tag
`v1.0-submission`: the code, the results and this report as submitted. The Git history shows how the harness
and each experiment were built. The GPU runs were made before the code was first committed, so every result
file records the repository's initial commit (`5d16661`) with `git_dirty: true`. A run is identified by the pod
ID, the date and the full configuration stored in its file, not by that field.

*Layout.*
- `common/`: the shared harness. `train.py` (one configuration → one result file), `sweep.py` (runs an
  experiment's configurations, each in a fresh process), `model.py`, `precision.py`, `parallel.py`,
  `memory_model.py` (the analytical memory model), `metrics.py` (memory accounting, FLOPs, MFU/HFU),
  `comm_bench.py` and `comm_model.py` (α-β model), `calibrate.py` (per-pod calibration and acceptance),
  `profile_analysis.py`, `snapshot_analysis.py`, `trace_analysis.py`, `telemetry.py`, `hostmem.py`.
- `E0_baseline/` … `E7_max_model/`: one folder per experiment, each with a README (question, prediction,
  setup, method, reproduction, results, analysis, conclusion), `configs/`, `run.sh`, `analyze.py`, `results/`
  (one JSON file per run, plus generated tables), `plots/` and `profiles/` (profile summaries).
- `hardware/<pod-type>/<pod-id>/`: specifications, topology, calibration and collective benchmarks of every pod.
- `report/`: this report (Typst sources, fonts) and the cross-experiment figures.
- `tests/`: CPU tests of the harness.

*Raw profiling data.* Full PyTorch profiler traces, Nsight Systems reports and memory snapshots (5.2 GB, 102
files) are not in the repository; their summaries are. They are archived, uncompressed, on Google Drive:
#link(raw-traces-url)[#raw-traces-url]. Each folder holds one experiment's `profiles/raw/`; a `README.md`
there says how to open each file type. To regenerate a figure from them, copy a folder back to
`<experiment>/profiles/raw/` and run that experiment's `analyze.py`. The files also open directly in the
tools that recorded them: profiler traces in Perfetto, `.nsys-rep` reports in Nsight Systems, and memory
snapshots in PyTorch's memory viewer.

#figure(
  caption: caption-for([Raw traces archived on Google Drive, one folder per experiment.], [Raw traces on Google Drive]),
  table(
    columns: (auto, 1fr, auto, auto),
    align: (left, left, right, left),
    table.header[experiment][contents][size][folder],
    [E0], [PyTorch profiler trace; CUDA memory snapshot (pickle and HTML viewer)], [40 MB], [#trace-link("E0")[open]],
    [E1], [one profiler trace per precision mode], [212 MB], [#trace-link("E1")[open]],
    [E2], [profiler traces; Nsight Systems, no checkpointing and full], [105 MB], [#trace-link("E2")[open]],
    [E3], [profiler traces at micro-batch 1 and 6], [243 MB], [#trace-link("E3")[open]],
    [E4], [profiler traces of four combinations], [129 MB], [#trace-link("E4")[open]],
    [E5], [profiler traces per sharding mode and rank ($p = 4$); Nsight Systems ($p = 2$)], [2.1 GB], [#trace-link("E5")[open]],
    [E6], [the same runs as E5 on NVLink A100s], [1.7 GB], [#trace-link("E6")[open]],
    [E7], [pure-BF16 FSDP and CPU offload at Pythia-6.9B ($p = 4$)], [742 MB], [#trace-link("E7")[open]],
  ),
) <tab:raw-traces>

= Use of AI Tools <app:ai>

Claude Code (Anthropic) was used throughout the project: to plan the experiments, implement and test the
harness, drive the GPU sessions, analyse the results and draft documentation and this report. The
experimental decisions, the review of every result and the final responsibility for the content are the
author's.

= Full Result Tables <app:tables>

The tables below are the summaries generated by each experiment's `analyze.py` from its result files,
reproduced unedited. The main text quotes from them.

The tables are those at tag `v1.0-submission`.

#[
  #set page(flipped: true, margin: (x: 1.6cm, top: 2.2cm, bottom: 2cm))
  #show table: set text(size: 6pt)
  #show figure.where(kind: table): set block(breakable: true)
  #set table(inset: (x: 0.3em, y: 0.28em))

  == E0: baseline <app:t-e0>
  #mdtable("/E0_baseline/results/summary.md", [E0 baseline, FP32 + AdamW (`E0_baseline/results/summary.md`).], size: 6pt, outlined: false)

  == E1: precision modes <app:t-e1>
  #mdtable("/E1_precision/results/summary.md", [E1 precision modes (`E1_precision/results/summary.md`).], size: 6pt, outlined: false)

  == E2: activation checkpointing <app:t-e2>
  #mdtable("/E2_checkpointing/results/summary.md", [E2 checkpointing (`E2_checkpointing/results/summary.md`).], size: 6pt, outlined: false)

  == E3: gradient accumulation <app:t-e3>
  #mdtable("/E3_grad_accumulation/results/summary.md", [E3 accumulation (`E3_grad_accumulation/results/summary.md`).], size: 6pt, outlined: false)

  == E4: combinations <app:t-e4>
  #mdtable("/E4_composition/results/summary_gb24.md", [E4 at global batch 24 (`E4_composition/results/summary_gb24.md`).], size: 6pt, outlined: false)
  #mdtable("/E4_composition/results/summary_gb1.md", [E4 without accumulation (`E4_composition/results/summary_gb1.md`).], size: 6pt, outlined: false)

  == E5: sharding on PCIe <app:t-e5>
  #mdtable("/E5_sharding_scaling/results/memory.md", [E5 memory per GPU (`E5_sharding_scaling/results/memory.md`).], size: 6pt, outlined: false)
  #mdtable("/E5_sharding_scaling/results/scaling.md", [E5 scaling (`E5_sharding_scaling/results/scaling.md`).], size: 6pt, outlined: false)

  == E6: PCIe against NVLink <app:t-e6>
  #mdtable("/E6_interconnect/results/scaling_vs.md", [E6 against E5 scaling (`E6_interconnect/results/scaling_vs.md`).], size: 6pt, outlined: false)

  == E7: largest model <app:t-e7>
  #mdtable("/E7_max_model/results/max_model.md", [E7 largest model per configuration (`E7_max_model/results/max_model.md`).], size: 6pt, outlined: false)
]
